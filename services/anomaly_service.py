
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np

from sklearn.ensemble import IsolationForest
from sklearn.utils.validation import check_is_fitted

from pipelines.anomaly_features import (
    DELTA_FEATURES,
    TRAIN_BATTERIES,
    TEST_BATTERY,
    load_anomaly_data,
    build_delta_features,
    detect_zscore_anomalies
)

from pipelines.train_anomaly_model import (
    score_anomalies
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "isolation_forest_model.joblib"
)


# =====================================
# 1. Model loading and caching
# =====================================

@lru_cache(maxsize=1)
def load_anomaly_model() -> IsolationForest:

    if not MODEL_PATH.is_file():

        raise FileNotFoundError(
            "Isolation Forest model not found"
        )

    artifact = joblib.load(MODEL_PATH)

    if not isinstance(artifact, dict):

        raise ValueError(
            "Invalid model artifact"
        )

    model = artifact.get("model")

    if not isinstance(model, IsolationForest):

        raise ValueError(
            "Invalid anomaly model type"
        )

    check_is_fitted(model)

    if artifact.get("features") != DELTA_FEATURES:

        raise ValueError(
            "Model feature mismatch"
        )

    if list(model.feature_names_in_) != DELTA_FEATURES:

        raise ValueError(
            "Model feature order mismatch"
        )

    if artifact.get("training_batteries") != TRAIN_BATTERIES:

        raise ValueError(
            "Training battery mismatch"
        )

    if not np.isfinite(model.offset_):

        raise ValueError(
            "Invalid anomaly threshold"
        )

    return model


# =====================================
# 2. Model metadata
# =====================================

def get_anomaly_model_info() -> dict:

    model = load_anomaly_model()

    return {
        "model_name": "isolation_forest_model",
        "model_type": type(model).__name__,
        "feature_count": len(DELTA_FEATURES),
        "features": DELTA_FEATURES.copy(),
        "n_estimators": len(model.estimators_),
        "max_samples": int(model.max_samples_),
        "contamination": float(model.contamination),
        "anomaly_threshold": round(
            float(-model.offset_), 6
        ),
        "training_batteries": TRAIN_BATTERIES.copy(),
        "reference_test_battery": TEST_BATTERY,
        "score_direction": "higher_is_more_anomalous"
    }


# =====================================
# 3. Combined anomaly detection
# =====================================

def analyze_battery_anomalies(
    battery_id: str,
    limit: int = 10
) -> dict:

    if (
        not isinstance(battery_id, str)
        or not battery_id.strip()
    ):

        raise ValueError(
            "Invalid battery ID"
        )

    battery_id = battery_id.strip().upper()

    if type(limit) is not int or not 1 <= limit <= 100:

        raise ValueError(
            "Limit must be an integer between 1 and 100"
        )

    raw_data = load_anomaly_data()

    if not raw_data["battery_id"].eq(battery_id).any():

        return {
            "error": "Battery not found",
            "battery_id": battery_id
        }

    data = build_delta_features(raw_data)

    train = data.loc[
        data["battery_id"].isin(TRAIN_BATTERIES)
    ].copy()

    target = data.loc[
        data["battery_id"].eq(battery_id)
    ].copy()

    if train.empty:

        raise ValueError(
            "Training reference data unavailable"
        )

    if target.empty:

        return {
            "error": "No valid consecutive cycles",
            "battery_id": battery_id
        }

    model = load_anomaly_model()

    result = detect_zscore_anomalies(
        train,
        target,
        threshold=3.0
    )

    result = score_anomalies(
        model,
        result
    )

    methods = [
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly"
    ]

    result["agreement_count"] = (
        result[methods].sum(axis=1)
    )

    candidates = result.loc[
        result["agreement_count"] > 0
    ].sort_values(
        ["agreement_count", "iforest_score", "cycle"],
        ascending=[False, False, True]
    )

    records = []

    for _, row in candidates.head(limit).iterrows():

        count = int(row["agreement_count"])

        matched_methods = [
            method
            for method in methods
            if bool(row[method])
        ]

        priority = {
            1: "standard_review",
            2: "priority_review",
            3: "high_priority_review"
        }[count]

        records.append({
            "cycle": int(row["cycle"]),

            "delta_soh_pp": round(
                float(row["delta_soh"]), 4
            ),

            "zscore_max": round(
                float(row["zscore_max"]), 4
            ),

            "iforest_score": round(
                float(row["iforest_score"]), 6
            ),

            "most_deviant_feature": str(
                row["most_deviant_feature"]
            ),

            "delta_features": {
                feature: round(float(row[feature]), 6)
                for feature in DELTA_FEATURES
            },

            "rule_anomaly": bool(
                row["rule_anomaly"]
            ),

            "zscore_anomaly": bool(
                row["zscore_anomaly"]
            ),

            "iforest_anomaly": bool(
                row["iforest_anomaly"]
            ),

            "matched_methods": matched_methods,

            "agreement_count": count,

            "review_priority": priority
        })

    total = len(result)

    candidate_count = len(candidates)

    return {
        "battery_id": battery_id,

        "data_scope": (
            "training_battery_in_sample"
            if battery_id in TRAIN_BATTERIES
            else "non_training_battery"
        ),

        "total_evaluated_cycles": total,

        "rule_anomaly_count": int(
            result["rule_anomaly"].sum()
        ),

        "zscore_anomaly_count": int(
            result["zscore_anomaly"].sum()
        ),

        "iforest_anomaly_count": int(
            result["iforest_anomaly"].sum()
        ),

        "total_anomaly_candidates": candidate_count,

        "candidate_rate_pct": round(
            candidate_count / total * 100,
            4
        ),

        "agreement_distribution": {
            str(i): int(
                result["agreement_count"].eq(i).sum()
            )
            for i in range(4)
        },

        "thresholds": {
            "rule_soh_change_pp": 3.0,
            "zscore": 3.0,
            "isolation_forest": round(
                float(-model.offset_), 6
            )
        },

        "model_name": "isolation_forest_model",

        "returned_records": len(records),

        "records": records,

        "disclaimer": (
            "Historical experimental anomaly screening. "
            "Anomaly scores and method agreement "
            "are not failure probabilities. "
            "Review priorities are not safety risk levels. "
            "Training battery results are in-sample."
        )
    }


# =====================================
# 4. Local execution test
# =====================================

if __name__ == "__main__":

    import json

    print("===== ANOMALY MODEL INFO =====")

    print(json.dumps(
        get_anomaly_model_info(),
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ))

    print("\n===== B0018 ANOMALY ANALYSIS =====")

    result = analyze_battery_anomalies(
        "B0018",
        limit=10
    )

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ))

    print("\n===== UNKNOWN BATTERY TEST =====")

    print(
        analyze_battery_anomalies("B9999")
    )

    print("\n===== MODEL CACHE =====")

    print(load_anomaly_model.cache_info())

    print("\n===== ANOMALY SERVICE SUCCESS =====")

