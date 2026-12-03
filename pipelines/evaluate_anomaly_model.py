
from pathlib import Path
from itertools import combinations

import joblib
import numpy as np
import pandas as pd

from pipelines.anomaly_features import (
    DELTA_FEATURES,
    load_anomaly_data,
    build_delta_features,
    split_anomaly_data,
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


def compare_methods(result: pd.DataFrame):

    methods = [
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly"
    ]

    rows = []

    for method in methods:

        count = int(result[method].sum())

        rows.append({
            "method": method,
            "anomaly_count": count,
            "anomaly_rate_pct": (
                count / len(result) * 100
            )
        })

    return pd.DataFrame(rows)


def compare_overlap(result: pd.DataFrame):

    methods = [
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly"
    ]

    rows = []

    for method_a, method_b in combinations(
        methods, 2
    ):

        a = result[method_a]
        b = result[method_b]

        intersection = int((a & b).sum())

        union = int((a | b).sum())

        agreement = float((a == b).mean())

        jaccard = (
            intersection / union
            if union else 1.0
        )

        rows.append({
            "method_a": method_a,
            "method_b": method_b,
            "intersection": intersection,
            "union": union,
            "agreement": agreement,
            "jaccard": jaccard
        })

    return pd.DataFrame(rows)


def threshold_analysis(
    model,
    train: pd.DataFrame,
    test: pd.DataFrame
):

    train_scores = -model.score_samples(
        train[DELTA_FEATURES]
    )

    test_scores = -model.score_samples(
        test[DELTA_FEATURES]
    )

    rows = []

    for contamination in [
        0.01,
        0.03,
        0.05,
        0.07,
        0.10
    ]:

        threshold = np.quantile(
            train_scores,
            1 - contamination
        )

        train_flags = (
            train_scores > threshold
        )

        test_flags = (
            test_scores > threshold
        )

        rows.append({
            "contamination": contamination,
            "threshold": float(threshold),
            "train_anomalies": int(
                train_flags.sum()
            ),
            "test_anomalies": int(
                test_flags.sum()
            ),
            "test_anomaly_rate_pct": float(
                test_flags.mean() * 100
            )
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":

    artifact = joblib.load(MODEL_PATH)

    model = artifact["model"]

    if artifact["features"] != DELTA_FEATURES:

        raise ValueError(
            "Model feature mismatch"
        )

    print("===== MODEL INFORMATION =====")

    print("Model:", artifact["model_name"])
    print("Features:", artifact["features"])
    print("Trees:", len(model.estimators_))
    print("Training batteries:",
          artifact["training_batteries"])
    print("Test battery:",
          artifact["test_battery"])

    print(
        "Original anomaly threshold:",
        round(-model.offset_, 6)
    )

    df = load_anomaly_data()

    data = build_delta_features(df)

    train, test = split_anomaly_data(data)

    result = detect_zscore_anomalies(
        train,
        test,
        threshold=3.0
    )

    result = score_anomalies(
        model,
        result
    )

    print("\n===== METHOD SUMMARY =====")

    print(
        compare_methods(result)
        .round(4)
        .to_string(index=False)
    )

    print("\n===== METHOD OVERLAP =====")

    print(
        compare_overlap(result)
        .round(4)
        .to_string(index=False)
    )

    methods = [
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly"
    ]

    result["agreement_count"] = (
        result[methods].sum(axis=1)
    )

    print("\n===== DETECTION AGREEMENT =====")

    print(
        result["agreement_count"]
        .value_counts()
        .sort_index()
    )

    print("\n===== ALL ANOMALY CANDIDATES =====")

    columns = [
        "cycle",
        "delta_soh",
        "zscore_max",
        "iforest_score",
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly",
        "agreement_count"
    ]

    print(
        result.loc[
            result["agreement_count"] > 0,
            columns
        ]
        .sort_values(
            ["agreement_count", "iforest_score"],
            ascending=False
        )
        .round(4)
        .to_string(index=False)
    )

    print("\n===== THRESHOLD SENSITIVITY =====")

    print(
        threshold_analysis(
            model,
            train,
            test
        )
        .round(6)
        .to_string(index=False)
    )

    print("\n===== TOP 10 ISOLATION FOREST =====")

    print(
        result.sort_values(
            "iforest_score",
            ascending=False
        )[columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n===== MODEL EVALUATION SUCCESS =====")

