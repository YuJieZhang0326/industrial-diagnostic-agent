
from pathlib import Path

import joblib
import pandas as pd

from sklearn.ensemble import IsolationForest

from pipelines.anomaly_features import (
    DELTA_FEATURES,
    TRAIN_BATTERIES,
    TEST_BATTERY,
    load_anomaly_data,
    build_delta_features,
    split_anomaly_data,
    detect_zscore_anomalies
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "isolation_forest_model.joblib"
)


def train_anomaly_model(
    train: pd.DataFrame
) -> IsolationForest:

    X_train = train[DELTA_FEATURES]

    model = IsolationForest(
        n_estimators=200,
        max_samples=256,
        contamination=0.05,
        max_features=1.0,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train)

    return model


def score_anomalies(
    model: IsolationForest,
    data: pd.DataFrame
) -> pd.DataFrame:

    result = data.copy()

    X = result[DELTA_FEATURES]

    result["iforest_score"] = (
        -model.score_samples(X)
    )

    result["iforest_decision"] = (
        model.decision_function(X)
    )

    result["iforest_prediction"] = (
        model.predict(X)
    )

    result["iforest_anomaly"] = (
        result["iforest_prediction"] == -1
    )

    return result


def save_anomaly_model(
    model: IsolationForest
) -> Path:

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    artifact = {
        "model_name": "isolation_forest_model",
        "model": model,
        "features": DELTA_FEATURES.copy(),
        "training_batteries": TRAIN_BATTERIES.copy(),
        "test_battery": TEST_BATTERY,
        "contamination": 0.05,
        "random_state": 42,
        "feature_type": "consecutive_cycle_delta"
    }

    joblib.dump(
        artifact,
        MODEL_PATH
    )

    return MODEL_PATH


if __name__ == "__main__":

    df = load_anomaly_data()

    data = build_delta_features(df)

    train, test = split_anomaly_data(data)

    print("===== DATASET INFORMATION =====")
    print("Training samples:", len(train))
    print("Testing samples:", len(test))
    print("Features:", DELTA_FEATURES)

    print("\n===== TRAINING ISOLATION FOREST =====")

    model = train_anomaly_model(train)

    print("Model type:", type(model).__name__)
    print("Number of trees:", len(model.estimators_))
    print("Max samples:", model.max_samples_)
    print("Model offset:", model.offset_)

    train_result = score_anomalies(
        model,
        train
    )

    print("\n===== TRAINING RESULTS =====")

    train_count = int(
        train_result["iforest_anomaly"].sum()
    )

    print("Training anomalies:", train_count)

    print(
        "Training anomaly rate:",
        f"{train_count / len(train_result):.2%}"
    )

    result = detect_zscore_anomalies(
        train,
        test,
        threshold=3.0
    )

    result = score_anomalies(
        model,
        result
    )

    print("\n===== TESTING RESULTS =====")

    test_count = int(
        result["iforest_anomaly"].sum()
    )

    print("Testing anomalies:", test_count)

    print(
        "Testing anomaly rate:",
        f"{test_count / len(result):.2%}"
    )

    print("\n===== TOP 10 ISOLATION FOREST SCORES =====")

    columns = [
        "cycle",
        "delta_soh",
        "iforest_score",
        "iforest_decision",
        "iforest_anomaly",
        "zscore_anomaly",
        "rule_anomaly"
    ]

    print(
        result.sort_values(
            "iforest_score",
            ascending=False
        )[columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n===== THREE-METHOD COMPARISON =====")

    method_columns = [
        "rule_anomaly",
        "zscore_anomaly",
        "iforest_anomaly"
    ]

    print(
        result[method_columns].sum()
    )

    print("\n===== Z-SCORE VS ISOLATION FOREST =====")

    print(pd.crosstab(
        result["zscore_anomaly"],
        result["iforest_anomaly"],
        rownames=["Z-Score"],
        colnames=["Isolation Forest"]
    ))

    print("\n===== RULE VS ISOLATION FOREST =====")

    print(pd.crosstab(
        result["rule_anomaly"],
        result["iforest_anomaly"],
        rownames=["Rule-based"],
        colnames=["Isolation Forest"]
    ))

    print("\n===== ALL DETECTED ANOMALIES =====")

    mask = result[method_columns].any(
        axis=1
    )

    print(
        result.loc[mask, columns]
        .sort_values("cycle")
        .round(4)
        .to_string(index=False)
    )

    path = save_anomaly_model(model)

    print("\n===== MODEL SAVED =====")
    print(path)

    print(
        "Model size:",
        round(path.stat().st_size / 1024, 2),
        "KB"
    )

    print("\n===== ISOLATION FOREST TRAINING SUCCESS =====")

