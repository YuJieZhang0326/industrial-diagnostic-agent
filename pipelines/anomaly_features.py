
from contextlib import closing

import numpy as np
import pandas as pd

from repositories.battery_repository import get_connection


RAW_FEATURES = [
    "mean_voltage",
    "mean_current",
    "mean_temperature",
    "max_temperature",
    "discharge_time"
]

DELTA_FEATURES = [
    f"delta_{name}"
    for name in RAW_FEATURES
]

TRAIN_BATTERIES = [
    "B0005",
    "B0006",
    "B0007"
]

TEST_BATTERY = "B0018"


# =====================================
# 1. Load data from SQLite
# =====================================

def load_anomaly_data() -> pd.DataFrame:

    with closing(get_connection()) as conn:

        df = pd.read_sql_query(
            """
            SELECT
                battery_id,
                cycle,
                mean_voltage,
                mean_current,
                mean_temperature,
                max_temperature,
                discharge_time,
                soh
            FROM battery_cycles
            ORDER BY battery_id, cycle
            """,
            conn
        )

    return df


# =====================================
# 2. Feature engineering
# =====================================

def build_delta_features(
    df: pd.DataFrame
) -> pd.DataFrame:

    df = df.sort_values(
        ["battery_id", "cycle"]
    ).copy()

    grouped = df.groupby("battery_id")

    for feature in RAW_FEATURES:

        df[f"delta_{feature}"] = (
            grouped[feature].diff()
        )

    df["delta_soh"] = grouped["soh"].diff()

    df["cycle_gap"] = grouped["cycle"].diff()

    df = df.loc[
        df["cycle_gap"].eq(1)
    ].dropna(
        subset=DELTA_FEATURES + ["delta_soh"]
    ).copy()

    if not np.isfinite(
        df[DELTA_FEATURES].to_numpy()
    ).all():

        raise ValueError(
            "Non-finite anomaly features"
        )

    return df


# =====================================
# 3. Train / test split
# =====================================

def split_anomaly_data(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:

    train = df.loc[
        df["battery_id"].isin(TRAIN_BATTERIES)
    ].copy()

    test = df.loc[
        df["battery_id"].eq(TEST_BATTERY)
    ].copy()

    if train.empty or test.empty:

        raise ValueError(
            "Empty train or test dataset"
        )

    return train, test


# =====================================
# 4. Z-Score anomaly detection
# =====================================

def detect_zscore_anomalies(
    train: pd.DataFrame,
    test: pd.DataFrame,
    threshold: float = 3.0
) -> pd.DataFrame:

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not np.isfinite(threshold)
        or threshold <= 0
    ):

        raise ValueError(
            "Invalid Z-score threshold"
        )

    train_mean = train[DELTA_FEATURES].mean()

    train_std = train[DELTA_FEATURES].std(
        ddof=0
    )

    if (
        not np.isfinite(train_mean).all()
        or not np.isfinite(train_std).all()
        or (train_std <= 0).any()
    ):

        raise ValueError(
            "Invalid training statistics"
        )

    zscores = (
        test[DELTA_FEATURES] - train_mean
    ) / train_std

    if not np.isfinite(
        zscores.to_numpy()
    ).all():

        raise ValueError(
            "Invalid Z-score values"
        )

    result = test.copy()

    for feature in DELTA_FEATURES:

        result[f"z_{feature}"] = (
            zscores[feature]
        )

    result["zscore_max"] = (
        zscores.abs().max(axis=1)
    )

    result["zscore_anomaly"] = (
        result["zscore_max"] >= threshold
    )

    result["rule_anomaly"] = (
        result["delta_soh"].abs() >= 3.0
    )

    result["most_deviant_feature"] = (
        zscores.abs().idxmax(axis=1)
    )

    return result


# =====================================
# 5. Main program
# =====================================

if __name__ == "__main__":

    df = load_anomaly_data()

    data = build_delta_features(df)

    train, test = split_anomaly_data(data)

    print("===== DATASET INFORMATION =====")
    print("Original records:", len(df))
    print("Valid records:", len(data))
    print("Training samples:", len(train))
    print("Testing samples:", len(test))

    result = detect_zscore_anomalies(
        train,
        test,
        threshold=3.0
    )

    print("\n===== TRAINING STATISTICS =====")

    print(
        pd.DataFrame({
            "mean": train[DELTA_FEATURES].mean(),
            "std": train[DELTA_FEATURES].std(ddof=0)
        }).round(6)
    )

    print("\n===== ANOMALY SUMMARY =====")

    zscore_count = int(
        result["zscore_anomaly"].sum()
    )

    rule_count = int(
        result["rule_anomaly"].sum()
    )

    overlap = int((
        result["zscore_anomaly"]
        & result["rule_anomaly"]
    ).sum())

    print("Z-Score anomalies:", zscore_count)
    print("Rule-based anomalies:", rule_count)
    print("Overlap:", overlap)

    print(
        "Z-Score anomaly rate:",
        f"{zscore_count / len(result):.2%}"
    )

    print("\n===== TOP 10 ANOMALY SCORES =====")

    columns = [
        "cycle",
        "delta_soh",
        "zscore_max",
        "most_deviant_feature",
        "zscore_anomaly",
        "rule_anomaly"
    ]

    print(
        result.sort_values(
            "zscore_max",
            ascending=False
        )[columns]
        .head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\n===== METHOD COMPARISON =====")

    print(pd.crosstab(
        result["rule_anomaly"],
        result["zscore_anomaly"],
        rownames=["Rule-based"],
        colnames=["Z-Score"]
    ))

    print("\n===== Z-SCORE DETECTION SUCCESS =====")

