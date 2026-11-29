
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"

KEYS = ["battery_id", "cycle"]

FEATURES = [
    "ambient_temperature",
    "mean_voltage",
    "min_voltage",
    "max_voltage",
    "mean_current",
    "mean_temperature",
    "max_temperature",
    "discharge_time",
]


def validate_dataset(
    df: pd.DataFrame,
    name: str,
    required_columns: list[str],
) -> None:

    print(f"\n===== {name} =====")
    print("Shape:", df.shape)
    print("Columns:", df.columns.tolist())

    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    missing_values = df[required_columns].isna().sum().sum()

    print("Missing values:", missing_values)

    if missing_values > 0:
        raise ValueError("Missing values detected")

    duplicate_keys = df.duplicated(subset=KEYS).sum()

    print("Duplicate keys:", duplicate_keys)

    if duplicate_keys > 0:
        raise ValueError("Duplicate battery-cycle keys")

    numeric = df[
        [c for c in required_columns if c != "battery_id"]
    ].apply(pd.to_numeric, errors="raise")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite numeric values")

    if not (
        (numeric["cycle"] >= 1)
        & (numeric["cycle"] % 1 == 0)
    ).all():
        raise ValueError("Invalid cycle number")

    print("Data validation: PASSED")


def main() -> None:

    features = pd.read_csv(
        DATA_DIR / "multi_battery_features.csv"
    )

    soh = pd.read_csv(
        DATA_DIR / "multi_battery_soh.csv"
    )

    validate_dataset(
        features,
        "Feature Dataset",
        KEYS + FEATURES,
    )

    validate_dataset(
        soh,
        "SOH Dataset",
        KEYS + [
            "ambient_temperature",
            "capacity",
            "soh",
        ],
    )

    print("\n===== Dataset Alignment =====")

    alignment = features[KEYS].merge(
        soh[KEYS],
        on=KEYS,
        how="outer",
        indicator=True,
        validate="one_to_one",
    )

    print(alignment["_merge"].value_counts())

    if not (alignment["_merge"] == "both").all():
        raise ValueError("Dataset keys do not match")

    print("\n===== Business Rules =====")

    checks = {
        "Positive capacity":
            (soh["capacity"] > 0).all(),

        "Valid SOH":
            soh["soh"].between(0, 100).all(),

        "Valid voltage range":
            (
                (features["min_voltage"]
                 <= features["mean_voltage"])
                & (features["mean_voltage"]
                   <= features["max_voltage"])
            ).all(),

        "Valid temperature range":
            (
                features["mean_temperature"]
                <= features["max_temperature"]
            ).all(),

        "Positive discharge time":
            (features["discharge_time"] > 0).all(),
    }

    for name, passed in checks.items():
        print(
            f"{name}: "
            f"{'PASSED' if passed else 'FAILED'}"
        )

    if not all(checks.values()):
        raise ValueError("Business validation failed")

    print("\n===== SOH Consistency =====")

    ordered = soh.sort_values(KEYS).copy()

    initial_capacity = ordered.groupby(
        "battery_id"
    )["capacity"].transform("first")

    calculated_soh = (
        ordered["capacity"] / initial_capacity * 100
    )

    max_error = (
        calculated_soh - ordered["soh"]
    ).abs().max()

    print("Maximum SOH difference:", max_error)

    if max_error > 0.001:
        raise ValueError("SOH calculation mismatch")

    print("\nALL VALIDATION CHECKS PASSED")


if __name__ == "__main__":
    main()

