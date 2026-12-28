"""Train the SOH model and report leave-one-battery-out results.

    python -m pipelines.train_soh_model
    python -m pipelines.train_soh_model --evaluate-only
"""

import argparse

from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import mean_absolute_error, r2_score
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "multi_battery_features.csv"

MODEL_PATH = ROOT / "artifacts" / "xgboost_soh_model.joblib"

# B0018 stays out of the deployed model.
HOLDOUT_BATTERY = "B0018"

FEATURES = [
    "cycle",
    "ambient_temperature",
    "mean_voltage",
    "min_voltage",
    "max_voltage",
    "mean_current",
    "mean_temperature",
    "max_temperature",
    "discharge_time"
]


def create_model() -> XGBRegressor:

    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )


def score(actual, predicted) -> dict:

    return {
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted)
    }


def charge_formula(data: pd.DataFrame) -> pd.Series:
    """SOH from |mean current| x time, without any model.

    A near-perfect score here shows that the full-discharge
    features almost directly encode the target.
    """

    charge = data["mean_current"].abs() * data["discharge_time"]

    return charge / charge.iloc[0] * 100


def evaluate(data: pd.DataFrame) -> pd.DataFrame:

    feature_sets = {
        "all_features": FEATURES,
        "without_discharge_time": [
            name for name in FEATURES
            if name != "discharge_time"
        ]
    }

    rows = []

    for battery_id in sorted(data["battery_id"].unique()):

        train = data[data["battery_id"] != battery_id]

        test = data[
            data["battery_id"] == battery_id
        ].sort_values("cycle")

        for name, columns in feature_sets.items():

            model = create_model().fit(
                train[columns],
                train["soh"]
            )

            rows.append({
                "test_battery": battery_id,
                "method": name,
                **score(
                    test["soh"],
                    model.predict(test[columns])
                )
            })

        rows.append({
            "test_battery": battery_id,
            "method": "charge_formula_no_model",
            **score(test["soh"], charge_formula(test))
        })

    return pd.DataFrame(rows)


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Train the battery SOH model"
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true"
    )

    args = parser.parse_args()

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            f"Training data not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    print("===== LEAVE-ONE-BATTERY-OUT =====")

    print(
        evaluate(data)
        .pivot(index="test_battery", columns="method")
        .round(3)
        .to_string()
    )

    if args.evaluate_only:
        return

    train = data[data["battery_id"] != HOLDOUT_BATTERY]

    model = create_model().fit(
        train[FEATURES],
        train["soh"]
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print("\nModel saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
