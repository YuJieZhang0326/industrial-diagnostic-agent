
from pathlib import Path
from functools import lru_cache
import math

import joblib
import pandas as pd
from xgboost import XGBRegressor


PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "xgboost_soh_model.joblib"
)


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


@lru_cache(maxsize=1)
def load_model() -> XGBRegressor:
    """Load and cache the trained XGBoost model."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not isinstance(model, XGBRegressor):
        raise TypeError(
            "Expected an XGBRegressor model"
        )

    model_features = model.get_booster().feature_names

    if model_features != FEATURES:
        raise ValueError(
            "Model feature names or order do not match"
        )

    if model.n_features_in_ != len(FEATURES):
        raise ValueError(
            "Model feature count does not match"
        )

    return model


def get_model_info() -> dict:
    """Return model metadata."""

    model = load_model()

    params = model.get_params()

    return {
        "model_type": type(model).__name__,
        "model_name": MODEL_PATH.name,
        "feature_count": len(FEATURES),
        "features": FEATURES.copy(),
        "n_estimators": params.get("n_estimators"),
        "max_depth": params.get("max_depth"),
        "learning_rate": params.get("learning_rate"),
        "objective": params.get("objective"),
        "boosting_rounds": (
            model.get_booster().num_boosted_rounds()
        )
    }


def predict_soh(features: dict) -> float:
    """Estimate SOH from completed discharge features."""

    if not isinstance(features, dict):
        raise TypeError("features must be a dictionary")

    missing = [
        name for name in FEATURES
        if name not in features
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    unexpected = [
        name for name in features
        if name not in FEATURES
    ]

    if unexpected:
        raise ValueError(
            f"Unexpected features: {unexpected}"
        )

    for name in FEATURES:
        value = features[name]

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                f"Invalid numeric feature: {name}"
            )

    if (
        type(features["cycle"]) is not int
        or features["cycle"] < 1
    ):
        raise ValueError(
            "cycle must be a positive integer"
        )

    if features["discharge_time"] <= 0:
        raise ValueError(
            "discharge_time must be positive"
        )

    if not (
        0 <= features["min_voltage"]
        <= features["mean_voltage"]
        <= features["max_voltage"]
    ):
        raise ValueError(
            "Invalid voltage range"
        )

    if (
        features["mean_temperature"]
        > features["max_temperature"]
    ):
        raise ValueError(
            "Invalid temperature range"
        )

    sample = pd.DataFrame(
        [features],
        columns=FEATURES
    )

    model = load_model()

    prediction = float(
        model.predict(sample)[0]
    )

    if not math.isfinite(prediction):
        raise ValueError(
            "Model returned a non-finite prediction"
        )

    return prediction


if __name__ == "__main__":
    import json

    print("===== MODEL INFORMATION =====")

    print(json.dumps(
        get_model_info(),
        indent=4,
        ensure_ascii=False
    ))

    sample = {
        "cycle": 50,
        "ambient_temperature": 24.0,
        "mean_voltage": 3.5,
        "min_voltage": 2.6,
        "max_voltage": 4.2,
        "mean_current": -1.8,
        "mean_temperature": 32.0,
        "max_temperature": 38.0,
        "discharge_time": 3000
    }

    print("\n===== MODEL INFERENCE =====")

    result = predict_soh(sample)

    print(f"Predicted SOH: {result:.4f}%")

    print("\n===== MODEL CACHE =====")
    print(load_model.cache_info())

    print("\n===== MODEL SERVICE SUCCESS =====")

