
from repositories.battery_repository import (
    get_latest_model_record
)

from services.model_service import (
    FEATURES,
    predict_soh
)

from services.model_schema import (
    SOHFeatures,
    SOHEstimate
)

from tools.database import (
    normalize_battery_id,
    battery_not_found
)


def estimate_battery_soh(battery_id: str) -> dict:
    """Estimate battery SOH using its latest discharge record."""

    battery_id = normalize_battery_id(battery_id)

    record = get_latest_model_record(battery_id)

    if record is None:
        return battery_not_found(battery_id)

    features = {
        name: record[name]
        for name in FEATURES
    }

    validated_features = SOHFeatures(
        **features
    )

    prediction = predict_soh(
        validated_features.model_dump()
    )

    estimate = SOHEstimate(
        model_name="xgboost_soh_model",
        predicted_soh=prediction
    )

    actual_soh = float(record["soh"])

    signed_error = prediction - actual_soh

    absolute_error = abs(signed_error)

    return {
        "battery_id": battery_id,
        "cycle": record["cycle"],
        "model_name": estimate.model_name,
        "actual_soh": round(actual_soh, 4),
        "predicted_soh": round(
            estimate.predicted_soh, 4
        ),
        "signed_error_pp": round(signed_error, 4),
        "absolute_error_pp": round(absolute_error, 4),
        "soh_unit": "percent",
        "error_unit": "percentage_points",
        "estimation_type": estimate.estimation_type,
        "input_features": validated_features.model_dump(),
        "data_source": "NASA Battery Aging Dataset",
        "disclaimer": (
            "Historical post-discharge SOH estimation. "
            "Not a future lifetime prediction "
            "or industrial safety certification."
        )
    }


if __name__ == "__main__":
    import json

    print("===== REAL BATTERY SOH ESTIMATION =====")

    result = estimate_battery_soh("B0018")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    print("\n===== UNKNOWN BATTERY TEST =====")

    result = estimate_battery_soh("B9999")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

    print("\n===== ML TOOL EXECUTION SUCCESS =====")

