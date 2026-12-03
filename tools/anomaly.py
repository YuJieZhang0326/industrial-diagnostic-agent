from services.anomaly_service import (
    analyze_battery_anomalies
)


def detect_battery_ml_anomalies(
    battery_id: str,
    limit: int = 10
) -> dict:
    """Run combined battery anomaly screening."""

    return analyze_battery_anomalies(
        battery_id=battery_id,
        limit=limit
    )


if __name__ == "__main__":

    import json

    result = detect_battery_ml_anomalies(
        "B0018",
        limit=3
    )

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ))

    print("\n===== ANOMALY TOOL SUCCESS =====")
