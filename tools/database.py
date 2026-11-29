
from repositories.battery_repository import (
    get_latest_battery_status,
    get_battery_history,
    get_battery_ranking,
    get_battery_statistics,
    detect_soh_anomalies
)


def normalize_battery_id(battery_id: str) -> str:
    """Normalize battery identifiers."""

    if not isinstance(battery_id, str):
        raise ValueError("Battery ID must be a string")

    battery_id = battery_id.strip().upper()

    if not battery_id:
        raise ValueError("Battery ID cannot be empty")

    return battery_id

def battery_not_found(battery_id: str) -> dict:
    return {
        "error": "Battery not found",
        "battery_id": battery_id
    }


def query_battery_status(battery_id: str) -> dict:
    """Query the latest battery health status."""
    battery_id = normalize_battery_id(battery_id)

    result = get_latest_battery_status(battery_id)

    if result is None:
        return battery_not_found(battery_id)

    return result


def query_battery_history(
    battery_id: str,
    limit: int = 20
) -> dict:
    """Query recent battery cycle records."""
    battery_id = normalize_battery_id(battery_id)

    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100")

    if get_latest_battery_status(battery_id) is None:
        return battery_not_found(battery_id)

    records = get_battery_history(battery_id, limit)

    return {
        "battery_id": battery_id,
        "record_count": len(records),
        "records": records
    }


def query_battery_ranking() -> dict:
    """Rank batteries by their latest SOH."""
    records = get_battery_ranking()

    return {
        "battery_count": len(records),
        "ranking": records
    }


def query_battery_statistics(battery_id: str) -> dict:
    """Query historical battery statistics."""
    battery_id = normalize_battery_id(battery_id)

    result = get_battery_statistics(battery_id)

    if result is None:
        return battery_not_found(battery_id)

    return result


def query_battery_anomalies(
    battery_id: str,
    threshold: float = 3.0
) -> dict:
    """Detect sudden SOH changes between cycles."""
    battery_id = normalize_battery_id(battery_id)

    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (int, float))
        or not 0 < threshold <= 100
    ):
        raise ValueError("threshold must be between 0 and 100, excluding 0")

    if get_latest_battery_status(battery_id) is None:
        return battery_not_found(battery_id)

    records = detect_soh_anomalies(
        battery_id,
        threshold
    )

    return {
        "battery_id": battery_id,
        "threshold": threshold,
        "anomaly_count": len(records),
        "anomalies": records
    }


if __name__ == "__main__":
    import json

    result = query_battery_status(" b0006 ")

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False
    ))

