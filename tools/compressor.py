"""Agent tools for the air compressor."""

import re

import pandas as pd

from repositories.compressor_repository import (
    TIME_FORMAT,
    get_compressor_minutes,
    get_compressor_period,
    list_equipment_records
)

from services.compressor_detection import (
    build_alerts,
    rolling_features
)


MAX_DAYS = 7

# Selected on March-April data: see pipelines.evaluate_compressor.
WINDOW_MINUTES = 60

LOAD_THRESHOLD = 0.95

# Below this, "no alert" would be misleading.
MIN_WINDOW_COVERAGE = 0.5

LOOKBACK = pd.Timedelta(hours=3)

# The period used to fit the detectors.
REFERENCE_PERIOD = (
    pd.Timestamp("2020-02-01"),
    pd.Timestamp("2020-03-01")
)

DATE_ONLY = re.compile(r"\d{4}-\d{2}-\d{2}")

DISCLAIMER = (
    "Historical 2020 data, not live monitoring. "
    "An alert is unusual behaviour, not a confirmed failure. "
    "No alert does not prove the equipment is healthy."
)


# ========================================
# Input validation
# ========================================

def parse_time(value: str, name: str) -> pd.Timestamp:

    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")

    value = value.strip()

    if not value:
        raise ValueError(f"{name} cannot be empty")

    for time_format in (
        "%Y-%m-%d",
        TIME_FORMAT,
        "%Y-%m-%d %H:%M",
        "%Y-%m-%dT%H:%M:%S"
    ):

        try:
            return pd.to_datetime(value, format=time_format)
        except ValueError:
            continue

    raise ValueError(
        f"{name} must be YYYY-MM-DD or YYYY-MM-DDTHH:MM"
    )


def parse_window(start: str, end: str):
    """A date-only end includes that whole day."""

    start_time = parse_time(start, "start")

    end_time = parse_time(end, "end")

    if DATE_ONLY.fullmatch(end.strip()):
        end_time += pd.Timedelta(days=1)

    if end_time <= start_time:
        raise ValueError("end must be later than start")

    if end_time - start_time > pd.Timedelta(days=MAX_DAYS):
        raise ValueError(
            f"The window cannot exceed {MAX_DAYS} days"
        )

    return start_time, end_time


def find_compressor(equipment_id: str):

    if not isinstance(equipment_id, str) or not equipment_id.strip():
        raise ValueError("Equipment ID cannot be empty")

    equipment_id = equipment_id.strip().upper()

    return equipment_id, get_compressor_period(equipment_id)


def not_found(equipment_id: str) -> dict:

    return {
        "error": "Compressor not found",
        "equipment_id": equipment_id
    }


# ========================================
# Shared results
# ========================================

def coverage(data: pd.DataFrame, start, end) -> dict:

    expected = int((end - start).total_seconds() // 60)

    return {
        "start": start.strftime(TIME_FORMAT),
        "end_exclusive": end.strftime(TIME_FORMAT),
        "observed_minutes": len(data),
        "expected_minutes": expected,
        "data_coverage": round(len(data) / expected, 4)
    }


def no_data(equipment_id: str, window: dict, period: dict) -> dict:

    return {
        "status": "no_data",
        "equipment_id": equipment_id,
        "window": window,
        "available_period": period,
        "message": (
            "No records in this window. "
            "The equipment condition cannot be judged."
        )
    }


def summarize(data: pd.DataFrame) -> dict:

    return {
        "load_ratio_percent": round(
            data["load_ratio"].mean() * 100, 2
        ),
        "motor_current_mean_a": round(
            data["motor_current_mean"].mean(), 3
        ),
        "panel_pressure_mean_bar": round(
            data["tp3_mean"].mean(), 3
        ),
        "panel_pressure_min_bar": round(
            data["tp3_min"].min(), 3
        ),
        "reservoir_pressure_mean_bar": round(
            data["reservoirs_mean"].mean(), 3
        ),
        "oil_temperature_mean_c": round(
            data["oil_temp_mean"].mean(), 2
        ),
        "oil_temperature_max_c": round(
            data["oil_temp_max"].max(), 2
        ),
        "low_pressure_signal_minutes": int(
            data["lps_active"].sum()
        )
    }


def reference_level(equipment_id: str) -> float | None:

    data = get_compressor_minutes(
        equipment_id, *REFERENCE_PERIOD
    )

    if data.empty:
        return None

    return float(data["load_ratio"].mean() * 100)


def times_reference(load_ratio, reference):
    """How many times the reference load ratio, or None."""

    if not reference:
        return None

    return round(float(load_ratio / reference), 1)


# ========================================
# Tools
# ========================================

def list_equipment() -> dict:
    """List all equipment and the available data."""

    records = list_equipment_records()

    return {
        "equipment_count": len(records),
        "equipment": records,
        "data_type": "historical, not live"
    }


def query_compressor_window(
    equipment_id: str,
    start: str,
    end: str
) -> dict:
    """Summarize compressor signals in a time window."""

    start_time, end_time = parse_window(start, end)

    equipment_id, period = find_compressor(equipment_id)

    if period is None:
        return not_found(equipment_id)

    data = get_compressor_minutes(
        equipment_id, start_time, end_time
    )

    window = coverage(data, start_time, end_time)

    if data.empty:
        return no_data(equipment_id, window, period)

    return {
        "status": "ok",
        "equipment_id": equipment_id,
        "window": window,
        "summary": summarize(data),
        "disclaimer": DISCLAIMER
    }


def detect_compressor_anomalies(
    equipment_id: str,
    start: str,
    end: str
) -> dict:
    """Find periods of unusually long loaded operation."""

    start_time, end_time = parse_window(start, end)

    equipment_id, period = find_compressor(equipment_id)

    if period is None:
        return not_found(equipment_id)

    # Earlier minutes are needed to score the first hour.
    data = get_compressor_minutes(
        equipment_id, start_time - LOOKBACK, end_time
    )

    inside = data[data["minute"] >= start_time]

    window = coverage(inside, start_time, end_time)

    if inside.empty:
        return no_data(equipment_id, window, period)

    scores = rolling_features(
        data, WINDOW_MINUTES
    )["load_ratio"]

    before = scores[scores.index < start_time]

    scores = scores[scores.index >= start_time]

    alerts = build_alerts(scores, LOAD_THRESHOLD)

    if scores.empty or (
        alerts.empty
        and window["data_coverage"] < MIN_WINDOW_COVERAGE
    ):

        return {
            "status": "insufficient_data",
            "equipment_id": equipment_id,
            "window": window,
            "message": (
                "Too few records to run detection. "
                "The equipment condition cannot be judged."
            )
        }

    active_before = bool(
        len(before) and before.iloc[-1] >= LOAD_THRESHOLD
    )

    reference = reference_level(equipment_id)

    summary = summarize(inside)

    return {
        "status": "ok",
        "equipment_id": equipment_id,
        "window": window,
        "method": {
            "name": "rolling load ratio threshold",
            "rolling_minutes": WINDOW_MINUTES,
            "threshold_percent": LOAD_THRESHOLD * 100
        },
        "scored_minutes": len(scores),
        "alert_count": len(alerts),
        "alerts": [
            {
                "start": row.start.strftime(TIME_FORMAT),
                "end": row.end.strftime(TIME_FORMAT),
                "peak_load_ratio_percent": round(
                    row.peak_score * 100, 2
                ),
                "started_before_window": bool(
                    active_before
                    and row.start == scores.index[0]
                )
            }
            for row in alerts.itertuples()
        ],
        "max_hourly_load_ratio_percent": round(
            scores.max() * 100, 2
        ),
        "summary": summary,
        "reference": {
            "period": "2020-02",
            "load_ratio_percent": (
                None if reference is None
                else round(reference, 2)
            ),
            "window_is_times_reference": times_reference(
                summary["load_ratio_percent"], reference
            )
        },
        "disclaimer": DISCLAIMER
    }


def compare_compressor_windows(
    equipment_id: str,
    start_a: str,
    end_a: str,
    start_b: str,
    end_b: str
) -> dict:
    """Compare two windows. Differences are B minus A."""

    first = query_compressor_window(
        equipment_id, start_a, end_a
    )

    second = query_compressor_window(
        equipment_id, start_b, end_b
    )

    if "error" in first:
        return first

    result = {
        "equipment_id": first["equipment_id"],
        "window_a": first,
        "window_b": second
    }

    if first["status"] != "ok" or second["status"] != "ok":

        return {
            "status": "no_data",
            **result,
            "message": "At least one window has no records."
        }

    # A weekly mean can hide a long alert, so report alerts too.
    detections = {}

    for name, start, end in (
        ("window_a", start_a, end_a),
        ("window_b", start_b, end_b)
    ):

        detection = detect_compressor_anomalies(
            equipment_id, start, end
        )

        detections[name] = {
            key: detection[key]
            for key in ("status", "alert_count", "alerts")
            if key in detection
        }

    reference = reference_level(first["equipment_id"])

    return {
        "status": "ok",
        **result,
        "difference_b_minus_a": {
            name: round(float(value - first["summary"][name]), 3)
            for name, value in second["summary"].items()
        },
        "detection": detections,
        "load_ratio_times_reference": {
            "reference_period": "2020-02",
            "window_a": times_reference(
                first["summary"]["load_ratio_percent"],
                reference
            ),
            "window_b": times_reference(
                second["summary"]["load_ratio_percent"],
                reference
            )
        }
    }
