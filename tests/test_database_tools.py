
import json
import inspect

import pytest

from tools.database import (
    normalize_battery_id,
    query_battery_status,
    query_battery_history,
    query_battery_ranking,
    query_battery_statistics,
    query_battery_anomalies,
)

from tools.registry import TOOLS, TOOL_REGISTRY


# =====================================
# 1. Input normalization
# =====================================

@pytest.mark.parametrize(
    "battery_id",
    ["B0006", "b0006", " b0006 "]
)
def test_normalize_battery_id(battery_id):
    assert normalize_battery_id(battery_id) == "B0006"


@pytest.mark.parametrize(
    "battery_id",
    ["", "   ", None, 123, True]
)
def test_invalid_battery_id(battery_id):
    with pytest.raises(ValueError):
        normalize_battery_id(battery_id)


# =====================================
# 2. Battery status
# =====================================

def test_query_battery_status():
    result = query_battery_status(" b0006 ")

    assert result["battery_id"] == "B0006"
    assert result["cycle"] == 168
    assert round(result["soh"], 2) == 58.25
    assert "error" not in result


# =====================================
# 3. Battery history
# =====================================

def test_query_battery_history():
    result = query_battery_history("B0006", 10)

    assert result["record_count"] == 10
    assert len(result["records"]) == 10

    cycles = [
        row["cycle"]
        for row in result["records"]
    ]

    assert cycles == list(range(159, 169))


def test_default_history_limit():
    result = query_battery_history("B0006")

    assert result["record_count"] == 20


@pytest.mark.parametrize("limit", [1, 100])
def test_history_boundary(limit):
    result = query_battery_history("B0006", limit)

    assert result["record_count"] == limit


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, 2.5, "10", True]
)
def test_invalid_history_limit(limit):
    with pytest.raises(ValueError):
        query_battery_history("B0006", limit)


# =====================================
# 4. Battery ranking
# =====================================

def test_query_battery_ranking():
    result = query_battery_ranking()

    assert result["battery_count"] == 4

    ranking = result["ranking"]

    assert len(ranking) == 4
    assert ranking[0]["battery_id"] == "B0006"

    soh_values = [
        row["soh"]
        for row in ranking
    ]

    assert soh_values == sorted(soh_values)


# =====================================
# 5. Battery statistics
# =====================================

def test_query_battery_statistics():
    result = query_battery_statistics("B0006")

    assert result["total_cycles"] == 168
    assert result["avg_soh"] == pytest.approx(76.0)
    assert result["low_soh_cycles"] == 108
    assert result["low_soh_ratio"] == pytest.approx(64.29)


# =====================================
# 6. Anomaly detection
# =====================================

def test_query_battery_anomalies():
    result = query_battery_anomalies("B0006")

    assert result["threshold"] == 3.0
    assert result["anomaly_count"] == 4
    assert len(result["anomalies"]) == 4


def test_custom_anomaly_threshold():
    result = query_battery_anomalies(
        "B0006",
        threshold=5.0
    )

    assert result["anomaly_count"] == 3


def test_no_anomalies():
    result = query_battery_anomalies(
        "B0006",
        threshold=100.0
    )

    assert result["anomaly_count"] == 0
    assert result["anomalies"] == []
    assert "error" not in result


@pytest.mark.parametrize(
    "threshold",
    [0, -1, 101, "3", True, None, float("nan")]
)
def test_invalid_anomaly_threshold(threshold):
    with pytest.raises(ValueError):
        query_battery_anomalies(
            "B0006",
            threshold
        )


# =====================================
# 7. Unknown battery
# =====================================

@pytest.mark.parametrize(
    "tool",
    [
        query_battery_status,
        query_battery_history,
        query_battery_statistics,
        query_battery_anomalies,
    ]
)
def test_unknown_battery(tool):
    result = tool("B9999")

    assert result == {
        "error": "Battery not found",
        "battery_id": "B9999"
    }


# =====================================
# 8. Tool registry
# =====================================

def test_registry_consistency():

    schema_names = [
        tool["function"]["name"]
        for tool in TOOLS
    ]

    assert len(schema_names) == 13

    assert len(set(schema_names)) == len(schema_names)

    assert set(schema_names) == set(TOOL_REGISTRY)

    assert "estimate_battery_soh" in TOOL_REGISTRY

    assert "detect_battery_ml_anomalies" in TOOL_REGISTRY


def test_registry_functions_callable():
    assert all(
        callable(func)
        for func in TOOL_REGISTRY.values()
    )


def test_schema_matches_function_signature():
    for tool in TOOLS:
        definition = tool["function"]

        name = definition["name"]

        properties = definition["parameters"]["properties"]

        signature = inspect.signature(
            TOOL_REGISTRY[name]
        )

        assert set(properties) == set(signature.parameters)

        required = {
            param.name
            for param in signature.parameters.values()
            if param.default is inspect.Parameter.empty
        }

        assert required == set(
            definition["parameters"]["required"]
        )


def test_schema_json_serializable():
    serialized = json.dumps(
        TOOLS,
        ensure_ascii=False
    )

    assert json.loads(serialized) == TOOLS


def test_dynamic_tool_execution():
    name = "query_battery_status"

    arguments = {
        "battery_id": "B0006"
    }

    result = TOOL_REGISTRY[name](**arguments)

    assert result["battery_id"] == "B0006"
    assert result["cycle"] == 168

    json.dumps(result, allow_nan=False)

