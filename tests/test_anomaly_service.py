
import json

import pandas as pd
import pytest

from pipelines.anomaly_features import (
    RAW_FEATURES,
    DELTA_FEATURES,
    load_anomaly_data,
    build_delta_features,
    split_anomaly_data,
    detect_zscore_anomalies
)

from services import anomaly_service

from services.anomaly_service import (
    load_anomaly_model,
    get_anomaly_model_info,
    analyze_battery_anomalies
)

from tools.registry import TOOL_REGISTRY


@pytest.fixture(scope="module")
def battery_result():
    return analyze_battery_anomalies(
        "B0018",
        limit=100
    )


# =====================================
# 1. Feature engineering
# =====================================

def test_dataset_split():

    raw = load_anomaly_data()
    data = build_delta_features(raw)

    train, test = split_anomaly_data(data)

    assert len(raw) == 636
    assert len(data) == 632
    assert len(train) == 501
    assert len(test) == 131

    assert set(train["battery_id"]) == {
        "B0005", "B0006", "B0007"
    }

    assert set(test["battery_id"]) == {
        "B0018"
    }

    assert len(DELTA_FEATURES) == 5

    assert data["cycle_gap"].eq(1).all()


def test_delta_feature_grouping():

    rows = []

    for battery, cycle in [
        ("A", 1),
        ("A", 2),
        ("A", 4),
        ("A", 5),
        ("B", 1),
        ("B", 2)
    ]:

        rows.append({
            "battery_id": battery,
            "cycle": cycle,
            "soh": 100.0 - cycle,
            **{
                feature: float(cycle)
                for feature in RAW_FEATURES
            }
        })

    data = build_delta_features(
        pd.DataFrame(rows)
    )

    assert list(zip(
        data["battery_id"],
        data["cycle"]
    )) == [
        ("A", 2),
        ("A", 5),
        ("B", 2)
    ]

    assert data["delta_mean_voltage"].eq(1).all()


# =====================================
# 2. Z-Score detection
# =====================================

def test_zscore_training_reference():

    train = pd.DataFrame({
        feature: [0.0, 2.0]
        for feature in DELTA_FEATURES
    })

    test = pd.DataFrame({
        feature: [4.0, 1.0]
        for feature in DELTA_FEATURES
    })

    test["delta_soh"] = [-3.0, 2.9]

    result = detect_zscore_anomalies(
        train,
        test,
        threshold=3.0
    )

    assert result["zscore_max"].tolist() == [
        3.0, 0.0
    ]

    assert result["zscore_anomaly"].tolist() == [
        True, False
    ]

    assert result["rule_anomaly"].tolist() == [
        True, False
    ]


@pytest.mark.parametrize(
    "threshold",
    [0, -1, True, "3", float("nan"),
     float("inf"), None]
)
def test_invalid_zscore_threshold(threshold):

    with pytest.raises(ValueError):

        detect_zscore_anomalies(
            pd.DataFrame(),
            pd.DataFrame(),
            threshold=threshold
        )


def test_zero_variance_feature():

    train = pd.DataFrame({
        feature: [1.0, 1.0]
        for feature in DELTA_FEATURES
    })

    with pytest.raises(ValueError):

        detect_zscore_anomalies(
            train,
            train.copy()
        )


# =====================================
# 3. Model loading and caching
# =====================================

def test_anomaly_model_information():

    info = get_anomaly_model_info()

    assert info["model_type"] == "IsolationForest"
    assert info["feature_count"] == 5
    assert info["n_estimators"] == 200
    assert info["max_samples"] == 256
    assert info["contamination"] == 0.05

    assert info["features"] == DELTA_FEATURES

    assert info["anomaly_threshold"] == pytest.approx(
        0.543939,
        abs=0.000001
    )


def test_anomaly_model_cache():

    load_anomaly_model.cache_clear()

    try:

        model1 = load_anomaly_model()
        model2 = load_anomaly_model()

        assert model1 is model2

        cache = load_anomaly_model.cache_info()

        assert cache.hits == 1
        assert cache.misses == 1

    finally:

        load_anomaly_model.cache_clear()


def test_missing_anomaly_model(
    monkeypatch,
    tmp_path
):

    load_anomaly_model.cache_clear()

    try:

        monkeypatch.setattr(
            anomaly_service,
            "MODEL_PATH",
            tmp_path / "missing.joblib"
        )

        with pytest.raises(FileNotFoundError):

            load_anomaly_model()

    finally:

        load_anomaly_model.cache_clear()


# =====================================
# 4. Real battery anomaly analysis
# =====================================

def test_b0018_anomaly_summary(battery_result):

    result = battery_result

    assert result["battery_id"] == "B0018"

    assert result["data_scope"] == (
        "non_training_battery"
    )

    assert result["total_evaluated_cycles"] == 131

    assert result["rule_anomaly_count"] == 5
    assert result["zscore_anomaly_count"] == 6
    assert result["iforest_anomaly_count"] == 7

    assert result["total_anomaly_candidates"] == 7

    assert result["candidate_rate_pct"] == pytest.approx(
        5.3435,
        abs=0.0001
    )

    assert result["agreement_distribution"] == {
        "0": 124,
        "1": 0,
        "2": 3,
        "3": 4
    }

    json.dumps(result, allow_nan=False)


def test_anomaly_record_details(battery_result):

    records = battery_result["records"]

    assert len(records) == 7

    assert [r["cycle"] for r in records] == [
        106, 46, 121, 40, 91, 5, 56
    ]

    assert records[0]["iforest_score"] == pytest.approx(
        0.749846,
        abs=0.000001
    )

    priorities = {
        1: "standard_review",
        2: "priority_review",
        3: "high_priority_review"
    }

    for record in records:

        count = record["agreement_count"]

        assert count == len(
            record["matched_methods"]
        )

        assert count == sum([
            record["rule_anomaly"],
            record["zscore_anomaly"],
            record["iforest_anomaly"]
        ])

        assert record["review_priority"] == (
            priorities[count]
        )

        assert set(record["delta_features"]) == set(
            DELTA_FEATURES
        )


# =====================================
# 5. Parameter validation
# =====================================

@pytest.mark.parametrize(
    "limit",
    [1, 3, 100]
)
def test_anomaly_result_limit(limit):

    result = analyze_battery_anomalies(
        "B0018",
        limit=limit
    )

    assert result["total_evaluated_cycles"] == 131

    assert result["total_anomaly_candidates"] == 7

    assert result["returned_records"] == min(
        limit, 7
    )

    assert len(result["records"]) == min(
        limit, 7
    )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 101, 2.5, True, "3", None]
)
def test_invalid_anomaly_limit(limit):

    with pytest.raises(ValueError):

        analyze_battery_anomalies(
            "B0018",
            limit=limit
        )


@pytest.mark.parametrize(
    "battery_id",
    ["", "   ", None, 123, True]
)
def test_invalid_anomaly_battery_id(battery_id):

    with pytest.raises(ValueError):

        analyze_battery_anomalies(battery_id)


def test_unknown_anomaly_battery():

    result = analyze_battery_anomalies("B9999")

    assert result == {
        "error": "Battery not found",
        "battery_id": "B9999"
    }


def test_normalized_anomaly_battery_id():

    result = analyze_battery_anomalies(
        " b0018 "
    )

    assert result["battery_id"] == "B0018"


def test_training_battery_scope():

    result = analyze_battery_anomalies(
        "B0005"
    )

    assert result["data_scope"] == (
        "training_battery_in_sample"
    )

    assert result["total_evaluated_cycles"] == 167


# =====================================
# 6. Agent integration
# =====================================

def test_registered_anomaly_tool():

    tool = TOOL_REGISTRY[
        "detect_battery_ml_anomalies"
    ]

    result = tool(
        battery_id="B0018",
        limit=3
    )

    assert result["returned_records"] == 3

    assert result["total_anomaly_candidates"] == 7


def test_agent_module_import():

    from examples.basic_agent import run_agent

    assert callable(run_agent)

