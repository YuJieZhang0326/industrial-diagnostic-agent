
import json

import pytest

from services import model_service

from services.model_service import (
    FEATURES,
    load_model,
    get_model_info,
    predict_soh
)

from services.model_schema import (
    SOHFeatures,
    SOHEstimate
)

from tools.ml import estimate_battery_soh

from tools.registry import TOOL_REGISTRY


@pytest.fixture
def sample():
    return {
        "cycle": 50,
        "ambient_temperature": 24.0,
        "mean_voltage": 3.5,
        "min_voltage": 2.6,
        "max_voltage": 4.2,
        "mean_current": -1.8,
        "mean_temperature": 32.0,
        "max_temperature": 38.0,
        "discharge_time": 3000.0
    }


# =====================================
# 1. Model loading and metadata
# =====================================

def test_model_information():

    info = get_model_info()

    assert info["model_type"] == "XGBRegressor"
    assert info["feature_count"] == 9
    assert info["features"] == FEATURES
    assert info["n_estimators"] == 300
    assert info["max_depth"] == 3
    assert info["boosting_rounds"] == 300


def test_model_cache():

    load_model.cache_clear()

    try:
        model1 = load_model()
        model2 = load_model()

        assert model1 is model2

        cache = load_model.cache_info()

        assert cache.hits == 1
        assert cache.misses == 1

    finally:
        load_model.cache_clear()


# =====================================
# 2. Model inference
# =====================================

def test_predict_soh(sample):

    prediction = predict_soh(sample)

    assert isinstance(prediction, float)

    assert prediction == pytest.approx(
        81.7997,
        abs=0.001
    )


def test_feature_order_independence(sample):

    reversed_sample = dict(
        reversed(list(sample.items()))
    )

    assert predict_soh(
        reversed_sample
    ) == pytest.approx(
        predict_soh(sample)
    )


# =====================================
# 3. Missing and unexpected features
# =====================================

@pytest.mark.parametrize(
    "field",
    ["missing", "unexpected"]
)
def test_invalid_feature_fields(sample, field):

    if field == "missing":
        sample.pop("mean_voltage")

    else:
        sample["capacity"] = 1.5

    with pytest.raises(ValueError):
        predict_soh(sample)

    with pytest.raises(ValueError):
        SOHFeatures(**sample)


# =====================================
# 4. Invalid feature values
# =====================================

@pytest.mark.parametrize(
    "field, value",
    [
        ("cycle", 0),
        ("cycle", 2.5),
        ("cycle", True),
        ("discharge_time", 0),
        ("mean_voltage", 5.0),
        ("min_voltage", -1.0),
        ("mean_temperature", 50.0),
        ("mean_voltage", float("nan")),
        ("mean_current", float("inf")),
        ("mean_voltage", "3.5"),
    ]
)
def test_invalid_feature_values(
    sample,
    field,
    value
):

    sample[field] = value

    with pytest.raises(ValueError):
        predict_soh(sample)

    with pytest.raises(ValueError):
        SOHFeatures(**sample)


# =====================================
# 5. Pydantic input and output
# =====================================

def test_validated_inference(sample):

    validated = SOHFeatures(**sample)

    prediction = predict_soh(
        validated.model_dump()
    )

    result = SOHEstimate(
        model_name="xgboost_soh_model",
        predicted_soh=prediction
    )

    assert result.unit == "percent"

    assert result.estimation_type == (
        "post_discharge"
    )

    assert result.predicted_soh == pytest.approx(
        81.7997,
        abs=0.001
    )

    json.loads(result.model_dump_json())


# =====================================
# 6. Missing model file
# =====================================

def test_missing_model_file(
    monkeypatch,
    tmp_path
):

    load_model.cache_clear()

    try:
        monkeypatch.setattr(
            model_service,
            "MODEL_PATH",
            tmp_path / "missing_model.joblib"
        )

        with pytest.raises(FileNotFoundError):
            load_model()

    finally:
        load_model.cache_clear()


# =====================================
# 7. Real database inference
# =====================================

def test_estimate_real_battery():

    result = estimate_battery_soh("B0018")

    assert result["battery_id"] == "B0018"
    assert result["cycle"] == 132

    assert result["actual_soh"] == pytest.approx(
        72.2937,
        abs=0.001
    )

    assert result["predicted_soh"] == pytest.approx(
        74.7442,
        abs=0.001
    )

    assert result["signed_error_pp"] == pytest.approx(
        2.4505,
        abs=0.001
    )

    assert result["absolute_error_pp"] == pytest.approx(
        2.4505,
        abs=0.001
    )

    assert len(result["input_features"]) == 9

    assert "capacity" not in result["input_features"]
    assert "soh" not in result["input_features"]

    json.dumps(result, allow_nan=False)


def test_estimate_unknown_battery():

    result = estimate_battery_soh("B9999")

    assert result == {
        "error": "Battery not found",
        "battery_id": "B9999"
    }


def test_estimate_normalized_battery_id():

    result = estimate_battery_soh(" b0018 ")

    assert result["battery_id"] == "B0018"

    assert result["cycle"] == 132


# =====================================
# 8. Dynamic ML tool execution
# =====================================

def test_registered_ml_tool():

    tool = TOOL_REGISTRY["estimate_battery_soh"]

    result = tool(battery_id="B0018")

    assert result["battery_id"] == "B0018"

    assert result["predicted_soh"] == pytest.approx(
        74.7442,
        abs=0.001
    )

