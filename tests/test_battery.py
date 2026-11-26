
import pytest

from tools.battery import get_battery_status
from schemas.diagnosis import BatteryDiagnosis
from pydantic import ValidationError


def test_existing_battery():
    result = get_battery_status("DEMO001")

    assert result["battery_id"] == "DEMO001"
    assert result["soh"] == 75.0
    assert result["cycle"] == 120
    assert result["temperature"] == 32.5


def test_unknown_battery():
    result = get_battery_status("DEMO999")

    assert "error" in result


def test_lowercase_battery_id():
    result = get_battery_status("demo001")

    assert result["battery_id"] == "DEMO001"


def test_whitespace_battery_id():
    result = get_battery_status("  DEMO001  ")

    assert result["battery_id"] == "DEMO001"


def test_data_isolation():
    result = get_battery_status("DEMO001")
    result["soh"] = 0

    original = get_battery_status("DEMO001")

    assert original["soh"] == 75.0


@pytest.mark.parametrize("soh", [-10, 120])
def test_invalid_soh(soh):
    with pytest.raises(ValidationError):
        BatteryDiagnosis(
            battery_id="DEMO001",
            soh=soh,
            risk_level="medium",
            summary="Test",
            recommendations=[]
        )


def test_invalid_risk_level():
    with pytest.raises(ValidationError):
        BatteryDiagnosis(
            battery_id="DEMO001",
            soh=75.0,
            risk_level="unknown",
            summary="Test",
            recommendations=[]
        )

