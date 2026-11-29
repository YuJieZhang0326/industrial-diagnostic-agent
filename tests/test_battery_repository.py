import pytest

from repositories.battery_repository import (
    get_battery_ranking,
    get_battery_statistics,
    detect_soh_anomalies,
)


def test_battery_ranking_count():
    result = get_battery_ranking()

    assert len(result) == 4


def test_battery_ranking_order():
    result = get_battery_ranking()

    soh_values = [row["soh"] for row in result]

    assert soh_values == sorted(soh_values)


def test_battery_ranking_first():
    result = get_battery_ranking()

    assert result[0]["battery_id"] == "B0006"
    assert result[0]["soh"] == pytest.approx(58.25)
    assert result[0]["risk_level"] == "critical"


def test_battery_statistics():
    result = get_battery_statistics("B0006")

    assert result is not None
    assert result["total_cycles"] == 168
    assert result["avg_soh"] == pytest.approx(76.0)
    assert result["min_soh"] == pytest.approx(56.69)
    assert result["low_soh_cycles"] == 108
    assert result["low_soh_ratio"] == pytest.approx(64.29)


def test_statistics_unknown_battery():
    result = get_battery_statistics("UNKNOWN")

    assert result is None


def test_detect_anomalies():
    result = detect_soh_anomalies("B0006")

    assert len(result) == 4
    assert result[0]["cycle"] == 90
    assert result[0]["soh_change"] == pytest.approx(7.46)
    assert result[0]["anomaly_type"] == "sudden_increase"


def test_custom_threshold():
    result = detect_soh_anomalies(
        "B0006",
        threshold=5.0
    )

    assert len(result) == 3


def test_anomaly_unknown_battery():
    result = detect_soh_anomalies("UNKNOWN")

    assert result == []


@pytest.mark.parametrize(
    "threshold",
    [0, -1, 101]
)
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        detect_soh_anomalies(
            "B0006",
            threshold=threshold
        )

