"""Tests on synthetic data only."""

import numpy as np
import pandas as pd
import pytest

from pipelines.inspect_compressor import profile
from pipelines.train_soh_model import charge_formula, evaluate


def make_batteries():

    frames = []

    for number in range(3):

        cycle = np.arange(1, 31)
        time = 3600.0 - 20 * cycle - number * 10

        frames.append(pd.DataFrame({
            "battery_id": f"T{number}",
            "cycle": cycle,
            "ambient_temperature": 24.0,
            "mean_voltage": 3.5,
            "min_voltage": 2.6,
            "max_voltage": 4.2,
            "mean_current": -2.0,
            "mean_temperature": 32.0,
            "max_temperature": 38.0,
            "discharge_time": time,
            "soh": time / time[0] * 100
        }))

    return pd.concat(frames, ignore_index=True)


def test_charge_formula_recovers_constant_current_soh():

    battery = make_batteries().query("battery_id == 'T0'")

    np.testing.assert_allclose(
        charge_formula(battery),
        battery["soh"]
    )


def test_every_battery_is_held_out_once():

    result = evaluate(make_batteries())

    assert set(result["test_battery"]) == {"T0", "T1", "T2"}
    assert result.groupby("test_battery").size().eq(3).all()


def test_profile_reports_gaps_and_failure_rows():

    times = [
        "2020-04-17 23:59:50",
        "2020-04-18 00:00:00",
        "2020-04-18 00:00:10",
        "2020-04-18 02:00:10"
    ]

    result = profile(pd.DataFrame({
        "Unnamed: 0": range(4),
        "timestamp": times,
        "TP2": [0.0, 1.0, 2.0, 3.0]
    }))

    assert result["columns"] == ["timestamp", "TP2"]
    assert result["gaps_over_10_min"] == 1
    assert result["longest_gap_hours"] == 2.0
    assert result["rows_in_failure_windows"]["F1"] == 3


def test_profile_requires_timestamp():

    with pytest.raises(ValueError):
        profile(pd.DataFrame({"TP2": [1.0]}))
