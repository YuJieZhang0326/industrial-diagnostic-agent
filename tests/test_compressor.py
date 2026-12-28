"""Compressor tests on synthetic data and a temporary database."""

import numpy as np
import pandas as pd
import pytest

import database.connection as connection

from pipelines.load_compressor import (
    aggregate_minutes,
    save_minutes
)

from services.compressor_detection import (
    build_alerts,
    rolling_features,
    score_alerts
)


def make_raw(rows=12):

    return pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-02-01", periods=rows, freq="10s"
        ).astype(str),
        "TP2": 0.0,
        "TP3": np.linspace(8, 9, rows),
        "Reservoirs": 9.0,
        "DV_pressure": 0.0,
        "Motor_current": 4.0,
        "Oil_temperature": 60.0,
        "DV_eletric": [1.0, 0.0] * (rows // 2),
        "LPS": 0.0
    })


def make_minutes(load, start="2020-02-01"):

    return pd.DataFrame({
        "minute": pd.date_range(
            start, periods=len(load), freq="min"
        ),
        "load_ratio": load,
        "motor_current_mean": 4.0,
        "oil_temp_mean": 60.0,
        "dv_pressure_mean": 0.0,
        "tp3_mean": 9.0,
        "tp3_min": 8.0
    })


def test_aggregation():

    result = aggregate_minutes(make_raw())

    assert result["sample_count"].tolist() == [6, 6]
    assert result["load_ratio"].tolist() == [0.5, 0.5]
    assert result["tp3_min"].iloc[0] == 8.0


def test_gaps_are_not_filled():

    raw = make_raw()

    raw.loc[6:, "timestamp"] = pd.date_range(
        "2020-02-01 05:00", periods=6, freq="10s"
    ).astype(str)

    assert len(aggregate_minutes(raw)) == 2


@pytest.mark.parametrize("change", [
    lambda d: d.drop(columns="LPS"),
    lambda d: d.assign(TP2=np.nan),
    lambda d: pd.concat([d, d])
])
def test_invalid_source_is_rejected(change):

    with pytest.raises(ValueError):
        aggregate_minutes(change(make_raw()))


def test_loading_twice_does_not_duplicate(tmp_path, monkeypatch):

    monkeypatch.setattr(
        connection, "DB_PATH", tmp_path / "test.db"
    )

    minutes = aggregate_minutes(make_raw())

    save_minutes(minutes)
    save_minutes(minutes)

    conn = connection.get_connection()

    try:
        count = conn.execute(
            "SELECT COUNT(*) FROM compressor_minutes"
        ).fetchone()[0]
    finally:
        conn.close()

    assert count == 2


def test_rolling_features_ignore_the_future():

    load = [0.1] * 120 + [1.0] * 120

    full = rolling_features(make_minutes(load))

    past = rolling_features(make_minutes(load[:120]))

    pd.testing.assert_frame_equal(
        full.loc[past.index], past, check_freq=False
    )


def test_sparse_hours_are_not_scored():

    assert rolling_features(make_minutes([1.0] * 20)).empty


def test_alerts_merge_only_short_gaps():

    times = pd.to_datetime([
        "2020-02-01 00:00",
        "2020-02-01 00:30",
        "2020-02-01 05:00"
    ])

    alerts = build_alerts(
        pd.Series([1.0, 0.96, 0.97], index=times), 0.95
    )

    assert len(alerts) == 2
    assert alerts["end"].iloc[0] == times[1]


def test_scoring_separates_unreported_alerts():

    alerts = pd.DataFrame({
        "start": pd.to_datetime(
            ["2020-04-18 01:00", "2020-04-25 00:00"]
        ),
        "end": pd.to_datetime(
            ["2020-04-18 03:00", "2020-04-25 02:00"]
        ),
        "peak_score": [1.0, 1.0]
    })

    result = score_alerts(
        alerts,
        {
            "A": ("2020-04-18 00:00", "2020-04-18 23:59"),
            "B": ("2020-05-01 00:00", "2020-05-01 23:59")
        },
        observed_minutes=7 * 24 * 60
    )

    assert result["events"]["A"]["delay_minutes"] == 60
    assert result["events"]["B"]["detected"] is False
    assert result["unreported_per_week"] == 1.0
    assert result["unreported_hours"] == 2.0


def test_no_alerts():

    empty = build_alerts(
        pd.Series(
            [0.1],
            index=pd.to_datetime(["2020-02-01"])
        ),
        0.95
    )

    result = score_alerts(
        empty,
        {"A": ("2020-04-18 00:00", "2020-04-18 23:59")},
        observed_minutes=10080
    )

    assert result["alerts"] == 0
    assert result["events"]["A"]["detected"] is False
