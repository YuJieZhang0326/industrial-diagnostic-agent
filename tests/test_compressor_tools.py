"""Compressor tool tests on a temporary database. No LLM needed."""

import json

import numpy as np
import pandas as pd
import pytest

import database.connection as connection
import repositories.battery_repository as battery_repository
import tools.knowledge as knowledge_module

from agent.basic_agent import SYSTEM_PROMPT

from pipelines.inspect_compressor import FAILURE_WINDOWS
from pipelines.load_compressor import save_minutes

from rag.document_loader import DOCUMENT_DIR, load_documents
from rag.text_splitter import split_documents
from rag.vector_store import COMPRESSOR_DOCUMENT_DIR

from tools.compressor import (
    compare_compressor_windows,
    detect_compressor_anomalies,
    list_equipment,
    parse_window,
    query_compressor_window,
    times_reference
)

from tools.registry import TOOLS


@pytest.fixture
def compressor_db(tmp_path, monkeypatch):
    """Two days: loaded from 10:00 to 14:00 on 2 March."""

    path = tmp_path / "test.db"

    monkeypatch.setattr(connection, "DB_PATH", path)
    monkeypatch.setattr(battery_repository, "DB_PATH", path)

    minute = pd.date_range(
        "2020-03-01", "2020-03-02 23:59", freq="min"
    )

    load = np.where(np.arange(len(minute)) % 10 == 0, 1.0, 0.0)

    leak = (
        (minute >= "2020-03-02 10:00")
        & (minute < "2020-03-02 14:00")
    )

    load[leak] = 1.0

    save_minutes(pd.DataFrame({
        "minute": minute,
        "sample_count": 6,
        "tp2_mean": 1.0,
        "tp3_mean": 9.0,
        "tp3_min": 8.0,
        "reservoirs_mean": 9.0,
        "dv_pressure_mean": 0.0,
        "motor_current_mean": 2.0,
        "oil_temp_mean": 60.0,
        "oil_temp_max": 65.0,
        "load_ratio": load,
        "lps_active": 0
    }))


def test_date_only_end_includes_the_day():

    start, end = parse_window("2020-03-01", "2020-03-01")

    assert end - start == pd.Timedelta(days=1)


@pytest.mark.parametrize("start, end", [
    ("2020-03-02", "2020-03-01"),
    ("2020-03-01", "2020-03-20"),
    ("昨晚", "今天"),
    ("", "2020-03-01")
])
def test_invalid_window(start, end):

    with pytest.raises(ValueError):
        parse_window(start, end)


def test_alert_is_found(compressor_db):

    result = detect_compressor_anomalies(
        " c0001 ", "2020-03-02", "2020-03-02"
    )

    assert result["alert_count"] == 1
    assert result["alerts"][0]["start"].startswith("2020-03-02T10:5")
    assert result["alerts"][0]["started_before_window"] is False
    assert result["window"]["data_coverage"] == 1.0

    json.dumps(result, allow_nan=False)


def test_alert_already_active(compressor_db):

    result = detect_compressor_anomalies(
        "C0001", "2020-03-02T12:00", "2020-03-02T13:00"
    )

    assert result["alerts"][0]["started_before_window"] is True


def test_normal_day_has_no_alert(compressor_db):

    result = detect_compressor_anomalies(
        "C0001", "2020-03-01", "2020-03-01"
    )

    assert result["status"] == "ok"
    assert result["alert_count"] == 0
    assert "does not prove" in result["disclaimer"]


def test_missing_data_is_not_normal(compressor_db):

    for tool in (
        query_compressor_window,
        detect_compressor_anomalies
    ):

        result = tool("C0001", "2021-01-05", "2021-01-05")

        assert result["status"] == "no_data"
        assert "alert_count" not in result
        assert result["available_period"]["data_end"].startswith(
            "2020-03-02"
        )


def test_too_little_data(compressor_db):

    # The last minutes only: 23:50 to 23:59, without lookback.
    conn = connection.get_connection()

    with conn:
        conn.execute(
            "DELETE FROM compressor_minutes "
            "WHERE minute >= '2020-03-02T18:00' "
            "AND minute < '2020-03-02T23:50'"
        )

    conn.close()

    result = detect_compressor_anomalies(
        "C0001", "2020-03-02T23:50", "2020-03-02T23:59"
    )

    assert result["status"] == "insufficient_data"


def test_low_coverage_is_not_reported_as_normal(compressor_db):

    conn = connection.get_connection()

    with conn:
        conn.execute(
            "DELETE FROM compressor_minutes "
            "WHERE minute >= '2020-03-01T02:00' "
            "AND minute < '2020-03-02T00:00'"
        )

    conn.close()

    result = detect_compressor_anomalies(
        "C0001", "2020-03-01", "2020-03-01"
    )

    assert result["status"] == "insufficient_data"
    assert "alert_count" not in result


@pytest.mark.parametrize("equipment_id", ["C0009", "B0018"])
def test_unknown_compressor(compressor_db, equipment_id):

    result = query_compressor_window(
        equipment_id, "2020-03-01", "2020-03-01"
    )

    assert result["error"] == "Compressor not found"


def test_compare_windows(compressor_db):

    result = compare_compressor_windows(
        "C0001",
        "2020-03-01", "2020-03-01",
        "2020-03-02", "2020-03-02"
    )

    assert result["status"] == "ok"
    assert result["difference_b_minus_a"][
        "load_ratio_percent"
    ] == pytest.approx(15, abs=0.1)

    # The weekly or daily mean must not hide an alert.
    assert result["detection"]["window_a"]["alert_count"] == 0
    assert result["detection"]["window_b"]["alert_count"] == 1

    json.dumps(result, allow_nan=False)


def test_times_reference():

    assert times_reference(16.08, 6.07) == 2.6
    assert times_reference(16.08, None) is None


def test_list_equipment(compressor_db):

    record = list_equipment()["equipment"][0]

    assert record["equipment_id"] == "C0001"
    assert record["data_start"] == "2020-03-01T00:00"


def test_knowledge_stores_are_separate():

    battery = {
        d.metadata["source"] for d in load_documents(DOCUMENT_DIR)
    }

    compressor = {
        d.metadata["source"]
        for d in load_documents(COMPRESSOR_DOCUMENT_DIR)
    }

    assert compressor == {"compressor_leak.md"}
    assert not battery & compressor


def test_compressor_knowledge_uses_its_own_store(monkeypatch):

    chunks = split_documents(
        load_documents(COMPRESSOR_DOCUMENT_DIR)
    )

    monkeypatch.setattr(
        knowledge_module,
        "get_compressor_store",
        lambda: ("index", chunks)
    )

    monkeypatch.setattr(
        knowledge_module,
        "retrieve_faiss",
        lambda query, index, chunks, top_k: []
    )

    result = knowledge_module.search_compressor_knowledge("泄漏")

    assert result["total_candidates"] == len(chunks)


def test_failure_reports_are_not_visible_to_agent():
    """The answers must stay out of everything the Agent reads."""

    visible = SYSTEM_PROMPT + json.dumps(
        TOOLS, ensure_ascii=False
    )

    for directory in (DOCUMENT_DIR, COMPRESSOR_DOCUMENT_DIR):
        for document in load_documents(directory):
            visible += document.page_content

    for start, end in FAILURE_WINDOWS.values():

        for moment in (start, end):

            day = pd.Timestamp(moment)

            for text in (
                f"{day:%Y-%m-%d}",
                f"{day:%m-%d}",
                f"{day.month}月{day.day}日",
                f"{day.month} 月 {day.day} 日"
            ):
                assert text not in visible
