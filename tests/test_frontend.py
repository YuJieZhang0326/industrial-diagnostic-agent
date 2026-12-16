from pathlib import Path
from unittest.mock import Mock

import pytest
from streamlit.testing.v1 import AppTest

from frontend import (
    dashboard,
    history,
    model_estimation,
    anomalies,
    chat,
    system_status
)

from frontend.api_client import APIError


APP_PATH = (
    Path(__file__).resolve().parents[1]
    / "frontend"
    / "app.py"
)


@pytest.fixture
def app(monkeypatch):

    def mock_status(battery_id):

        values = {
            "B0005": 71.38,
            "B0006": 58.25,
            "B0007": 75.75,
            "B0018": 72.2937
        }

        return {
            "battery_id": battery_id,
            "cycle": 132 if battery_id == "B0018" else 168,
            "soh": values[battery_id],
            "capacity": 1.3411,
            "mean_voltage": 3.4479,
            "mean_current": -1.7777,
            "mean_temperature": 31.28,
            "max_temperature": 38.37
        }

    monkeypatch.setattr(
        dashboard,
        "get_battery_status",
        mock_status
    )

    at = AppTest.from_file(
        str(APP_PATH),
        default_timeout=20
    ).run()

    assert not at.exception

    return at


def open_page(at, page):

    at.sidebar.radio[0].set_value(page).run()

    assert not at.exception


def get_metrics(at):

    return {
        metric.label: metric.value
        for metric in at.metric
    }


# 1. 健康总览
def test_dashboard(app):

    metrics = get_metrics(app)

    assert metrics["最新循环"] == "132"
    assert metrics["放电容量"] == "1.3411 Ah"

    assert len(app.sidebar.radio[0].options) == 6

    assert len(app.get("plotly_chart")) == 2


# 2. 切换电池
def test_battery_switch(app):

    app.sidebar.selectbox[0].set_value(
        "B0006"
    ).run()

    assert not app.exception
    assert get_metrics(app)["最新循环"] == "168"


# 3. 后端连接异常
def test_dashboard_error(app, monkeypatch):

    monkeypatch.setattr(
        dashboard,
        "get_battery_status",
        Mock(side_effect=APIError("连接失败"))
    )

    app.run()

    assert not app.exception
    assert any(
        "连接失败" in item.value
        for item in app.error
    )


# 4. 历史趋势页面
def test_history(app, monkeypatch):

    mock_history = Mock(
        return_value={
            "battery_id": "B0018",
            "record_count": 3,
            "records": [
                {"cycle": 130, "soh": 73.0, "capacity": 1.36},
                {"cycle": 131, "soh": 72.5, "capacity": 1.35},
                {"cycle": 132, "soh": 72.29, "capacity": 1.3411}
            ]
        }
    )

    monkeypatch.setattr(
        history,
        "get_battery_history",
        mock_history
    )

    open_page(app, "SOH 历史趋势")

    assert get_metrics(app)["记录数量"] == "3"
    assert len(app.get("plotly_chart")) == 2
    assert len(app.dataframe) == 1

    app.slider[0].set_value(20).run()

    assert not app.exception

    mock_history.assert_called_with(
        "B0018",
        limit=20
    )


# 5. XGBoost 模型估计页面
def test_model_estimation(app, monkeypatch):

    monkeypatch.setattr(
        model_estimation,
        "get_soh_estimate",
        Mock(
            return_value={
                "battery_id": "B0018",
                "cycle": 132,
                "model_name": "xgboost_soh_model",
                "actual_soh": 72.2937,
                "predicted_soh": 74.7442,
                "signed_error_pp": 2.4505,
                "absolute_error_pp": 2.4505,
                "input_features": {
                    "cycle": 132,
                    "ambient_temperature": 24.0,
                    "mean_voltage": 3.4479,
                    "min_voltage": 2.3656,
                    "max_voltage": 4.1858,
                    "mean_current": -1.7777,
                    "mean_temperature": 31.28,
                    "max_temperature": 38.37,
                    "discharge_time": 2742.843
                }
            }
        )
    )

    open_page(app, "SOH 模型估计")

    metrics = get_metrics(app)

    assert metrics["实际 SOH"] == "72.2937%"
    assert metrics["估计 SOH"] == "74.7442%"
    assert metrics["绝对误差"] == "2.4505 pp"

    assert len(app.get("plotly_chart")) == 1
    assert len(app.dataframe) == 1


# 6. 异常检测页面
def test_anomaly_page(app, monkeypatch):

    mock_anomalies = Mock(
        return_value={
            "data_scope": "non_training_battery",
            "total_evaluated_cycles": 131,
            "total_anomaly_candidates": 1,
            "candidate_rate_pct": 0.7634,
            "rule_anomaly_count": 1,
            "zscore_anomaly_count": 1,
            "iforest_anomaly_count": 1,
            "agreement_distribution": {
                "0": 130,
                "1": 0,
                "2": 0,
                "3": 1
            },
            "thresholds": {
                "rule_soh_change_pp": 3.0,
                "zscore": 3.0,
                "isolation_forest": 0.543939
            },
            "returned_records": 1,
            "records": [
                {
                    "cycle": 106,
                    "delta_soh_pp": 5.5912,
                    "zscore_max": 5.2868,
                    "iforest_score": 0.749846,
                    "rule_anomaly": True,
                    "zscore_anomaly": True,
                    "iforest_anomaly": True,
                    "agreement_count": 3,
                    "most_deviant_feature": "delta_mean_voltage",
                    "review_priority": "high_priority_review"
                }
            ]
        }
    )

    monkeypatch.setattr(
        anomalies,
        "get_battery_anomalies",
        mock_anomalies
    )

    open_page(app, "多维异常检测")

    assert get_metrics(app)["异常候选总数"] == "1"
    assert len(app.get("plotly_chart")) == 2
    assert len(app.dataframe) == 1

    app.slider[0].set_value(3).run()

    assert not app.exception

    mock_anomalies.assert_called_with(
        "B0018",
        limit=3
    )


# 7. 系统状态正常
def test_system_status(app, monkeypatch):

    monkeypatch.setattr(
        system_status,
        "get_health",
        Mock(return_value={"status": "ok"})
    )

    open_page(app, "系统状态")

    assert get_metrics(app)["连接状态"] == "已连接"
    assert len(app.success) == 1


# 8. 系统状态异常
def test_system_status_error(app, monkeypatch):

    monkeypatch.setattr(
        system_status,
        "get_health",
        Mock(side_effect=APIError("后端未启动"))
    )

    open_page(app, "系统状态")

    assert any(
        "后端未启动" in item.value
        for item in app.error
    )


# 9. 多轮对话与会话重置
def test_multi_turn_chat(app, monkeypatch):

    create = Mock(
        return_value={"session_id": "test-session"}
    )

    send = Mock(
        side_effect=[
            {
                "answer": "实际 SOH 为 72.29%。",
                "llm_calls": 2,
                "tool_call_count": 1,
                "elapsed_seconds": 1.2
            },
            {
                "answer": "估计 SOH 为 74.74%。",
                "llm_calls": 2,
                "tool_call_count": 1,
                "elapsed_seconds": 1.3
            }
        ]
    )

    monkeypatch.setattr(chat, "create_session", create)
    monkeypatch.setattr(chat, "send_chat_message", send)

    open_page(app, "AI 智能诊断")

    app.chat_input[0].set_value(
        "查询 B0018 的 SOH"
    ).run()

    assert not app.exception

    app.chat_input[0].set_value(
        "那它的估计值是多少？"
    ).run()

    assert not app.exception

    assert create.call_count == 1
    assert send.call_count == 2

    assert all(
        call.args[0] == "test-session"
        for call in send.call_args_list
    )

    assert len(
        app.session_state["diagnostic_messages"]
    ) == 4

    app.button[0].click().run()

    assert not app.exception

    assert app.session_state["diagnostic_session_id"] is None

    assert app.session_state["diagnostic_messages"] == []


# 10. AI 对话异常
def test_chat_failure(app, monkeypatch):

    monkeypatch.setattr(
        chat,
        "create_session",
        Mock(return_value={"session_id": "test-session"})
    )

    monkeypatch.setattr(
        chat,
        "send_chat_message",
        Mock(side_effect=APIError("请求超时"))
    )

    open_page(app, "AI 智能诊断")

    app.chat_input[0].set_value(
        "查询电池数据"
    ).run()

    assert not app.exception

    assert app.session_state[
        "diagnostic_chat_blocked"
    ] is True

    assert any(
        "请求超时" in item.value
        for item in app.error
    )
