
from uuid import UUID

import pytest

from fastapi.testclient import TestClient

from langchain_core.messages import (
    AIMessage,
    HumanMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from api.main import app

from api.session_manager import SessionManager

import api.agent_routes as agent_routes
import api.battery_routes as battery_routes
import api.session_routes as session_routes


# ========================================
# 测试 Fixtures
# ========================================

@pytest.fixture
def client():

    with TestClient(
        app,
        raise_server_exceptions=False
    ) as test_client:

        yield test_client


@pytest.fixture
def manager(monkeypatch):

    instance = SessionManager()

    monkeypatch.setattr(
        session_routes,
        "session_manager",
        instance
    )

    return instance


def mock_agent_result():

    return {
        "answer": "B0018实际SOH为72.29%",
        "llm_calls": 2,
        "tool_call_count": 1
    }


# ========================================
# 系统接口测试
# ========================================

def test_root(client):

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["service"] == "工业设备智能诊断系统"
    assert data["status"] == "running"
    assert data["docs"] == "/docs"


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ========================================
# 电池业务接口测试
# ========================================

def test_battery_status(client):

    response = client.get(
        "/api/batteries/B0018/status"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["battery_id"] == "B0018"
    assert data["cycle"] == 132

    assert data["soh"] == pytest.approx(
        72.2937, abs=0.05
    )


def test_battery_history(client):

    response = client.get(
        "/api/batteries/B0018/history?limit=5"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["record_count"] == 5
    assert len(data["records"]) == 5


def test_battery_soh(client):

    response = client.get(
        "/api/batteries/B0018/soh"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_soh"] == pytest.approx(
        74.7442, abs=0.05
    )

    assert data["signed_error_pp"] == pytest.approx(
        2.4505, abs=0.05
    )


def test_battery_anomalies(client):

    response = client.get(
        "/api/batteries/B0018/anomalies"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_evaluated_cycles"] == 131
    assert data["total_anomaly_candidates"] == 7
    assert data["returned_records"] == 7


def test_anomaly_limit(client):

    response = client.get(
        "/api/batteries/B0018/anomalies?limit=2"
    )

    assert response.status_code == 200

    data = response.json()

    assert data["total_anomaly_candidates"] == 7
    assert data["returned_records"] == 2
    assert len(data["records"]) == 2


def test_unknown_battery(client):

    response = client.get(
        "/api/batteries/B9999/status"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "未找到指定电池"
    )


@pytest.mark.parametrize(
    "path",
    [
        "/api/batteries/B0018/history?limit=0",
        "/api/batteries/B0018/history?limit=101",
        "/api/batteries/B0018/history?limit=abc",
        "/api/batteries/B0018/anomalies?limit=-1",
        "/api/batteries/B0018/anomalies?limit=11"
    ]
)
def test_invalid_battery_limits(client, path):

    response = client.get(path)

    assert response.status_code == 422
    assert isinstance(response.json()["errors"], list)


# ========================================
# 单轮 Agent API 测试
# ========================================

def test_agent_chat(client, monkeypatch):

    def fake_agent(question):

        assert question == "查询B0018"

        return mock_agent_result()

    monkeypatch.setattr(
        agent_routes,
        "run_graph_agent",
        fake_agent
    )

    response = client.post(
        "/api/agent/chat",
        json={"question": "  查询B0018  "}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"] == "B0018实际SOH为72.29%"
    assert data["llm_calls"] == 2
    assert data["tool_call_count"] == 1
    assert data["elapsed_seconds"] >= 0


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "A" * 2001},
        {"question": "你好", "extra": True}
    ]
)
def test_invalid_agent_request(
    client,
    monkeypatch,
    payload
):

    def forbidden_call(question):

        pytest.fail("Invalid request reached Agent")

    monkeypatch.setattr(
        agent_routes,
        "run_graph_agent",
        forbidden_call
    )

    response = client.post(
        "/api/agent/chat",
        json=payload
    )

    assert response.status_code == 422

    data = response.json()

    assert isinstance(data["detail"], str)
    assert isinstance(data["errors"], list)

    for error in data["errors"]:

        assert "input" not in error


def test_agent_failure(client, monkeypatch):

    def broken_agent(question):

        raise RuntimeError("Private internal error")

    monkeypatch.setattr(
        agent_routes,
        "run_graph_agent",
        broken_agent
    )

    response = client.post(
        "/api/agent/chat",
        json={"question": "测试"}
    )

    assert response.status_code == 500

    assert "Private internal error" not in response.text

    assert "X-Request-ID" in response.headers


# ========================================
# 多轮会话 API 测试
# ========================================

def test_create_session(client, manager):

    response = client.post(
        "/api/agent/sessions"
    )

    assert response.status_code == 201

    session_id = response.json()["session_id"]

    assert UUID(session_id).version == 4
    assert manager.session_exists(session_id)


def test_unique_sessions(client, manager):

    first = client.post("/api/agent/sessions")
    second = client.post("/api/agent/sessions")

    assert first.status_code == 201
    assert second.status_code == 201

    assert (
        first.json()["session_id"]
        != second.json()["session_id"]
    )


def test_session_chat(
    client,
    manager,
    monkeypatch
):

    session_id = manager.create_session()

    def fake_chat(session_id, question):

        assert question == "那它的异常情况呢？"

        return {
            "session_id": session_id,
            "answer": "B0018有7个异常候选",
            "llm_calls": 2,
            "tool_call_count": 1,
            "elapsed_seconds": 1.25
        }

    monkeypatch.setattr(
        manager,
        "chat",
        fake_chat
    )

    response = client.post(
        f"/api/agent/sessions/{session_id}/chat",
        json={"question": "那它的异常情况呢？"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["session_id"] == session_id
    assert data["tool_call_count"] == 1


def test_unknown_session(client, manager):

    response = client.post(
        "/api/agent/sessions/unknown/chat",
        json={"question": "你好"}
    )

    assert response.status_code == 404


def test_invalid_session_question(
    client,
    manager
):

    session_id = manager.create_session()

    response = client.post(
        f"/api/agent/sessions/{session_id}/chat",
        json={"question": "   "}
    )

    assert response.status_code == 422


def test_session_failure(
    client,
    manager,
    monkeypatch
):

    session_id = manager.create_session()

    def broken_chat(session_id, question):

        raise RuntimeError("Private session error")

    monkeypatch.setattr(
        manager,
        "chat",
        broken_chat
    )

    response = client.post(
        f"/api/agent/sessions/{session_id}/chat",
        json={"question": "测试"}
    )

    assert response.status_code == 500

    assert "Private session error" not in response.text


# ========================================
# 真实 LangGraph 状态隔离测试
# 使用模拟模型节点，不调用 DeepSeek
# ========================================

def build_fake_graph(checkpointer=None):

    def fake_model(state):

        history = [
            message.content
            for message in state["messages"]
            if isinstance(message, HumanMessage)
        ]

        return {
            "messages": [
                AIMessage(
                    content=" | ".join(history)
                )
            ]
        }

    graph = StateGraph(MessagesState)

    graph.add_node("model", fake_model)

    graph.add_edge(START, "model")
    graph.add_edge("model", END)

    return graph.compile(
        checkpointer=checkpointer
    )


def test_session_memory_and_isolation(
    manager,
    monkeypatch
):

    monkeypatch.setattr(
        "api.session_manager.build_agent",
        build_fake_graph
    )

    session_a = manager.create_session()
    session_b = manager.create_session()

    first_a = manager.chat(session_a, "B0018")
    first_b = manager.chat(session_b, "B0005")

    second_a = manager.chat(session_a, "查询异常")
    second_b = manager.chat(session_b, "查询SOH")

    assert first_a["answer"] == "B0018"
    assert first_b["answer"] == "B0005"

    assert second_a["answer"] == "B0018 | 查询异常"
    assert second_b["answer"] == "B0005 | 查询SOH"

    assert "B0005" not in second_a["answer"]
    assert "B0018" not in second_b["answer"]

    for result in [
        first_a,
        first_b,
        second_a,
        second_b
    ]:

        assert result["llm_calls"] == 1
        assert result["tool_call_count"] == 0


def test_session_manager_unknown_id(manager):

    with pytest.raises(KeyError):

        manager.chat("unknown", "你好")


# ========================================
# 中间件与异常处理测试
# ========================================

def test_request_id_unique(client):

    first = client.get("/health")
    second = client.get("/health")

    first_id = first.headers["X-Request-ID"]
    second_id = second.headers["X-Request-ID"]

    assert len(first_id) == 32
    assert len(second_id) == 32
    assert first_id != second_id


def test_unknown_route(client):

    response = client.get("/unknown")

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "请求的资源不存在。"
    )

    assert "X-Request-ID" in response.headers


def test_method_not_allowed(client):

    response = client.post("/health")

    assert response.status_code == 405

    assert "allow" in response.headers
    assert "X-Request-ID" in response.headers


def test_unhandled_exception(
    client,
    monkeypatch
):

    def broken_database(battery_id):

        raise RuntimeError("Sensitive database error")

    monkeypatch.setattr(
        battery_routes,
        "query_battery_status",
        broken_database
    )

    response = client.get(
        "/api/batteries/B0018/status"
    )

    assert response.status_code == 500

    assert "Sensitive database error" not in response.text

    assert len(response.headers["X-Request-ID"]) == 32

    assert response.json()["detail"] == (
        "服务器内部处理失败，请稍后重试。"
    )


# ========================================
# OpenAPI 文档测试
# ========================================

def test_swagger_page(client):

    response = client.get("/docs")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_openapi_schema(client):

    response = client.get("/openapi.json")

    assert response.status_code == 200

    schema = response.json()

    assert len(schema["paths"]) == 9

    assert schema["info"]["title"] == (
        "工业设备智能诊断系统"
    )


def test_openapi_validation_response(client):

    schema = client.get("/openapi.json").json()

    count = 0

    for path in schema["paths"].values():

        for operation in path.values():

            if not isinstance(operation, dict):

                continue

            responses = operation.get("responses", {})

            if "422" not in responses:

                continue

            error_schema = responses["422"]["content"][
                "application/json"
            ]["schema"]

            properties = error_schema["properties"]

            assert properties["detail"]["type"] == "string"
            assert properties["errors"]["type"] == "array"

            count += 1

    assert count == 6

