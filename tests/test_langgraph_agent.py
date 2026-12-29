
import json

import pytest

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.graph import END
from langgraph.errors import GraphRecursionError

from agent import langgraph_agent
from examples import graph_debug

from agent.langgraph_agent import (
    build_agent,
    should_continue,
    run_graph_agent
)

from examples.memory_agent import (
    build_memory_agent,
    run_conversation
)

from tools.langchain_tools import LANGCHAIN_TOOLS
from tools.registry import TOOLS, TOOL_REGISTRY


# =====================================
# 1. Mock LLM
# =====================================

class FakeModel:

    def __init__(self, responses):

        self.responses = iter(responses)
        self.inputs = []
        self.bound_tools = []

    def bind_tools(self, tools):

        self.bound_tools = list(tools)

        return self

    def invoke(self, messages):

        self.inputs.append(list(messages))

        return next(self.responses)


def request_tools(
    *names,
    battery_id="B0018",
    suffix=""
):

    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": name,
                "args": {
                    "battery_id": battery_id
                },
                "id": f"call_{name}_{suffix}",
                "type": "tool_call"
            }
            for name in names
        ]
    )


def extract_tool_messages(result):

    return [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]


# =====================================
# 2. Tool adapter tests
# =====================================

def test_tool_adapter():

    tools = {
        tool.name: tool
        for tool in LANGCHAIN_TOOLS
    }

    assert len(tools) == 13
    assert set(tools) == set(TOOL_REGISTRY)

    for spec in TOOLS:

        definition = spec["function"]

        tool = tools[definition["name"]]

        assert tool.description == (
            definition["description"]
        )

        assert tool.args == (
            definition["parameters"]["properties"]
        )


# =====================================
# 3. Conditional routing tests
# =====================================

def test_route_without_tools():

    state = {
        "messages": [
            AIMessage(content="Final answer")
        ]
    }

    assert should_continue(state) == END


def test_route_with_tools():

    state = {
        "messages": [
            request_tools(
                "query_battery_status"
            )
        ]
    }

    assert should_continue(state) == "tools"


def test_route_invalid_message():

    state = {
        "messages": [
            HumanMessage(content="Test")
        ]
    }

    with pytest.raises(ValueError):

        should_continue(state)


# =====================================
# 4. Agent execution tests
# =====================================

def test_no_tool_workflow():

    model = FakeModel([
        AIMessage(content="SOH means State of Health")
    ])

    graph = build_agent(model=model)

    result = graph.invoke({
        "messages": [
            HumanMessage(content="What is SOH?")
        ]
    })

    assert len(result["messages"]) == 2

    assert len(model.inputs) == 1

    assert len(extract_tool_messages(result)) == 0

    assert len(model.bound_tools) == 13


def test_single_tool_public_interface(
    monkeypatch
):

    model = FakeModel([
        request_tools(
            "query_battery_status"
        ),
        AIMessage(
            content="B0018 SOH is 72.29%"
        )
    ])

    monkeypatch.setattr(
        langgraph_agent,
        "create_chat_model",
        lambda: model
    )

    result = run_graph_agent(
        "Query B0018 SOH"
    )

    assert result["llm_calls"] == 2

    assert result["tool_call_count"] == 1

    assert result["answer"] == (
        "B0018 SOH is 72.29%"
    )

    tool_result = json.loads(
        result["tool_results"][0]["content"]
    )

    assert tool_result["battery_id"] == "B0018"

    assert tool_result["soh"] == pytest.approx(
        72.2937,
        abs=0.0001
    )


def test_sequential_tools():

    model = FakeModel([
        request_tools(
            "query_battery_status"
        ),
        request_tools(
            "estimate_battery_soh"
        ),
        AIMessage(
            content="Sequential diagnosis complete"
        )
    ])

    graph = build_agent(model=model)

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Analyze B0018"
            )
        ]
    })

    tool_messages = extract_tool_messages(
        result
    )

    assert len(model.inputs) == 3

    assert len(tool_messages) == 2

    assert [
        message.name
        for message in tool_messages
    ] == [
        "query_battery_status",
        "estimate_battery_soh"
    ]

    assert len(result["messages"]) == 6


def test_multiple_tools():

    model = FakeModel([
        request_tools(
            "estimate_battery_soh",
            "detect_battery_ml_anomalies"
        ),
        AIMessage(
            content="Combined diagnosis complete"
        )
    ])

    graph = build_agent(model=model)

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Run combined diagnosis"
            )
        ]
    })

    tool_messages = extract_tool_messages(
        result
    )

    assert len(model.inputs) == 2

    assert len(tool_messages) == 2

    results = {
        message.name: json.loads(message.content)
        for message in tool_messages
    }

    assert results[
        "estimate_battery_soh"
    ]["predicted_soh"] == pytest.approx(
        74.7442,
        abs=0.0001
    )

    assert results[
        "detect_battery_ml_anomalies"
    ]["total_anomaly_candidates"] == 7

    assert {
        message.tool_call_id
        for message in tool_messages
    } == {
        "call_estimate_battery_soh_",
        "call_detect_battery_ml_anomalies_"
    }


def test_unknown_battery():

    model = FakeModel([
        request_tools(
            "query_battery_status",
            battery_id="B9999"
        ),
        AIMessage(
            content="Battery not found"
        )
    ])

    graph = build_agent(model=model)

    result = graph.invoke({
        "messages": [
            HumanMessage(
                content="Query B9999"
            )
        ]
    })

    tool_messages = extract_tool_messages(
        result
    )

    payload = json.loads(
        tool_messages[0].content
    )

    assert payload["error"] == (
        "Battery not found"
    )

    assert payload["battery_id"] == "B9999"


# =====================================
# 5. Memory tests
# =====================================

def test_memory_context():

    model = FakeModel([
        request_tools(
            "query_battery_status"
        ),
        AIMessage(
            content="B0018 SOH is 72.29%"
        ),
        request_tools(
            "estimate_battery_soh"
        ),
        AIMessage(
            content="Estimated SOH is 74.74%"
        )
    ])

    graph = build_memory_agent(
        model=model
    )

    first = run_conversation(
        graph,
        "Query B0018 SOH",
        "thread-a"
    )

    second = run_conversation(
        graph,
        "What is its estimated SOH?",
        "thread-a"
    )

    assert first["previous_message_count"] == 0

    assert first["total_message_count"] == 4

    assert second["previous_message_count"] == 4

    assert second["new_message_count"] == 4

    assert second["total_message_count"] == 8

    assert second["llm_calls"] == 2

    assert second["tool_calls"] == 1

    assert any(
        isinstance(message, HumanMessage)
        and message.content == "Query B0018 SOH"
        for message in model.inputs[2]
    )


def test_thread_isolation():

    model = FakeModel([
        AIMessage(content="Thread A answer"),
        AIMessage(content="Thread B answer")
    ])

    graph = build_memory_agent(
        model=model
    )

    first = run_conversation(
        graph,
        "Remember B0018",
        "thread-a"
    )

    second = run_conversation(
        graph,
        "Which battery?",
        "thread-b"
    )

    assert first["total_message_count"] == 2

    assert second["previous_message_count"] == 0

    assert second["total_message_count"] == 2

    assert not any(
        isinstance(message, HumanMessage)
        and message.content == "Remember B0018"
        for message in model.inputs[1]
    )


# =====================================
# 6. Validation and execution limits
# =====================================

@pytest.mark.parametrize(
    "question",
    ["", "   ", None, 123]
)
def test_invalid_question(question):

    with pytest.raises(ValueError):

        run_graph_agent(question)


def test_recursion_limit():

    model = FakeModel([
        request_tools(
            "query_battery_status",
            suffix=str(i)
        )
        for i in range(10)
    ])

    graph = build_agent(model=model)

    with pytest.raises(GraphRecursionError):

        graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content="Keep calling tools"
                    )
                ]
            },
            config={
                "recursion_limit": 4
            }
        )


# =====================================
# 7. Streaming and visualization
# =====================================

def test_debug_stream(
    monkeypatch,
    tmp_path
):

    model = FakeModel([
        request_tools(
            "query_battery_status"
        ),
        AIMessage(
            content="Debug test complete"
        )
    ])

    graph = build_agent(model=model)

    monkeypatch.setattr(
        graph_debug,
        "build_agent",
        lambda: graph
    )

    monkeypatch.setattr(
        graph_debug,
        "PROJECT_ROOT",
        tmp_path
    )

    result = graph_debug.debug_agent(
        "Query B0018"
    )

    assert result["node_trace"] == [
        "agent",
        "tools",
        "agent"
    ]

    assert result["llm_calls"] == 2

    assert result["tool_calls"] == 1

    assert result["elapsed_seconds"] >= 0

    assert result["answer"] == (
        "Debug test complete"
    )

    path = (
        tmp_path
        / "docs"
        / "agent_workflow.md"
    )

    assert path.is_file()

    content = path.read_text(
        encoding="utf-8"
    )

    assert "```mermaid" in content

    assert "agent" in content

    assert "tools" in content
