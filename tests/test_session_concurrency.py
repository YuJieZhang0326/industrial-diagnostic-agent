"""Concurrency and tool-failure tests. No database, model or LLM needed."""

import json

from threading import Barrier, Event, Lock, Thread

import pytest

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from langgraph.checkpoint.memory import InMemorySaver

import agent.langgraph_agent as agent_module

from api.session_manager import SessionManager


TIMEOUT = 5


class EmptyState:

    values = {}


class GraphStub:
    """Run a callback in place of the real Agent."""

    def __init__(self, callback):
        self.callback = callback

    def get_state(self, config):
        return EmptyState()

    def invoke(self, payload, config):

        self.callback()

        return {
            "messages": [
                *payload["messages"],
                AIMessage(content="ok")
            ]
        }


def run_threads(targets):

    errors = []

    def guarded(target):
        try:
            target()
        except Exception as exc:
            errors.append(exc)

    threads = [
        Thread(target=guarded, args=(target,), daemon=True)
        for target in targets
    ]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(TIMEOUT * 2)

    assert not any(t.is_alive() for t in threads)

    return errors


def test_different_sessions_run_in_parallel():

    # The barrier opens only if all four calls overlap.
    barrier = Barrier(4, timeout=TIMEOUT)

    manager = SessionManager()
    manager._graph = GraphStub(barrier.wait)

    ids = [manager.create_session() for _ in range(4)]

    errors = run_threads([
        lambda i=i: manager.chat(i, "你好")
        for i in ids
    ])

    assert errors == []


def test_same_session_stays_serial():

    guard = Lock()
    active = 0
    peak = 0
    pause = Event()

    def work():

        nonlocal active, peak

        with guard:
            active += 1
            peak = max(peak, active)

        pause.wait(0.05)

        with guard:
            active -= 1

    manager = SessionManager()
    manager._graph = GraphStub(work)

    session_id = manager.create_session()

    errors = run_threads([
        lambda: manager.chat(session_id, "你好")
        for _ in range(4)
    ])

    assert errors == []
    assert peak == 1


def test_create_session_not_blocked_by_chat():

    entered = Event()
    release = Event()
    created = Event()

    def work():
        entered.set()
        release.wait(TIMEOUT)

    manager = SessionManager()
    manager._graph = GraphStub(work)

    session_id = manager.create_session()

    chat = Thread(
        target=manager.chat,
        args=(session_id, "你好"),
        daemon=True
    )

    def create():
        manager.create_session()
        created.set()

    chat.start()
    assert entered.wait(TIMEOUT)

    Thread(target=create, daemon=True).start()

    try:
        assert created.wait(1)
    finally:
        release.set()
        chat.join(TIMEOUT)


def test_agent_is_built_once(monkeypatch):

    builds = []

    def fake_build(checkpointer=None):
        builds.append(1)
        Event().wait(0.05)
        return GraphStub(lambda: None)

    monkeypatch.setattr(
        "api.session_manager.build_agent",
        fake_build
    )

    manager = SessionManager()

    ids = [manager.create_session() for _ in range(4)]

    errors = run_threads([
        lambda i=i: manager.chat(i, "你好")
        for i in ids
    ])

    assert errors == []
    assert len(builds) == 1


class ToolCallingModel:
    """Request one tool, then answer."""

    def __init__(self, battery_id):
        self.battery_id = battery_id
        self.calls = 0
        self.received = None

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):

        self.received = messages
        self.calls += 1

        if self.calls == 1:

            return AIMessage(
                content="",
                tool_calls=[{
                    "name": "query_battery_status",
                    "args": {"battery_id": self.battery_id},
                    "id": "call_1",
                    "type": "tool_call"
                }]
            )

        return AIMessage(content="已说明错误")


def run_two_turns(model):

    graph = agent_module.build_agent(
        model,
        InMemorySaver()
    )

    config = {"configurable": {"thread_id": "t"}}

    graph.invoke(
        {"messages": [HumanMessage(content="查询")]},
        config=config
    )

    result = graph.invoke(
        {"messages": [HumanMessage(content="继续")]},
        config=config
    )

    return result["messages"]


def test_tool_error_keeps_session_usable():

    messages = run_two_turns(ToolCallingModel("  "))

    requested = {
        call["id"]
        for m in messages if isinstance(m, AIMessage)
        for call in m.tool_calls
    }

    answered = [
        m for m in messages if isinstance(m, ToolMessage)
    ]

    # Every tool call must have a result.
    assert requested == {m.tool_call_id for m in answered}
    assert answered[0].status == "error"
    assert "empty" in json.loads(answered[0].content)["error"]


@pytest.mark.parametrize("error", [
    FileNotFoundError("/secret/path/battery.db"),
    RuntimeError("internal detail /secret/path")
])
def test_internal_error_is_not_exposed(error):

    content = agent_module.handle_tool_error(error)

    assert "secret" not in content
    assert "unavailable" in json.loads(content)["error"]
