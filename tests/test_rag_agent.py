
import json
import re

import faiss
import numpy as np
import pytest

from langchain_core.documents import Document

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from agent.langgraph_agent import build_agent

import tools.knowledge as knowledge_module
import rag.faiss_retriever as retriever_module


# ========================================
# Fake LLM
# ========================================

class FakeModel:

    def __init__(self, responses):

        self.responses = iter(responses)

        self.inputs = []

        self.bound_tools = []

    def bind_tools(self, tools, **kwargs):

        self.bound_tools = tools

        return self

    def invoke(self, messages, **kwargs):

        self.inputs.append(list(messages))

        return next(self.responses)


def make_tool_call(name, args, call_id):

    return {
        "name": name,
        "args": args,
        "id": call_id,
        "type": "tool_call"
    }


def run_agent(model, question):

    graph = build_agent(model=model)

    return graph.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config={
            "recursion_limit": 20,
            "max_concurrency": 1
        }
    )


def get_tool_messages(result):

    return [
        message
        for message in result["messages"]
        if isinstance(message, ToolMessage)
    ]


# ========================================
# Deterministic RAG fixture
# ========================================

@pytest.fixture
def mock_knowledge_store(monkeypatch):

    chunks = [
        Document(
            page_content="SOH 表示电池健康状态。",
            metadata={
                "source": "test.md",
                "title": "电池知识",
                "section": "SOH 定义",
                "chunk_id": "test.md:1",
                "source_references": "Test reference"
            }
        ),
        Document(
            page_content="异常评分不是故障概率。",
            metadata={
                "source": "test.md",
                "title": "电池知识",
                "section": "诊断局限",
                "chunk_id": "test.md:2",
                "source_references": "Test reference"
            }
        )
    ]

    vectors = np.zeros(
        (2, 384),
        dtype=np.float32
    )

    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0

    index = faiss.IndexFlatIP(384)

    index.add(vectors)

    monkeypatch.setattr(
        knowledge_module,
        "get_knowledge_store",
        lambda: (index, chunks)
    )

    def fake_embed_query(query):

        if "SOH" in query:

            return vectors[0].copy()

        return vectors[1].copy()

    monkeypatch.setattr(
        retriever_module,
        "embed_query",
        fake_embed_query
    )

    return index, chunks


# ========================================
# Test 1: RAG tool execution
# ========================================

def test_rag_agent_workflow(
    mock_knowledge_store
):

    model = FakeModel([
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "search_battery_knowledge",
                    {
                        "query": "异常评分的含义",
                        "top_k": 1
                    },
                    "rag-1"
                )
            ]
        ),
        AIMessage(
            content=(
                "异常评分不是故障概率。"
                "[知识来源: test.md:2]"
            )
        )
    ])

    result = run_agent(
        model,
        "异常评分是故障概率吗？"
    )

    messages = get_tool_messages(result)

    assert len(messages) == 1

    assert messages[0].name == (
        "search_battery_knowledge"
    )

    assert messages[0].tool_call_id == "rag-1"

    assert messages[0].status == "success"

    payload = json.loads(messages[0].content)

    assert payload["returned_results"] == 1

    assert payload["results"][0]["chunk_id"] == (
        "test.md:2"
    )

    assert len(model.inputs) == 2

    # Verify LLM receives the retrieved knowledge

    assert any(
        isinstance(message, ToolMessage)
        and message.tool_call_id == "rag-1"
        for message in model.inputs[1]
    )

    assert isinstance(
        result["messages"][-1],
        AIMessage
    )


# ========================================
# Test 2: Citation traceability
# ========================================

def test_rag_citation_traceability(
    mock_knowledge_store
):

    model = FakeModel([
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "search_battery_knowledge",
                    {
                        "query": "SOH 定义",
                        "top_k": 1
                    },
                    "rag-2"
                )
            ]
        ),
        AIMessage(
            content=(
                "SOH 表示电池健康状态。"
                "[知识来源: test.md:1]"
            )
        )
    ])

    result = run_agent(
        model,
        "SOH 是什么？"
    )

    payload = json.loads(
        get_tool_messages(result)[0].content
    )

    retrieved_ids = {
        item["chunk_id"]
        for item in payload["results"]
    }

    answer = result["messages"][-1].content

    cited_ids = set(
        re.findall(
            r"\[知识来源:\s*([^\]]+)\]",
            answer
        )
    )

    assert cited_ids

    assert cited_ids <= retrieved_ids

    assert cited_ids == {"test.md:1"}


# ========================================
# Test 3: SQL + ML + RAG integration
# ========================================

def test_combined_diagnostic_workflow(
    mock_knowledge_store
):

    model = FakeModel([
        AIMessage(
            content="",
            tool_calls=[
                make_tool_call(
                    "query_battery_status",
                    {"battery_id": "B0018"},
                    "sql-1"
                ),
                make_tool_call(
                    "estimate_battery_soh",
                    {"battery_id": "B0018"},
                    "ml-1"
                ),
                make_tool_call(
                    "detect_battery_ml_anomalies",
                    {
                        "battery_id": "B0018",
                        "limit": 3
                    },
                    "ml-2"
                ),
                make_tool_call(
                    "search_battery_knowledge",
                    {
                        "query": "异常评分",
                        "top_k": 1
                    },
                    "rag-3"
                )
            ]
        ),
        AIMessage(
            content=(
                "综合诊断完成。"
                "异常评分不是故障概率。"
                "[知识来源: test.md:2]"
            )
        )
    ])

    result = run_agent(
        model,
        "综合诊断 B0018"
    )

    messages = get_tool_messages(result)

    assert len(messages) == 4

    assert all(
        message.status == "success"
        for message in messages
    )

    outputs = {
        message.name: json.loads(message.content)
        for message in messages
    }

    assert set(outputs) == {
        "query_battery_status",
        "estimate_battery_soh",
        "detect_battery_ml_anomalies",
        "search_battery_knowledge"
    }

    assert all(
        "error" not in output
        for output in outputs.values()
    )

    estimate = outputs["estimate_battery_soh"]

    assert estimate["battery_id"] == "B0018"

    assert estimate["actual_soh"] == pytest.approx(
        72.2937
    )

    assert estimate["predicted_soh"] == pytest.approx(
        74.7442,
        abs=0.001
    )

    knowledge = outputs["search_battery_knowledge"]

    assert knowledge["returned_results"] == 1

    assert knowledge["results"][0]["chunk_id"] == (
        "test.md:2"
    )

    assert len(model.inputs) == 2

    assert len(model.bound_tools) == 13

    assert not result["messages"][-1].tool_calls

