
import json
import logging

from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.prebuilt import ToolNode
from langgraph.errors import GraphRecursionError

from llm.langchain_client import create_chat_model
from tools.langchain_tools import LANGCHAIN_TOOLS

from agent.basic_agent import SYSTEM_PROMPT


logger = logging.getLogger(__name__)


# =====================================
# 0. Tool failure handling
# =====================================

def handle_tool_error(exc: Exception) -> str:
    """Turn a tool exception into a tool message.

    An uncaught exception would leave a tool call without a
    result in the checkpoint and break later turns.
    """

    logger.warning(
        "Tool failed | type=%s",
        type(exc).__name__
    )

    if isinstance(exc, ValueError):
        # Argument problems: the model can correct these.
        detail = str(exc)

    else:
        # Do not expose paths or internals to the LLM.
        detail = "Tool temporarily unavailable"

    return json.dumps(
        {"error": detail},
        ensure_ascii=False
    )


# =====================================
# 1. Conditional routing
# =====================================

def should_continue(state: MessagesState):

    last_message = state["messages"][-1]

    if not isinstance(last_message, AIMessage):
        raise ValueError(
            "Expected an AIMessage"
        )

    if last_message.tool_calls:
        return "tools"

    return END


# =====================================
# 2. Build LangGraph agent
# =====================================

def build_agent(
    model=None,
    checkpointer=None,
    tools=None,
    system_prompt=SYSTEM_PROMPT
):
    """Tools and prompt can be replaced for evaluation."""

    if tools is None:
        tools = LANGCHAIN_TOOLS

    if model is None:
        model = create_chat_model()

    model_with_tools = model.bind_tools(
        tools
    )

    def call_model(state: MessagesState):

        print("\n[Node] call_model")

        messages = [
            SystemMessage(content=system_prompt),
            *state["messages"]
        ]

        response = model_with_tools.invoke(
            messages
        )

        if response.tool_calls:

            for call in response.tool_calls:

                print("[Tool Call]", call["name"])

                print("[Arguments]", call["args"])

        else:

            print("[Route] END")

        return {
            "messages": [response]
        }

    builder = StateGraph(MessagesState)

    builder.add_node(
        "agent",
        call_model
    )

    builder.add_node(
        "tools",
        ToolNode(
            tools,
            handle_tool_errors=handle_tool_error
        )
    )

    builder.add_edge(
        START,
        "agent"
    )

    builder.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            END: END
        }
    )

    builder.add_edge(
        "tools",
        "agent"
    )

    return builder.compile(
    checkpointer=checkpointer
)


# =====================================
# 3. Public execution interface
# =====================================

def run_graph_agent(question: str) -> dict:

    if (
        not isinstance(question, str)
        or not question.strip()
    ):

        raise ValueError(
            "Question cannot be empty"
        )

    graph = build_agent()

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config={
            "recursion_limit": 20
        }
    )

    messages = result["messages"]

    last_message = messages[-1]

    if not isinstance(last_message, AIMessage):

        raise RuntimeError(
            "Agent did not return a final answer"
        )

    if last_message.tool_calls:

        raise RuntimeError(
            "Agent returned unfinished tool calls"
        )

    tool_results = []

    for message in messages:

        if isinstance(message, ToolMessage):

            tool_results.append({
                "tool_name": message.name,
                "tool_call_id": message.tool_call_id,
                "content": message.content
            })

    llm_calls = sum(
        isinstance(message, AIMessage)
        for message in messages
    )

    return {
        "answer": last_message.content,
        "llm_calls": llm_calls,
        "tool_call_count": len(tool_results),
        "tool_results": tool_results
    }


# =====================================
# 4. Command line interface
# =====================================

if __name__ == "__main__":

    question = input("请输入你的问题：")

    try:

        result = run_graph_agent(question)

        print("\n===== TOOL EXECUTION SUMMARY =====")

        print(json.dumps(
            result["tool_results"],
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ))

        print("\n===== EXECUTION STATISTICS =====")

        print(
            "LLM calls:",
            result["llm_calls"]
        )

        print(
            "Tool calls:",
            result["tool_call_count"]
        )

        print("\n===== AGENT ANSWER =====")

        print(result["answer"])

        print("\n===== LANGGRAPH AGENT SUCCESS =====")

    except GraphRecursionError:

        print(
            "Agent stopped: maximum graph steps exceeded."
        )

