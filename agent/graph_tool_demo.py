
import json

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

from llm.langchain_client import create_chat_model

from tools.langchain_tools import LANGCHAIN_TOOLS


def build_tool_graph():

    builder = StateGraph(MessagesState)

    builder.add_node(
        "tools",
        ToolNode(LANGCHAIN_TOOLS)
    )

    builder.add_edge(START, "tools")

    builder.add_edge("tools", END)

    return builder.compile()


if __name__ == "__main__":

    model = create_chat_model()

    model_with_tools = model.bind_tools(
        LANGCHAIN_TOOLS
    )

    messages = [
        SystemMessage(
            content=(
                "你是工业电池健康诊断助手。"
                "查询具体电池数据时必须调用工具，"
                "不得编造数据。"
            )
        ),
        HumanMessage(
            content="请查询B0018电池最新的健康状态。"
        )
    ]

    print("===== LLM TOOL REQUEST =====")

    response = model_with_tools.invoke(
        messages
    )

    assert isinstance(response, AIMessage)

    print("Response type:", type(response).__name__)

    print("Tool calls:")

    print(json.dumps(
        response.tool_calls,
        indent=4,
        ensure_ascii=False
    ))

    if not response.tool_calls:

        raise RuntimeError(
            "The model did not request any tools"
        )

    print("\n===== TOOL NODE EXECUTION =====")

    graph = build_tool_graph()

    result = graph.invoke({
        "messages": [
            *messages,
            response
        ]
    })

    print("\n===== FINAL MESSAGE STATE =====")

    tool_results = []

    for message in result["messages"]:

        print(
            "[Message Type]",
            type(message).__name__
        )

        if isinstance(message, ToolMessage):

            tool_results.append(message)

            print("[Tool Name]", message.name)

            print(
                "[Tool Call ID]",
                message.tool_call_id
            )

            print(
                "[Tool Result]",
                message.content
            )

    assert len(tool_results) == len(
        response.tool_calls
    )

    assert {
        message.tool_call_id
        for message in tool_results
    } == {
        call["id"]
        for call in response.tool_calls
    }

    print("\n===== LANGGRAPH TOOL NODE SUCCESS =====")

