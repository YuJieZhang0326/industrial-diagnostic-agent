
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage
)

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from llm.langchain_client import create_chat_model


SYSTEM_PROMPT = """
你是一名工业设备健康诊断助手。
擅长解释电池健康状态、机器学习和异常检测。
请使用中文回答。
当前尚未接入数据库工具，不得编造具体设备数据。
"""


def build_graph():

    model = create_chat_model()

    def call_model(state: MessagesState) -> dict:

        print("[Node] call_model")

        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            *state["messages"]
        ]

        response = model.invoke(messages)

        print(
            "[Response Type]",
            type(response).__name__
        )

        return {
            "messages": [response]
        }

    builder = StateGraph(MessagesState)

    builder.add_node(
        "call_model",
        call_model
    )

    builder.add_edge(
        START,
        "call_model"
    )

    builder.add_edge(
        "call_model",
        END
    )

    return builder.compile()


if __name__ == "__main__":

    graph = build_graph()

    print("===== GRAPH STRUCTURE =====")

    print(graph.get_graph().draw_mermaid())

    question = input("请输入你的问题：")

    if not question.strip():
        raise ValueError("Question cannot be empty")

    result = graph.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    print("\n===== FINAL MESSAGE STATE =====")

    for message in result["messages"]:

        print(
            "[Message Type]",
            type(message).__name__
        )

        print(message.content)

    print("\n===== AGENT ANSWER =====")

    last_message = result["messages"][-1]

    assert isinstance(last_message, AIMessage)

    print(last_message.content)

    print("\n===== LANGGRAPH LLM SUCCESS =====")

