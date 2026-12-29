
from uuid import uuid4

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from langgraph.checkpoint.memory import (
    InMemorySaver
)

from langgraph.errors import GraphRecursionError

from agent.langgraph_agent import build_agent


# 1. Build agent with memory

def build_memory_agent(model=None):

    checkpointer = InMemorySaver()

    return build_agent(
        model=model,
        checkpointer=checkpointer
    )


# 2. Run one conversation turn

def run_conversation(
    graph,
    question: str,
    thread_id: str
) -> dict:

    if not isinstance(question, str) or not question.strip():

        raise ValueError(
            "Question cannot be empty"
        )

    if not isinstance(thread_id, str) or not thread_id.strip():

        raise ValueError(
            "Thread ID cannot be empty"
        )

    config = {
        "configurable": {
            "thread_id": thread_id
        },
        "recursion_limit": 20
    }

    # Read previous conversation state

    previous_state = graph.get_state(config)

    previous_messages = previous_state.values.get(
        "messages", []
    )

    previous_ids = {
        message.id
        for message in previous_messages
    }

    # Execute current conversation turn

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(
                    content=question,
                    id=str(uuid4())
                )
            ]
        },
        config=config
    )

    messages = result["messages"]

    last_message = messages[-1]

    if (
        not isinstance(last_message, AIMessage)
        or last_message.tool_calls
    ):

        raise RuntimeError(
            "Agent did not return a final answer"
        )

    # Count only newly generated messages

    new_messages = [
        message
        for message in messages
        if message.id not in previous_ids
    ]

    return {
        "thread_id": thread_id,
        "answer": last_message.content,

        "previous_message_count": len(
            previous_messages
        ),

        "new_message_count": len(
            new_messages
        ),

        "total_message_count": len(
            messages
        ),

        "llm_calls": sum(
            isinstance(message, AIMessage)
            for message in new_messages
        ),

        "tool_calls": sum(
            isinstance(message, ToolMessage)
            for message in new_messages
        )
    }


# 3. Interactive command line interface

if __name__ == "__main__":

    graph = build_memory_agent()

    thread_id = str(uuid4())

    print("===== MEMORY AGENT STARTED =====")

    print("Thread ID:", thread_id)

    print("Commands:")
    print("/new     Start a new conversation")
    print("/history Show conversation history")
    print("/exit    Exit the program")

    while True:

        question = input(
            "\n请输入你的问题："
        ).strip()

        if question == "/exit":

            print("Memory agent stopped.")

            break

        if question == "/new":

            thread_id = str(uuid4())

            print("\nNew conversation started.")

            print("Thread ID:", thread_id)

            continue

        if question == "/history":

            snapshot = graph.get_state({
                "configurable": {
                    "thread_id": thread_id
                }
            })

            messages = snapshot.values.get(
                "messages", []
            )

            print("\n===== CONVERSATION HISTORY =====")

            for i, message in enumerate(
                messages, start=1
            ):

                print(
                    i,
                    type(message).__name__,
                    str(message.content)[:150]
                )

            print(
                "Total messages:",
                len(messages)
            )

            continue

        if not question:

            print("Question cannot be empty.")

            continue

        try:

            result = run_conversation(
                graph,
                question,
                thread_id
            )

            print("\n===== AGENT ANSWER =====")

            print(result["answer"])

            print("\n===== MEMORY STATISTICS =====")

            print(
                "Thread ID:",
                result["thread_id"]
            )

            print(
                "Previous messages:",
                result["previous_message_count"]
            )

            print(
                "New messages:",
                result["new_message_count"]
            )

            print(
                "Total messages:",
                result["total_message_count"]
            )

            print(
                "LLM calls this turn:",
                result["llm_calls"]
            )

            print(
                "Tool calls this turn:",
                result["tool_calls"]
            )

        except GraphRecursionError:

            print(
                "Maximum graph steps exceeded."
            )

            print(
                "Use /new to start a fresh conversation."
            )

