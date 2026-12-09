
import json
from pathlib import Path
from time import perf_counter

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from agent.langgraph_agent import build_agent


PROJECT_ROOT = Path(__file__).resolve().parent.parent


# 1. Export workflow structure

def export_graph(graph):

    output_dir = PROJECT_ROOT / "docs"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    mermaid = graph.get_graph().draw_mermaid()

    output_path = output_dir / "agent_workflow.md"

    output_path.write_text(
        "# Industrial Diagnostic Agent Workflow\n\n"
        "```mermaid\n"
        + mermaid
        + "\n```\n",
        encoding="utf-8"
    )

    return output_path


# 2. Stream and trace graph execution

def debug_agent(question: str):

    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question cannot be empty")

    graph = build_agent()

    path = export_graph(graph)

    print("===== WORKFLOW EXPORTED =====")
    print(path)

    node_trace = []
    llm_calls = 0
    tool_calls = 0
    final_answer = None

    start_time = perf_counter()

    for event in graph.stream(
        {
            "messages": [
                HumanMessage(content=question)
            ]
        },
        config={
            "recursion_limit": 20
        },
        stream_mode="updates",
        version="v2"
    ):

        if event["type"] != "updates":
            continue

        for node_name, update in event["data"].items():

            if not isinstance(update, dict):
                continue

            node_trace.append(node_name)

            elapsed = perf_counter() - start_time

            print("\n===== NODE UPDATE =====")
            print("Node:", node_name)
            print("Elapsed:", round(elapsed, 4), "s")

            messages = update.get(
                "messages", []
            )

            for message in messages:

                if isinstance(message, AIMessage):

                    llm_calls += 1

                    print("Message type: AIMessage")

                    if message.tool_calls:

                        for call in message.tool_calls:

                            print(
                                "Requested tool:",
                                call["name"]
                            )

                            print(
                                "Arguments:",
                                call["args"]
                            )

                    else:

                        final_answer = message.content

                        print("Final answer received")

                elif isinstance(message, ToolMessage):

                    tool_calls += 1

                    print("Message type: ToolMessage")

                    print("Tool:", message.name)

                    print(
                        "Call ID:",
                        message.tool_call_id
                    )

                    print(
                        "Status:",
                        message.status
                    )

                    print(
                        "Result preview:",
                        str(message.content)[:300]
                    )

    total_time = perf_counter() - start_time

    if final_answer is None:
        raise RuntimeError("No final answer received")

    return {
        "answer": final_answer,
        "node_trace": node_trace,
        "llm_calls": llm_calls,
        "tool_calls": tool_calls,
        "elapsed_seconds": round(total_time, 4)
    }


# 3. Command line interface

if __name__ == "__main__":

    question = input("请输入你的问题：")

    result = debug_agent(question)

    print("\n===== EXECUTION TRACE =====")

    print(
        "START -> "
        + " -> ".join(result["node_trace"])
        + " -> END"
    )

    print("\n===== PERFORMANCE SUMMARY =====")

    summary = {
        "llm_calls": result["llm_calls"],
        "tool_calls": result["tool_calls"],
        "elapsed_seconds": result["elapsed_seconds"]
    }

    print(json.dumps(
        summary,
        indent=4,
        ensure_ascii=False
    ))

    print("\n===== AGENT ANSWER =====")

    print(result["answer"])

    print("\n===== GRAPH DEBUG SUCCESS =====")

