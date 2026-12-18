
import argparse
import json

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    ToolMessage
)

from agent.langgraph_agent import build_agent

from evaluation.dataset_loader import (
    EvaluationCase,
    load_dataset,
    validate_project_references
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = (
    PROJECT_ROOT / "evaluation" / "reports"
)


# ========================================
# Decode tool output
# ========================================

def decode_content(content):

    if isinstance(content, str):

        try:
            return json.loads(content)

        except json.JSONDecodeError:
            return content

    return content


# ========================================
# Extract tool execution records
# ========================================

def extract_tool_calls(messages):

    tool_results = {
        message.tool_call_id: message
        for message in messages
        if isinstance(message, ToolMessage)
    }

    records = []

    for message in messages:

        if not isinstance(message, AIMessage):
            continue

        for call in message.tool_calls:

            result = tool_results.get(call["id"])

            records.append({
                "tool_name": call["name"],
                "tool_call_id": call["id"],
                "arguments": call["args"],
                "status": (
                    result.status
                    if result is not None
                    else "missing_result"
                ),
                "result": (
                    decode_content(result.content)
                    if result is not None
                    else None
                )
            })

    return records


# ========================================
# Execute a single evaluation case
# ========================================

def evaluate_case(
    graph,
    case: EvaluationCase
) -> dict:

    record = {
        "case_id": case.case_id,
        "category": case.category,
        "difficulty": case.difficulty,
        "question": case.question,
        "status": "failed",
        "answer": None,
        "llm_calls": None,
        "tool_call_count": None,
        "tool_calls": [],
        "elapsed_seconds": None,
        "error": None
    }

    started = perf_counter()

    try:

        result = graph.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=case.question
                    )
                ]
            },
            config={
                "recursion_limit": 20,
                "max_concurrency": 1
            }
        )

        messages = result["messages"]

        record["tool_calls"] = (
            extract_tool_calls(messages)
        )

        record["tool_call_count"] = len(
            record["tool_calls"]
        )

        record["llm_calls"] = sum(
            isinstance(message, AIMessage)
            for message in messages
        )

        final_message = messages[-1]

        if not isinstance(final_message, AIMessage):

            raise RuntimeError(
                "No final AI response"
            )

        if final_message.tool_calls:

            raise RuntimeError(
                "Unfinished tool calls"
            )

        record["answer"] = final_message.content

        record["status"] = "completed"

    except Exception as exc:

        record["error"] = {
            "type": type(exc).__name__,
            "message": str(exc)
        }

    finally:

        record["elapsed_seconds"] = round(
            perf_counter() - started,
            4
        )

    return record


# ========================================
# Execute evaluation dataset
# ========================================

def run_evaluation(
    case_id: str | None = None,
    dataset_path: Path | None = None
) -> Path:

    dataset = (
        load_dataset()
        if dataset_path is None
        else load_dataset(dataset_path)
    )

    validate_project_references(dataset)

    cases = [
        case
        for case in dataset.cases
        if case_id is None
        or case.case_id == case_id
    ]

    if not cases:

        raise ValueError(
            f"Unknown case ID: {case_id}"
        )

    print("\n===== AGENT EVALUATION =====")

    print("Dataset:", dataset.dataset_name)

    print("Selected cases:", len(cases))

    graph = build_agent()

    records = []

    for position, case in enumerate(
        cases,
        start=1
    ):

        print("\n" + "=" * 50)

        print(
            f"[{position}/{len(cases)}] "
            f"{case.case_id}"
        )

        print("Question:", case.question)

        record = evaluate_case(graph, case)

        records.append(record)

        print("\nStatus:", record["status"])

        print("LLM calls:", record["llm_calls"])

        print(
            "Tool calls:",
            record["tool_call_count"]
        )

        print(
            "Elapsed:",
            record["elapsed_seconds"],
            "seconds"
        )

        for call in record["tool_calls"]:

            print(
                "Tool:",
                call["tool_name"],
                "| Arguments:",
                call["arguments"],
                "| Status:",
                call["status"]
            )

        if record["error"]:

            print("Error:", record["error"])

        print("\nAnswer:", record["answer"])

    completed = sum(
        record["status"] == "completed"
        for record in records
    )

    report = {
        "dataset_name": dataset.dataset_name,
        "dataset_version": dataset.version,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "total_cases": len(records),
        "completed_cases": completed,
        "failed_cases": len(records) - completed,
        "records": records
    }

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%dT%H%M%S_%fZ")

    report_path = (
        REPORT_DIR / f"raw_run_{timestamp}.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n===== EVALUATION SUMMARY =====")

    print("Total cases:", len(records))

    print("Completed:", completed)

    print("Failed:", len(records) - completed)

    print("Report:", report_path)

    return report_path


# ========================================
# Command-line interface
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run Agent evaluation"
    )

    parser.add_argument(
        "--case",
        type=str,
        default=None,
        help="Run a single evaluation case"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Path to an evaluation dataset"
    )

    args = parser.parse_args()

    run_evaluation(
        case_id=args.case,
        dataset_path=args.dataset
    )

