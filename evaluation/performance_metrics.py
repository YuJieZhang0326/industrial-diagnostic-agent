
import argparse
import json
import math

from pathlib import Path
from statistics import mean, median

from evaluation.metrics import is_successful_call


# ========================================
# Percentile calculation
# ========================================

def percentile(values, p):

    if not 0 < p <= 100:
        raise ValueError("Invalid percentile")

    if not values:
        return None

    ordered = sorted(values)

    rank = math.ceil(
        p / 100 * len(ordered)
    )

    return ordered[rank - 1]


# ========================================
# Performance evaluation
# ========================================

def evaluate_performance_report(
    report_path: Path
) -> dict:

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    records = report["records"]

    if not records:
        raise ValueError("Empty evaluation report")

    ids = [
        record["case_id"]
        for record in records
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate case IDs")

    results = []

    completed_records = []

    total_tool_calls = 0
    successful_tool_calls = 0

    for record in records:

        elapsed = record["elapsed_seconds"]

        if (
            type(elapsed) not in (float, int)
            or not math.isfinite(elapsed)
            or elapsed < 0
        ):
            raise ValueError(
                "Invalid elapsed time"
            )

        completed = (
            record["status"] == "completed"
        )

        calls = record["tool_calls"]

        successful = sum(
            is_successful_call(call)
            for call in calls
        )

        total_tool_calls += len(calls)

        successful_tool_calls += successful

        if completed:

            completed_records.append(record)

        results.append({
            "case_id": record["case_id"],
            "category": record["category"],
            "status": record["status"],
            "elapsed_seconds": elapsed,
            "llm_calls": record["llm_calls"],
            "tool_calls": len(calls),
            "successful_tool_calls": successful,
            "failed_tool_calls": (
                len(calls) - successful
            )
        })

    total_cases = len(records)

    completed_cases = len(completed_records)

    latencies = [
        record["elapsed_seconds"]
        for record in completed_records
    ]

    slowest = (
        max(
            completed_records,
            key=lambda r: r["elapsed_seconds"]
        )
        if completed_records
        else None
    )

    summary = {
        "total_cases": total_cases,
        "completed_cases": completed_cases,
        "failed_cases": (
            total_cases - completed_cases
        ),
        "completion_rate": (
            completed_cases / total_cases
        ),
        "mean_latency_seconds": (
            mean(latencies)
            if latencies else None
        ),
        "p50_latency_seconds": (
            median(latencies)
            if latencies else None
        ),
        "p95_latency_seconds": percentile(
            latencies, 95
        ),
        "min_latency_seconds": (
            min(latencies)
            if latencies else None
        ),
        "max_latency_seconds": (
            max(latencies)
            if latencies else None
        ),
        "total_elapsed_seconds": sum(
            record["elapsed_seconds"]
            for record in records
        ),
        "slowest_case": (
            slowest["case_id"]
            if slowest else None
        ),
        "total_llm_calls": sum(
            record["llm_calls"] or 0
            for record in records
        ),
        "total_tool_calls": total_tool_calls,
        "successful_tool_calls": (
            successful_tool_calls
        ),
        "failed_tool_calls": (
            total_tool_calls
            - successful_tool_calls
        ),
        "tool_success_rate": (
            successful_tool_calls
            / total_tool_calls
            if total_tool_calls
            else None
        ),
        "average_llm_calls": (
            mean(
                record["llm_calls"]
                for record in completed_records
            )
            if completed_records else None
        ),
        "average_tool_calls": (
            mean(
                len(record["tool_calls"])
                for record in completed_records
            )
            if completed_records else None
        )
    }

    return {
        "summary": summary,
        "results": results
    }


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate Agent performance"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    evaluation = evaluate_performance_report(
        args.report
    )

    print("===== PERFORMANCE EVALUATION =====")

    for result in evaluation["results"]:

        print(
            f'{result["case_id"]} | '
            f'{result["category"]} | '
            f'{result["elapsed_seconds"]:.4f}s | '
            f'LLM: {result["llm_calls"]} | '
            f'Tools: {result["tool_calls"]} | '
            f'{result["status"]}'
        )

    print("\n===== PERFORMANCE SUMMARY =====")

    for key, value in (
        evaluation["summary"].items()
    ):

        if value is None:

            formatted = "N/A"

        elif key.endswith("_rate"):

            formatted = f"{value:.2%}"

        elif isinstance(value, float):

            formatted = f"{value:.4f}"

        else:

            formatted = str(value)

        print(f"{key}: {formatted}")

    print(
        "\n===== PERFORMANCE EVALUATION FINISHED ====="
    )

