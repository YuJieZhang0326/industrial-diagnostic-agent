
import argparse
import json

from pathlib import Path
from statistics import mean

from evaluation.dataset_loader import (
    EvaluationCase,
    load_dataset_for_report
)


# ========================================
# Tool execution validation
# ========================================

def is_successful_call(call: dict) -> bool:

    result = call.get("result")

    return (
        call.get("status") == "success"
        and result is not None
        and not (
            isinstance(result, dict)
            and "error" in result
        )
    )


# ========================================
# Tool selection and argument evaluation
# ========================================

def evaluate_tools(
    case: EvaluationCase,
    record: dict
) -> dict:

    calls = record["tool_calls"]

    expected = set(case.expected_tools)

    actual = {
        call["tool_name"]
        for call in calls
    }

    successful = {
        call["tool_name"]
        for call in calls
        if is_successful_call(call)
    }

    matched = expected & actual

    missing = expected - actual

    extra = actual - expected

    recall = (
        len(matched) / len(expected)
        if expected
        else None
    )

    precision = (
        len(matched) / len(actual)
        if actual
        else None
    )

    # Check expected tool arguments

    argument_checks = []

    for tool_name, expected_args in (
        case.expected_arguments.items()
    ):

        matching_calls = [
            call
            for call in calls
            if call["tool_name"] == tool_name
        ]

        correct = any(
            is_successful_call(call)
            and all(
                key in call["arguments"]
                and call["arguments"][key] == value
                for key, value in expected_args.items()
            )
            for call in matching_calls
        )

        argument_checks.append({
            "tool_name": tool_name,
            "expected_arguments": expected_args,
            "passed": correct
        })

    argument_total = len(argument_checks)

    argument_correct = sum(
        check["passed"]
        for check in argument_checks
    )

    argument_accuracy = (
        argument_correct / argument_total
        if argument_total
        else None
    )

    # Required tools must execute successfully

    required_tools_pass = (
        expected.issubset(successful)
        if expected
        else not actual
    )

    task_pass = (
        record["status"] == "completed"
        and required_tools_pass
        and all(
            check["passed"]
            for check in argument_checks
        )
    )

    return {
        "case_id": case.case_id,
        "expected_tools": sorted(expected),
        "actual_tools": sorted(actual),
        "matched_tools": sorted(matched),
        "missing_tools": sorted(missing),
        "extra_tools": sorted(extra),
        "successful_tools": sorted(successful),
        "tool_recall": recall,
        "tool_precision": precision,
        "argument_checks": argument_checks,
        "argument_correct": argument_correct,
        "argument_total": argument_total,
        "argument_accuracy": argument_accuracy,
        "task_pass": task_pass
    }


# ========================================
# Aggregate metrics
# ========================================

def optional_mean(values):

    valid = [
        value
        for value in values
        if value is not None
    ]

    return mean(valid) if valid else None


def summarize_tool_metrics(results: list) -> dict:

    if not results:
        raise ValueError("No evaluation results")

    total = len(results)

    passed = sum(
        result["task_pass"]
        for result in results
    )

    argument_correct = sum(
        result["argument_correct"]
        for result in results
    )

    argument_total = sum(
        result["argument_total"]
        for result in results
    )

    return {
        "total_cases": total,
        "passed_cases": passed,
        "failed_cases": total - passed,
        "tool_task_pass_rate": passed / total,
        "macro_tool_recall": optional_mean([
            result["tool_recall"]
            for result in results
        ]),
        "macro_tool_precision": optional_mean([
            result["tool_precision"]
            for result in results
        ]),
        "argument_correct": argument_correct,
        "argument_total": argument_total,
        "argument_accuracy": (
            argument_correct / argument_total
            if argument_total
            else None
        )
    }


# ========================================
# Evaluate an existing raw report
# ========================================

def evaluate_report(
    report_path: Path,
    dataset_path: Path | None = None
) -> dict:

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    dataset = load_dataset_for_report(
        report,
        dataset_path
    )

    if (
        report["dataset_name"] != dataset.dataset_name
        or report["dataset_version"] != dataset.version
    ):
        raise ValueError("Dataset version mismatch")

    case_map = {
        case.case_id: case
        for case in dataset.cases
    }

    records = report["records"]

    ids = [
        record["case_id"]
        for record in records
    ]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate report case IDs")

    results = []

    for record in records:

        case = case_map[record["case_id"]]

        if record["question"] != case.question:
            raise ValueError(
                f"Question mismatch: {case.case_id}"
            )

        results.append(
            evaluate_tools(case, record)
        )

    return {
        "summary": summarize_tool_metrics(results),
        "results": results
    }


# ========================================
# CLI
# ========================================

def format_percentage(value):

    if value is None:
        return "N/A"

    return f"{value:.2%}"


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate Agent tool metrics"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    evaluation = evaluate_report(args.report)

    print("===== TOOL EVALUATION =====")

    for result in evaluation["results"]:

        print("\nCase:", result["case_id"])

        print("Expected:", result["expected_tools"])

        print("Actual:", result["actual_tools"])

        print("Missing:", result["missing_tools"])

        print("Extra:", result["extra_tools"])

        print(
            "Recall:",
            format_percentage(result["tool_recall"])
        )

        print(
            "Precision:",
            format_percentage(result["tool_precision"])
        )

        print(
            "Argument accuracy:",
            format_percentage(result["argument_accuracy"])
        )

        print(
            "Task:",
            "PASS" if result["task_pass"] else "FAIL"
        )

    summary = evaluation["summary"]

    print("\n===== TOOL METRICS SUMMARY =====")

    print("Total cases:", summary["total_cases"])

    print("Passed:", summary["passed_cases"])

    print("Failed:", summary["failed_cases"])

    for key in [
        "tool_task_pass_rate",
        "macro_tool_recall",
        "macro_tool_precision",
        "argument_accuracy"
    ]:

        print(
            key + ":",
            format_percentage(summary[key])
        )

    print(
        "Argument checks:",
        f'{summary["argument_correct"]}/'
        f'{summary["argument_total"]}'
    )

    print("\n===== TOOL EVALUATION FINISHED =====")

