
import argparse
import json

from pathlib import Path
from statistics import mean

from evaluation.dataset_loader import load_dataset_for_report
from evaluation.metrics import is_successful_call


# ========================================
# Retrieval metrics
# ========================================

def calculate_retrieval_metrics(
    retrieved_ids: list[str],
    relevant_ids: list[str],
    k: int = 3
) -> dict:

    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

    relevant = set(relevant_ids)

    if not relevant:
        raise ValueError("Relevant chunk IDs cannot be empty")

    top_k = retrieved_ids[:k]

    matched = set(top_k) & relevant

    first_relevant_rank = next(
        (
            rank
            for rank, chunk_id in enumerate(
                top_k, start=1
            )
            if chunk_id in relevant
        ),
        None
    )

    return {
        "k": k,
        "retrieved_ids": top_k,
        "relevant_ids": sorted(relevant),
        "matched_ids": sorted(matched),
        "missing_ids": sorted(relevant - matched),
        "hit_rate": float(bool(matched)),
        "recall": len(matched) / len(relevant),
        "first_relevant_rank": first_relevant_rank,
        "reciprocal_rank": (
            1 / first_relevant_rank
            if first_relevant_rank is not None
            else 0.0
        )
    }


# ========================================
# Single-case retrieval evaluation
# ========================================

def evaluate_retrieval(case, record, k=3):

    if not case.relevant_chunk_ids:
        return None

    calls = [
        call
        for call in record["tool_calls"]
        if call["tool_name"] == (
            "search_battery_knowledge"
        )
    ]

    call_metrics = []

    for call in calls:

        retrieved_ids = []

        if is_successful_call(call):

            payload = call["result"]

            retrieved_ids = [
                item["chunk_id"]
                for item in payload["results"]
            ]

        metrics = calculate_retrieval_metrics(
            retrieved_ids,
            case.relevant_chunk_ids,
            k
        )

        metrics["query"] = call["arguments"].get(
            "query"
        )

        metrics["tool_call_id"] = call["tool_call_id"]

        metrics["status"] = call["status"]

        call_metrics.append(metrics)

    # Missing retrieval calls count as zero.

    if not call_metrics:

        metrics = calculate_retrieval_metrics(
            [],
            case.relevant_chunk_ids,
            k
        )

        metrics["query"] = None
        metrics["tool_call_id"] = None
        metrics["status"] = "missing_call"

        call_metrics.append(metrics)

    return {
        "case_id": case.case_id,
        "retrieval_call_count": len(calls),
        "hit_rate": mean(
            item["hit_rate"]
            for item in call_metrics
        ),
        "recall": mean(
            item["recall"]
            for item in call_metrics
        ),
        "mrr": mean(
            item["reciprocal_rank"]
            for item in call_metrics
        ),
        "calls": call_metrics
    }


# ========================================
# Evaluate saved report
# ========================================

def evaluate_retrieval_report(
    report_path: Path,
    k: int = 3,
    dataset_path: Path | None = None
) -> dict:

    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")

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

    results = []
    skipped_cases = []
    seen_ids = set()

    for record in report["records"]:

        case = case_map[record["case_id"]]

        if case.case_id in seen_ids:
            raise ValueError(
                f"Duplicate case: {case.case_id}"
            )

        seen_ids.add(case.case_id)

        if record["question"] != case.question:
            raise ValueError(
                f"Question mismatch: {case.case_id}"
            )

        result = evaluate_retrieval(
            case,
            record,
            k
        )

        if result is None:

            skipped_cases.append(case.case_id)

        else:

            results.append(result)

    if not results:
        raise ValueError(
            "No cases with relevance annotations"
        )

    return {
        "summary": {
            "k": k,
            "evaluated_cases": len(results),
            "skipped_cases": len(skipped_cases),
            "hit_rate": mean(
                item["hit_rate"]
                for item in results
            ),
            "recall": mean(
                item["recall"]
                for item in results
            ),
            "mrr": mean(
                item["mrr"]
                for item in results
            )
        },
        "skipped_case_ids": skipped_cases,
        "results": results
    }


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate RAG retrieval quality"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    evaluation = evaluate_retrieval_report(
        args.report,
        args.k
    )

    print("===== RAG RETRIEVAL EVALUATION =====")

    for result in evaluation["results"]:

        print("\nCase:", result["case_id"])

        print(
            "Retrieval calls:",
            result["retrieval_call_count"]
        )

        for call in result["calls"]:

            print("\nQuery:", call["query"])
            print("Status:", call["status"])
            print("Relevant:", call["relevant_ids"])
            print("Retrieved:", call["retrieved_ids"])
            print("Matched:", call["matched_ids"])
            print("Missing:", call["missing_ids"])

            print(
                "First relevant rank:",
                call["first_relevant_rank"]
            )

            print(
                f"Hit@{args.k}:",
                f'{call["hit_rate"]:.2%}'
            )

            print(
                f"Recall@{args.k}:",
                f'{call["recall"]:.2%}'
            )

            print(
                f"RR@{args.k}:",
                f'{call["reciprocal_rank"]:.4f}'
            )

    summary = evaluation["summary"]

    print("\n===== RETRIEVAL METRICS SUMMARY =====")

    print(
        "Evaluated cases:",
        summary["evaluated_cases"]
    )

    print(
        "Skipped cases:",
        summary["skipped_cases"]
    )

    print(
        "Skipped IDs:",
        evaluation["skipped_case_ids"]
    )

    print(
        f"Hit Rate@{args.k}:",
        f'{summary["hit_rate"]:.2%}'
    )

    print(
        f"Recall@{args.k}:",
        f'{summary["recall"]:.2%}'
    )

    print(
        f"MRR@{args.k}:",
        f'{summary["mrr"]:.4f}'
    )

    print("\n===== RETRIEVAL EVALUATION FINISHED =====")
