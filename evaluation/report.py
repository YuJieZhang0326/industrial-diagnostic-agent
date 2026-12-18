
import argparse
import hashlib
import json

from pathlib import Path
from datetime import datetime, timezone

from evaluation.dataset_loader import load_dataset_for_report

from evaluation.metrics import evaluate_report

from evaluation.retrieval_metrics import (
    evaluate_retrieval_report
)

from evaluation.numerical_metrics import (
    evaluate_numerical_report
)

from evaluation.citation_metrics import (
    evaluate_citation_report
)

from evaluation.performance_metrics import (
    evaluate_performance_report
)


# ========================================
# Generate comprehensive evaluation
# ========================================

def generate_evaluation(
    report_path: Path,
    k: int = 3,
    include_review: bool = False,
    dataset_path: Path | None = None
) -> dict:

    raw_bytes = report_path.read_bytes()

    raw = json.loads(raw_bytes)

    dataset = load_dataset_for_report(
        raw,
        dataset_path
    )

    expected_ids = {
        case.case_id
        for case in dataset.cases
    }

    actual_ids = {
        record["case_id"]
        for record in raw["records"]
    }

    if expected_ids != actual_ids:
        raise ValueError(
            "Comprehensive report requires all dataset cases"
        )

    evaluation = {
        "dataset_name": raw["dataset_name"],
        "dataset_version": raw["dataset_version"],
        "source_report": report_path.name,
        "source_sha256": hashlib.sha256(
            raw_bytes
        ).hexdigest(),
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "tool_metrics": evaluate_report(
            report_path,
            dataset_path=dataset_path
        ),
        "retrieval_metrics": evaluate_retrieval_report(
            report_path,
            k,
            dataset_path=dataset_path
        ),
        "numerical_metrics": evaluate_numerical_report(
            report_path,
            dataset_path=dataset_path
        ),
        "citation_metrics": evaluate_citation_report(
            report_path,
            dataset_path=dataset_path
        ),
        "performance_metrics": evaluate_performance_report(
            report_path
        ),
        "manual_review": []
    }

    # Manual findings apply only to the reviewed run.

    if include_review:

        if report_path.name != (
            "raw_run_20261214T113218_161404Z.json"
        ):
            raise ValueError(
                "Manual findings belong to a specific run"
            )

        evaluation["manual_review"] = [
            {
                "case_id": "EVAL_004",
                "status": "PASS",
                "method": "Assisted manual evidence review",
                "finding": (
                    "Core technical conclusions agree "
                    "with retrieved evidence. "
                    "Some unnecessary verbosity."
                )
            },
            {
                "case_id": "EVAL_005",
                "status": "PASS_WITH_CAVEATS",
                "method": "Assisted manual evidence review",
                "finding": (
                    "Core numerical conclusions and "
                    "diagnostic limitations are correct. "
                    "SOH rule should use absolute delta: "
                    "|delta SOH| >= 3.0 percentage points. "
                    "Not all individual tool-output claims "
                    "were independently checked."
                )
            }
        ]

    return evaluation


# ========================================
# Formatting helpers
# ========================================

def percentage(value):

    return (
        f"{value:.2%}"
        if value is not None
        else "N/A"
    )


def decimal(value):

    return (
        f"{value:.4f}"
        if value is not None
        else "N/A"
    )


# ========================================
# Build Markdown report
# ========================================

def build_markdown(evaluation: dict) -> str:

    tool = evaluation["tool_metrics"]["summary"]

    rag = evaluation["retrieval_metrics"]["summary"]

    numerical = evaluation["numerical_metrics"]["summary"]

    citation = evaluation["citation_metrics"]["summary"]

    perf = evaluation["performance_metrics"]["summary"]

    k = rag["k"]

    lines = [
        "# Industrial Diagnostic Agent Evaluation",
        "",
        "## 1. Evaluation Metadata",
        "",
        f'- Dataset: {evaluation["dataset_name"]}',
        f'- Version: {evaluation["dataset_version"]}',
        f'- Source: {evaluation["source_report"]}',
        f'- SHA-256: `{evaluation["source_sha256"]}`',
        f'- Generated: {evaluation["generated_at"]}',
        "",
        "## 2. Quality Metrics",
        "",
        "| Metric | Result |",
        "|---|---|",
    ]

    quality_metrics = [
        (
            "Completion rate",
            percentage(perf["completion_rate"])
        ),
        (
            "Tool task pass rate",
            percentage(tool["tool_task_pass_rate"])
        ),
        (
            "Macro tool recall",
            percentage(tool["macro_tool_recall"])
        ),
        (
            "Macro tool precision",
            percentage(tool["macro_tool_precision"])
        ),
        (
            "Argument accuracy",
            percentage(tool["argument_accuracy"])
        ),
        (
            f"Hit Rate@{k}",
            percentage(rag["hit_rate"])
        ),
        (
            f"Recall@{k}",
            percentage(rag["recall"])
        ),
        (
            f"MRR@{k}",
            decimal(rag["mrr"])
        ),
        (
            "Numerical accuracy",
            percentage(numerical["numerical_accuracy"])
        ),
        (
            "Citation precision",
            percentage(citation["citation_precision"])
        ),
        (
            "Citation coverage",
            percentage(citation["citation_coverage"])
        ),
        (
            "Citation task pass rate",
            percentage(citation["citation_task_pass_rate"])
        ),
        (
            "Tool execution success rate",
            percentage(perf["tool_success_rate"])
        )
    ]

    for name, value in quality_metrics:

        lines.append(f"| {name} | {value} |")

    lines.extend([
        "",
        "## 3. Evaluation Coverage",
        "",
        f'- Total cases: {perf["total_cases"]}',
        f'- Completed cases: {perf["completed_cases"]}',
        f'- Argument checks: {tool["argument_correct"]}'
        f'/{tool["argument_total"]}',
        f'- Annotated retrieval cases: {rag["evaluated_cases"]}',
        f'- Numerical checks: {numerical["passed_checks"]}'
        f'/{numerical["total_checks"]}',
        f'- Valid citations: {citation["valid_citations"]}'
        f'/{citation["total_citations"]}',
        "",
        "## 4. Performance Metrics",
        "",
        "| Metric | Result |",
        "|---|---|",
    ])

    performance_metrics = [
        (
            "Mean latency (s)",
            perf["mean_latency_seconds"]
        ),
        (
            "P50 latency (s)",
            perf["p50_latency_seconds"]
        ),
        (
            "P95 latency (s)",
            perf["p95_latency_seconds"]
        ),
        (
            "Min latency (s)",
            perf["min_latency_seconds"]
        ),
        (
            "Max latency (s)",
            perf["max_latency_seconds"]
        ),
        (
            "Total elapsed (s)",
            perf["total_elapsed_seconds"]
        ),
        (
            "Total LLM calls",
            perf["total_llm_calls"]
        ),
        (
            "Total tool calls",
            perf["total_tool_calls"]
        ),
        (
            "Average LLM calls",
            perf["average_llm_calls"]
        ),
        (
            "Average tool calls",
            perf["average_tool_calls"]
        )
    ]

    for name, value in performance_metrics:

        formatted = (
            decimal(value)
            if isinstance(value, float)
            else str(value)
        )

        lines.append(
            f"| {name} | {formatted} |"
        )

    lines.extend([
        "",
        "## 5. Per-case Performance",
        "",
        "| Case | Category | Latency (s) | LLM | Tools | Status |",
        "|---|---|---:|---:|---:|---|",
    ])

    for result in evaluation["performance_metrics"]["results"]:

        lines.append(
            f'| {result["case_id"]} '
            f'| {result["category"]} '
            f'| {result["elapsed_seconds"]:.4f} '
            f'| {result["llm_calls"]} '
            f'| {result["tool_calls"]} '
            f'| {result["status"]} |'
        )

    lines.extend([
        "",
        "## 6. Manual Faithfulness Review",
        "",
    ])

    for review in evaluation["manual_review"]:

        lines.extend([
            f'### {review["case_id"]}',
            "",
            f'- Status: {review["status"]}',
            f'- Method: {review["method"]}',
            f'- Finding: {review["finding"]}',
            ""
        ])

    if not evaluation["manual_review"]:

        lines.append(
            "Manual review has not been recorded."
        )

    lines.extend([
        "",
        "## 7. Limitations",
        "",
        "- The evaluation datasets remain small and are not independent final test sets.",
        "- Retrieval metrics apply only to cases with relevance annotations.",
        "- Citation traceability does not prove semantic faithfulness.",
        "- Numerical scoring uses rule-based extraction.",
        "- Single-run results do not prove long-term stability.",
        "- P95 uses the nearest-rank method.",
        "- Latency excludes initial Agent construction.",
        "- Call counts do not measure actual token consumption.",
        "- Manual findings are not automated faithfulness scores.",
        "- Results are not industrial safety certification.",
        ""
    ])

    return "\n".join(lines)


# ========================================
# Save reports
# ========================================

def save_reports(
    evaluation: dict,
    report_path: Path
):

    output_dir = report_path.parent

    suffix = report_path.stem.removeprefix(
        "raw_run_"
    )

    json_path = (
        output_dir / f"summary_{suffix}.json"
    )

    markdown_path = (
        output_dir / f"summary_{suffix}.md"
    )

    json_path.write_text(
        json.dumps(
            evaluation,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ) + "\n",
        encoding="utf-8"
    )

    markdown_path.write_text(
        build_markdown(evaluation),
        encoding="utf-8"
    )

    return json_path, markdown_path


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Generate comprehensive Agent evaluation report"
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

    parser.add_argument(
        "--include-reviewed-notes",
        action="store_true"
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="Optional dataset path; auto-select by version"
    )

    args = parser.parse_args()

    evaluation = generate_evaluation(
        args.report,
        args.k,
        args.include_reviewed_notes,
        dataset_path=args.dataset
    )

    json_path, markdown_path = save_reports(
        evaluation,
        args.report
    )

    print("===== COMPREHENSIVE EVALUATION =====")

    print(build_markdown(evaluation))

    print("\n===== GENERATED REPORTS =====")

    print("JSON:", json_path)

    print("Markdown:", markdown_path)

    print("\n===== REPORT GENERATION SUCCESS =====")

