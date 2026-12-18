
import argparse
import json
import re

from pathlib import Path

from evaluation.dataset_loader import load_dataset_for_report
from evaluation.metrics import is_successful_call


# ========================================
# Extract citations
# ========================================

CITATION_PATTERN = re.compile(
    r"\[知识来源\s*[:：]\s*([^\]\n]*)\]"
)


def extract_citations(answer: str) -> list:

    if not isinstance(answer, str):
        return []

    answer = (
        answer.replace("【", "[")
        .replace("】", "]")
        .replace("**", "")
        .replace("`", "")
    )

    citations = []

    for match in CITATION_PATTERN.finditer(answer):

        content = match.group(1).strip()

        ids = re.split(
            r"[,，、;；\s]+",
            content
        )

        citations.extend(
            chunk_id
            for chunk_id in ids
            if chunk_id
        )

    return list(dict.fromkeys(citations))


# ========================================
# Extract retrieved knowledge
# ========================================

def extract_retrieved_chunks(record: dict) -> dict:

    chunks = {}

    for call in record["tool_calls"]:

        if call["tool_name"] != "search_battery_knowledge":
            continue

        if not is_successful_call(call):
            continue

        payload = call["result"]

        for item in payload["results"]:

            chunk_id = item["chunk_id"]

            chunks[chunk_id] = {
                "content": item["content"],
                "source": item["source"],
                "section": item["section"],
                "score": item["score"]
            }

    return chunks


# ========================================
# Evaluate citation quality
# ========================================

def evaluate_citations(case, record):

    answer = record.get("answer")

    citations = extract_citations(answer)

    if not case.citation_required and not citations:
        return None

    retrieved = extract_retrieved_chunks(record)

    cited_ids = set(citations)

    retrieved_ids = set(retrieved)

    valid = cited_ids & retrieved_ids

    unsupported = cited_ids - retrieved_ids

    precision = (
        len(valid) / len(cited_ids)
        if cited_ids
        else None
    )

    has_citations = bool(cited_ids)

    task_pass = (
        record["status"] == "completed"
        and not unsupported
        and (
            has_citations
            or not case.citation_required
        )
    )

    return {
        "case_id": case.case_id,
        "citation_required": case.citation_required,
        "has_citations": has_citations,
        "cited_ids": sorted(cited_ids),
        "retrieved_ids": sorted(retrieved_ids),
        "valid_citations": sorted(valid),
        "unsupported_citations": sorted(unsupported),
        "citation_count": len(cited_ids),
        "valid_count": len(valid),
        "citation_precision": precision,
        "task_pass": task_pass,
        "faithfulness_status": "REVIEW",
        "answer": answer,
        "evidence": retrieved
    }


# ========================================
# Aggregate citation metrics
# ========================================

def summarize_citations(results: list) -> dict:

    total = len(results)

    required = [
        result
        for result in results
        if result["citation_required"]
    ]

    covered = sum(
        result["has_citations"]
        for result in required
    )

    citation_count = sum(
        result["citation_count"]
        for result in results
    )

    valid_count = sum(
        result["valid_count"]
        for result in results
    )

    passed = sum(
        result["task_pass"]
        for result in results
    )

    return {
        "evaluated_cases": total,
        "required_cases": len(required),
        "covered_cases": covered,
        "total_citations": citation_count,
        "valid_citations": valid_count,
        "unsupported_citations": (
            citation_count - valid_count
        ),
        "citation_precision": (
            valid_count / citation_count
            if citation_count
            else None
        ),
        "citation_coverage": (
            covered / len(required)
            if required
            else None
        ),
        "citation_task_pass_rate": (
            passed / total
            if total
            else None
        ),
        "faithfulness_review_cases": total
    }


# ========================================
# Evaluate saved report
# ========================================

def evaluate_citation_report(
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

    results = []
    skipped = []
    seen_ids = set()

    for record in report["records"]:

        case_id = record["case_id"]

        if case_id in seen_ids:
            raise ValueError(
                f"Duplicate case: {case_id}"
            )

        seen_ids.add(case_id)

        case = case_map[case_id]

        if record["question"] != case.question:
            raise ValueError(
                f"Question mismatch: {case_id}"
            )

        result = evaluate_citations(case, record)

        if result is None:
            skipped.append(case_id)
        else:
            results.append(result)

    return {
        "summary": summarize_citations(results),
        "skipped_case_ids": skipped,
        "results": results
    }


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate knowledge citations"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True
    )

    parser.add_argument(
        "--show-evidence",
        action="store_true"
    )

    args = parser.parse_args()

    evaluation = evaluate_citation_report(
        args.report
    )

    print("===== CITATION EVALUATION =====")

    for result in evaluation["results"]:

        print("\nCase:", result["case_id"])

        print("Cited:", result["cited_ids"])

        print("Retrieved:", result["retrieved_ids"])

        print("Valid:", result["valid_citations"])

        print(
            "Unsupported:",
            result["unsupported_citations"]
        )

        print(
            "Task:",
            "PASS" if result["task_pass"]
            else "FAIL"
        )

        print(
            "Faithfulness:",
            result["faithfulness_status"]
        )

        if args.show_evidence:

            print("\n--- Original Answer ---")
            print(result["answer"])

            print("\n--- Retrieved Evidence ---")

            for chunk_id, evidence in (
                result["evidence"].items()
            ):

                print("\nChunk:", chunk_id)
                print("Section:", evidence["section"])
                print(evidence["content"])

    print("\n===== CITATION METRICS SUMMARY =====")

    for key, value in evaluation["summary"].items():

        if key in {
            "citation_precision",
            "citation_coverage",
            "citation_task_pass_rate"
        }:

            print(
                key + ":",
                f"{value:.2%}"
                if value is not None
                else "N/A"
            )

        else:

            print(key + ":", value)

    print(
        "Skipped cases:",
        evaluation["skipped_case_ids"]
    )

    print("\n===== CITATION EVALUATION FINISHED =====")

