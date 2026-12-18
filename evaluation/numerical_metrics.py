
import argparse
import json
import re

from pathlib import Path
from decimal import Decimal

from evaluation.dataset_loader import load_dataset_for_report


# ========================================
# Numerical extraction rules
# ========================================

NUMBER = r"(?P<value>[+-]?\d+(?:\.\d+)?)"

UNSIGNED = r"(?P<value>\d+(?:\.\d+)?)"

SIGNED = r"(?P<value>[+-]\d+(?:\.\d+)?)"

SEP = (
    r"\s*(?:[（(][^）)]{0,30}[）)])?"
    r"\s*[:：=|]?\s*"
    r"(?:约为|为|是|约|共)?\s*"
)

PP = r"\s*(?:个?\s*百分点|pp)"

PATTERNS = {

    "actual_soh": [
        (
            r"(?:实际\s*SOH(?:值)?|SOH\s*实际值)"
            + SEP + NUMBER + r"\s*%",
            1
        )
    ],

    "predicted_soh": [
        (
            r"(?:(?:估计|预测|模型估计)\s*SOH(?:值)?"
            r"|SOH\s*(?:估计|预测)值)"
            + SEP + NUMBER + r"\s*%",
            1
        )
    ],

    "cycle": [
        (
            r"(?:最新实验周期|最新循环序号|"
            r"最新循环|循环序号|实验周期|Cycle)"
            + SEP + r"(?:第\s*)?" + NUMBER,
            1
        ),
        (
            r"第\s*" + NUMBER
            + r"\s*次(?:实验)?循环",
            1
        )
    ],

    "anomaly_candidates": [
        (
            r"异常候选(?:点|记录)?(?:数量|总数|数)?"
            + SEP + NUMBER,
            1
        ),
        (
            NUMBER + r"\s*(?:个|条|处)\s*异常候选",
            1
        )
    ],

    "signed_error": [
        (
            r"(?:有符号误差|signed error)"
            + SEP + NUMBER + PP,
            1
        ),
        (
            r"(?:估计误差|预测误差|SOH\s*误差|"
            r"(?<!绝对)误差)"
            + SEP + SIGNED + PP,
            1
        ),
        (
            r"(?:高估|偏高|高于实际值|"
            r"比实际(?:SOH|值)?高)"
            + r"\s*(?:了)?\s*" + SEP + UNSIGNED + PP,
            1
        ),
        (
            r"(?:低估|偏低|低于实际值|"
            r"比实际(?:SOH|值)?低)"
            + r"\s*(?:了)?\s*" + SEP + UNSIGNED + PP,
            -1
        )
    ]
}


# ========================================
# Extract numbers with evidence
# ========================================

def extract_numbers(answer: str, field: str) -> list:

    if field not in PATTERNS:
        raise ValueError(
            f"Unsupported numerical field: {field}"
        )

    if not isinstance(answer, str):
        return []

    answer = (
        answer.replace("**", "")
        .replace("`", "")
        .replace("−", "-")
        .replace("％", "%")
    )

    matches = []
    seen = set()

    for line in answer.splitlines():

        for pattern, multiplier in PATTERNS[field]:

            for match in re.finditer(
                pattern,
                line,
                flags=re.IGNORECASE
            ):

                value = (
                    float(match.group("value"))
                    * multiplier
                )

                key = (
                    value,
                    line.strip()
                )

                if key in seen:
                    continue

                seen.add(key)

                matches.append({
                    "value": value,
                    "evidence": line.strip()
                })

    return matches


# ========================================
# Evaluate one numerical field
# ========================================

def evaluate_number(expected, answer):

    matches = extract_numbers(
        answer,
        expected.name
    )

    checks = []

    for match in matches:

        error = abs(
            Decimal(str(match["value"]))
            - Decimal(str(expected.value))
        )

        within_tolerance = (
            error <= Decimal(str(expected.tolerance))
        )

        checks.append({
            **match,
            "absolute_error": float(error),
            "within_tolerance": within_tolerance
        })

    if not checks:

        status = "REVIEW"

    elif all(
        check["within_tolerance"]
        for check in checks
    ):

        status = "PASS"

    elif any(
        check["within_tolerance"]
        for check in checks
    ):

        status = "REVIEW"

    else:

        status = "FAIL"

    return {
        "field": expected.name,
        "expected_value": expected.value,
        "tolerance": expected.tolerance,
        "unit": expected.unit,
        "status": status,
        "matches": checks
    }


# ========================================
# Evaluate a single case
# ========================================

def evaluate_numerical_case(case, record):

    if not case.expected_numbers:
        return None

    checks = []

    for expected in case.expected_numbers:

        result = evaluate_number(
            expected,
            record.get("answer")
        )

        if record["status"] != "completed":
            result["status"] = "FAIL"

        checks.append(result)

    return {
        "case_id": case.case_id,
        "checks": checks,
        "case_pass": all(
            check["status"] == "PASS"
            for check in checks
        )
    }


# ========================================
# Evaluate saved report
# ========================================

def evaluate_numerical_report(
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

        result = evaluate_numerical_case(
            case,
            record
        )

        if result is None:
            skipped.append(case_id)
        else:
            results.append(result)

    checks = [
        check
        for result in results
        for check in result["checks"]
    ]

    total = len(checks)

    passed = sum(
        check["status"] == "PASS"
        for check in checks
    )

    failed = sum(
        check["status"] == "FAIL"
        for check in checks
    )

    review = sum(
        check["status"] == "REVIEW"
        for check in checks
    )

    return {
        "summary": {
            "evaluated_cases": len(results),
            "skipped_cases": len(skipped),
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": failed,
            "review_checks": review,
            "numerical_accuracy": (
                passed / total
                if total
                else None
            )
        },
        "skipped_case_ids": skipped,
        "results": results
    }


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate numerical answers"
    )

    parser.add_argument(
        "--report",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    evaluation = evaluate_numerical_report(
        args.report
    )

    print("===== NUMERICAL EVALUATION =====")

    for result in evaluation["results"]:

        print("\nCase:", result["case_id"])

        for check in result["checks"]:

            print("\nField:", check["field"])

            print(
                "Expected:",
                check["expected_value"],
                check["unit"]
            )

            print(
                "Tolerance:",
                check["tolerance"]
            )

            for match in check["matches"]:

                print("Actual:", match["value"])

                print(
                    "Absolute error:",
                    match["absolute_error"]
                )

                print(
                    "Evidence:",
                    match["evidence"]
                )

            if not check["matches"]:
                print("No matching evidence")

            print("Status:", check["status"])

        print(
            "\nCase:",
            "PASS" if result["case_pass"]
            else "NOT PASSED"
        )

    summary = evaluation["summary"]

    print("\n===== NUMERICAL METRICS SUMMARY =====")

    for key, value in summary.items():

        if key == "numerical_accuracy":

            print(
                key + ":",
                f"{value:.2%}"
                if value is not None
                else "N/A"
            )

        else:

            print(key + ":", value)

    print("\n===== NUMERICAL EVALUATION FINISHED =====")

