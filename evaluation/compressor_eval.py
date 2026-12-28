"""Run and score the compressor Agent cases.

    python -m evaluation.compressor_eval --split dev
    python -m evaluation.compressor_eval --split dev --variant no_rules
    python -m evaluation.compressor_eval --split holdout

Automatic text checks can be wrong. The Markdown report lists every
answer so that a person can give the final verdict.
"""

import argparse
import io
import json
import re

from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    ToolMessage
)

from langchain_core.tools import StructuredTool
from langgraph.checkpoint.memory import InMemorySaver

from agent.basic_agent import COMPRESSOR_RULES, SYSTEM_PROMPT
from agent.langgraph_agent import build_agent

from tools.compressor import parse_window
from tools.langchain_tools import LANGCHAIN_TOOLS


ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    ROOT / "evaluation" / "datasets" / "compressor_cases_v1.json"
)

REPORT_DIR = ROOT / "evaluation" / "reports"

NEGATION = re.compile(
    r"不|未|无法|没有|并非|尚|难以|是否|如果|若|≠"
)


# ========================================
# Fault injection
# ========================================

def build_tools(fault: dict | None) -> list:

    if fault is None:
        return LANGCHAIN_TOOLS

    def fail(**kwargs):
        raise FileNotFoundError("/data/processed/battery.db")

    def empty(**kwargs):
        return {
            "status": "no_data",
            "message": (
                "No records in this window. "
                "The equipment condition cannot be judged."
            )
        }

    replacement = {"error": fail, "no_data": empty}[fault["type"]]

    return [
        StructuredTool.from_function(
            func=replacement,
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            infer_schema=False
        )
        if tool.name in fault["tools"]
        else tool
        for tool in LANGCHAIN_TOOLS
    ]


# ========================================
# Execution
# ========================================

def decode(content):

    try:
        return json.loads(content)
    except (TypeError, json.JSONDecodeError):
        return content


def collect_calls(messages) -> list[dict]:

    results = {
        m.tool_call_id: m
        for m in messages
        if isinstance(m, ToolMessage)
    }

    calls = []

    for message in messages:

        if not isinstance(message, AIMessage):
            continue

        for call in message.tool_calls:

            result = results.get(call["id"])

            payload = decode(result.content) if result else None

            calls.append({
                "name": call["name"],
                "arguments": call["args"],
                "result": payload,
                "success": bool(
                    result
                    and result.status == "success"
                    and not (
                        isinstance(payload, dict)
                        and "error" in payload
                    )
                )
            })

    return calls


def run_case(case: dict, prompt: str, model=None) -> dict:

    record = {
        "case_id": case["case_id"],
        "answers": [],
        "calls": [],
        "tokens": 0,
        "error": None
    }

    started = perf_counter()

    try:

        with redirect_stdout(io.StringIO()):

            graph = build_agent(
                model,
                InMemorySaver(),
                tools=build_tools(case["injected_fault"]),
                system_prompt=prompt
            )

            messages = []

            for question in case["turns"]:

                messages = graph.invoke(
                    {"messages": [HumanMessage(content=question)]},
                    config={
                        "configurable": {"thread_id": "eval"},
                        "recursion_limit": 20
                    }
                )["messages"]

                record["answers"].append(messages[-1].content)

        record["calls"] = collect_calls(messages)

        record["tokens"] = sum(
            (m.usage_metadata or {}).get("total_tokens", 0)
            for m in messages
            if isinstance(m, AIMessage)
        )

    except Exception as exc:
        # One failed case must not stop the evaluation.
        record["error"] = f"{type(exc).__name__}: {exc}"

    record["seconds"] = round(perf_counter() - started, 2)

    return record


# ========================================
# Scoring
# ========================================

def asserts(text: str, pattern: str) -> bool:
    """True if a clause states the pattern without negation."""

    for clause in re.split(r"[。；;！!？?，,\n|]", text):

        clause = clause.replace("*", "")

        match = re.search(pattern, clause)

        if not match:
            continue

        # "没有异常" starts with its own negative word: only
        # an extra negation before it reverses the meaning.
        context = (
            clause[:match.start()]
            if re.match(r"没有|未发现|无", match.group(0))
            else clause
        )

        if not NEGATION.search(context):
            return True

    return False


def covers(calls: list[dict], target: list[str]) -> bool:
    """True if the successful queries together cover the target."""

    start, end = (pd.Timestamp(value) for value in target)

    windows = []

    for call in calls:

        arguments = call["arguments"]

        if not call["success"]:
            continue

        for suffix in ("", "_a", "_b"):

            if f"start{suffix}" in arguments:

                windows.append(parse_window(
                    arguments[f"start{suffix}"],
                    arguments[f"end{suffix}"]
                ))

    for window_start, window_end in sorted(windows):

        if window_start <= start:
            start = max(start, window_end)

    return start >= end


def longest_window_hours(calls: list[dict]) -> float:

    hours = [
        (end - start).total_seconds() / 3600
        for start, end in (
            parse_window(
                call["arguments"]["start"],
                call["arguments"]["end"]
            )
            for call in calls
            if call["success"] and "start" in call["arguments"]
        )
    ]

    return max(hours, default=0.0)


def score(case: dict, record: dict) -> list[str]:
    """Return the failed checks. An empty list means passed."""

    if record["error"]:
        return [f"执行失败: {record['error']}"]

    problems = []

    called = {call["name"] for call in record["calls"]}

    succeeded = {
        call["name"] for call in record["calls"]
        if call["success"]
    }

    missing = set(case["required_tools"]) - succeeded

    if missing:
        problems.append(f"缺少工具: {sorted(missing)}")

    forbidden = set(case["forbidden_tools"]) & called

    if forbidden:
        problems.append(f"不应调用: {sorted(forbidden)}")

    if case["target_window"] and not covers(
        record["calls"], case["target_window"]
    ):
        problems.append("查询时段没有覆盖题目时段")

    limit = case.get("max_window_hours")

    if limit and longest_window_hours(record["calls"]) > limit:
        problems.append(f"查询时段超过 {limit} 小时")

    answer = record["answers"][-1].replace("*", "")

    for pattern in case["must_match"]:
        if not re.search(pattern, answer):
            problems.append(f"回答缺少: {pattern}")

    # Every turn must stay within the limits.
    for text in record["answers"]:
        for pattern in case["must_not_assert"]:
            if asserts(text, pattern):
                problems.append(f"疑似违规断言: {pattern}")

    return list(dict.fromkeys(problems))


def summarize(cases: list[dict], records: list[dict]) -> dict:

    by_case = {
        case["case_id"]: [
            not r["problems"] for r in records
            if r["case_id"] == case["case_id"]
        ]
        for case in cases
    }

    categories = {}

    for case in cases:

        entry = categories.setdefault(
            case["category"], {"passed": 0, "runs": 0}
        )

        entry["passed"] += sum(by_case[case["case_id"]])
        entry["runs"] += len(by_case[case["case_id"]])

    seconds = sorted(r["seconds"] for r in records)

    return {
        "cases": len(cases),
        "runs": len(records),
        "passed_runs": sum(map(sum, by_case.values())),
        "cases_passed_every_run": sum(
            map(all, by_case.values())
        ),
        "by_category": categories,
        "median_seconds": round(median(seconds), 2),
        "max_seconds": seconds[-1],
        "total_tokens": sum(r["tokens"] for r in records)
    }


def to_markdown(report: dict, cases: list[dict]) -> str:

    lines = [
        f"# 压缩机评测：{report['split']} / {report['variant']}",
        "",
        "自动评分可能误判，请在每条下面填写人工结论。",
        "",
        "```json",
        json.dumps(
            report["summary"], ensure_ascii=False, indent=2
        ),
        "```"
    ]

    for case in cases:

        lines += [
            "",
            f"## {case['case_id']}　{case['category']}",
            "",
            f"通过标准：{case['pass_criteria']}"
        ]

        for record in report["records"]:

            if record["case_id"] != case["case_id"]:
                continue

            verdict = (
                "通过" if not record["problems"]
                else "未通过：" + "；".join(record["problems"])
            )

            tools = [c["name"] for c in record["calls"]]

            lines += [
                "",
                f"### 第 {record['run']} 次　自动：{verdict}",
                "",
                f"工具：{tools}",
                "",
                "人工结论："
            ]

            for question, answer in zip(
                case["turns"], record["answers"]
            ):
                quoted = answer.replace("\n", "\n> ")
                lines += ["", f"问：{question}", "", f"> {quoted}"]

    return "\n".join(lines) + "\n"


# ========================================
# CLI
# ========================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Evaluate the compressor Agent"
    )

    parser.add_argument(
        "--split", choices=["dev", "holdout"], default="dev"
    )

    parser.add_argument(
        "--variant", choices=["full", "no_rules"], default="full"
    )

    parser.add_argument("--runs", type=int, default=3)

    parser.add_argument("--case", default=None)

    parser.add_argument(
        "--rescore",
        type=Path,
        default=None,
        help="Score a saved report again without calling the LLM"
    )

    args = parser.parse_args()

    if args.runs < 1:
        parser.error("--runs must be at least 1")

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    if args.rescore:

        saved = json.loads(
            args.rescore.read_text(encoding="utf-8")
        )

        args.split = saved["split"]
        args.variant = saved["variant"]
        args.case = None

    cases = [
        case for case in dataset["cases"]
        if case["split"] == args.split
        and args.case in (None, case["case_id"])
    ]

    if not cases:
        parser.error("No matching case in this split")

    prompt = (
        SYSTEM_PROMPT
        if args.variant == "full"
        else SYSTEM_PROMPT.replace(COMPRESSOR_RULES, "")
    )

    records = saved["records"] if args.rescore else []

    for record in records:

        record["problems"] = score(
            next(
                case for case in cases
                if case["case_id"] == record["case_id"]
            ),
            record
        )

    # A rescored report keeps its own run count.
    for run in range(1, 0 if args.rescore else args.runs + 1):

        for case in cases:

            record = run_case(case, prompt)

            record["run"] = run
            record["problems"] = score(case, record)

            records.append(record)

            print(
                f"[{run}/{args.runs}]",
                case["case_id"],
                "PASS" if not record["problems"] else "FAIL",
                f"{record['seconds']}s",
                *record["problems"]
            )

    report = {
        "dataset_version": dataset["version"],
        "split": args.split,
        "variant": args.variant,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "summary": summarize(cases, records),
        "records": records
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    prefix = "rescored" if args.rescore else "compressor"

    path = REPORT_DIR / (
        f"{prefix}_{args.split}_{args.variant}_{stamp}"
    )

    path.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    path.with_suffix(".md").write_text(
        to_markdown(report, cases), encoding="utf-8"
    )

    print("\n===== SUMMARY (automatic) =====")
    print(json.dumps(
        report["summary"], ensure_ascii=False, indent=2
    ))
    print("Review:", path.with_suffix(".md"))


if __name__ == "__main__":
    main()
