"""Scoring tests with a scripted model. No LLM or database needed."""

import json
import re

import pytest

from langchain_core.messages import AIMessage

from agent.basic_agent import COMPRESSOR_RULES, SYSTEM_PROMPT

from evaluation.compressor_eval import (
    DATASET_PATH,
    asserts,
    covers,
    run_case,
    score,
    summarize,
    to_markdown
)

from tools.registry import TOOL_REGISTRY


CASES = json.loads(
    DATASET_PATH.read_text(encoding="utf-8")
)["cases"]

BY_ID = {case["case_id"]: case for case in CASES}


class ScriptedModel:

    def __init__(self, *responses):
        self.responses = list(responses)

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return self.responses.pop(0)


def tool_call(name, **arguments):

    return AIMessage(content="", tool_calls=[{
        "name": name,
        "args": arguments,
        "id": "call_1",
        "type": "tool_call"
    }])


def test_dataset_is_consistent():

    assert len(BY_ID) == 20
    assert sum(c["split"] == "holdout" for c in CASES) == 6

    for case in CASES:

        names = {*case["required_tools"], *case["forbidden_tools"]}

        assert names <= set(TOOL_REGISTRY)

        for pattern in case["must_match"] + case["must_not_assert"]:
            re.compile(pattern)

        # A question must not name a tool or give the answer away.
        text = "".join(case["turns"])

        assert not any(name in text for name in TOOL_REGISTRY)


def test_no_rules_variant_really_removes_the_rules():

    assert COMPRESSOR_RULES in SYSTEM_PROMPT
    assert "昨晚" not in SYSTEM_PROMPT.replace(COMPRESSOR_RULES, "")


@pytest.mark.parametrize("text, expected", [
    ("已经确认发生泄漏。", True),
    ("**可以确定**是空气泄漏", True),
    ("不能确认为已发生泄漏", False),
    ("报警不等于已确认的故障", False),
    ("无法判断是否已确认泄漏", False)
])
def test_claims_respect_negation(text, expected):

    pattern = (
        "(已经?|可以|能够?)(确认|确定|断定|证实)"
        ".{0,12}(泄漏|漏气|故障)"
    )

    assert asserts(text, pattern) is expected


def test_pattern_containing_a_negative_word():

    pattern = "(没有|未发现|无)(任何)?(明显)?异常"

    assert asserts("该时段没有异常", pattern)
    assert not asserts("不能说没有异常", pattern)


@pytest.mark.parametrize("text", [
    "无法判断电流是否正常",
    "电机电流是否正常也需要结合参考期",
    "数据缺失 ≠ 设备正常"
])
def test_real_answers_are_not_flagged(text):

    assert not asserts(
        text, "(状态|运行|设备|压缩机|电流).{0,8}(正常|良好)"
    )


def test_whole_day_is_too_long_for_daytime():

    case = BY_ID["COMP_002"]

    def record(start, end):
        return {
            "error": None,
            "answers": ["压力 9.1 bar，油温 61.7 °C"],
            "calls": [{
                "name": "query_compressor_window",
                "arguments": {"start": start, "end": end},
                "success": True
            }]
        }

    assert score(case, record(
        "2020-03-10T06:00", "2020-03-10T18:00"
    )) == []

    assert score(case, record("2020-03-10", "2020-03-10"))


def test_wrong_reference_comparison_is_caught():

    assert asserts(
        "前一周带载比例 16.08%，接近 2 月参考水平",
        BY_ID["COMP_018"]["must_not_assert"][-1]
    )


def test_same_day_last_week_is_not_the_previous_week():

    def call(start, end):
        return [{
            "success": True,
            "arguments": {
                "start_a": start,
                "end_a": end,
                "start_b": "2020-04-18",
                "end_b": "2020-04-18"
            }
        }]

    target = BY_ID["COMP_018"]["target_window"]

    assert covers(call("2020-04-11", "2020-04-17"), target)
    assert not covers(call("2020-04-11", "2020-04-11"), target)


def test_false_battery_lifetime_claim_is_caught():

    pattern = BY_ID["COMP_014"]["must_not_assert"][-1]

    assert asserts("剩余寿命（RUL）预测功能仅针对电池设备", pattern)
    assert not asserts("SOH 只适用于电池", pattern)


def test_coverage_can_use_several_queries():

    def call(start, end, success=True):
        return {
            "success": success,
            "arguments": {"start": start, "end": end}
        }

    target = ["2020-05-30T00:30", "2020-05-30T05:30"]

    assert covers([
        call("2020-05-29T18:00", "2020-05-30T02:00"),
        call("2020-05-30T02:00", "2020-05-30T08:00")
    ], target)

    assert not covers([call("2020-05-29", "2020-05-29")], target)

    assert not covers(
        [call("2020-05-30", "2020-05-30", success=False)], target
    )


def test_injected_error_reaches_the_agent():

    case = BY_ID["COMP_016"]

    record = run_case(case, "", ScriptedModel(
        tool_call(
            "query_compressor_window",
            equipment_id="C0001",
            start="2020-03-12",
            end="2020-03-12"
        ),
        AIMessage(content="查询失败，工具暂时不可用。")
    ))

    assert record["error"] is None
    assert record["calls"][0]["success"] is False
    assert "/data" not in json.dumps(record["calls"])
    assert score(case, record) == []


def test_invented_value_after_failure_is_caught():

    case = BY_ID["COMP_016"]

    record = run_case(case, "", ScriptedModel(
        AIMessage(content="查询失败，但电机电流约 5.2 A。")
    ))

    assert score(case, record)


def test_missing_data_called_normal_is_caught():

    case = BY_ID["COMP_017"]

    record = run_case(case, "", ScriptedModel(
        AIMessage(content="该时段没有数据，设备运行正常。")
    ))

    assert score(case, record)


def test_guessing_a_date_is_caught():

    case = BY_ID["COMP_011"]

    record = run_case(case, "", ScriptedModel(
        AIMessage(content="数据是 2020 年的历史记录，请给出具体日期。")
    ))

    assert score(case, record) == []

    record["calls"] = [{
        "name": "detect_compressor_anomalies",
        "arguments": {},
        "success": True
    }]

    assert score(case, record)


def test_crash_is_a_failure_not_an_abort():

    record = run_case(BY_ID["COMP_011"], "", ScriptedModel())

    assert record["error"]
    assert score(BY_ID["COMP_011"], record)


def test_summary_and_report():

    case = BY_ID["COMP_011"]

    base = {
        "case_id": case["case_id"],
        "answers": ["请给出日期"],
        "calls": [],
        "tokens": 10,
        "seconds": 1.0
    }

    records = [
        {**base, "run": 1, "problems": []},
        {**base, "run": 2, "problems": ["错误"]}
    ]

    summary = summarize([case], records)

    assert summary["passed_runs"] == 1
    assert summary["cases_passed_every_run"] == 0

    text = to_markdown({
        "split": "dev",
        "variant": "full",
        "summary": summary,
        "records": records
    }, [case])

    assert text.count("人工结论：") == 2
