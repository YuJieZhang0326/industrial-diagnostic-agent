
import json

import pytest

from pydantic import ValidationError

from langchain_core.messages import (
    AIMessage,
    ToolMessage
)

from evaluation.dataset_loader import (
    ExpectedNumber,
    GoldenDataset,
    load_dataset,
    validate_project_references
)

from evaluation.runner import (
    evaluate_case,
    extract_tool_calls
)

from evaluation.metrics import (
    evaluate_tools,
    is_successful_call
)

from evaluation.retrieval_metrics import (
    calculate_retrieval_metrics,
    evaluate_retrieval
)

from evaluation.numerical_metrics import (
    evaluate_number
)

from evaluation.citation_metrics import (
    extract_citations,
    evaluate_citations
)

from evaluation.performance_metrics import (
    percentile,
    evaluate_performance_report
)

from evaluation.report import (
    generate_evaluation,
    build_markdown,
    save_reports
)


# ========================================
# Fixtures
# ========================================

@pytest.fixture
def case_map():

    dataset = load_dataset()

    return {
        case.case_id: case
        for case in dataset.cases
    }


def make_call(
    name,
    arguments=None,
    result=None,
    status="success"
):

    return {
        "tool_name": name,
        "tool_call_id": f"call_{name}",
        "arguments": arguments or {},
        "status": status,
        "result": (
            {"fixture": True}
            if result is None
            else result
        )
    }


def make_record(
    case,
    calls,
    answer=None,
    status="completed",
    elapsed=2.0
):

    return {
        "case_id": case.case_id,
        "category": case.category,
        "difficulty": case.difficulty,
        "question": case.question,
        "status": status,
        "answer": (
            case.reference_answer
            if answer is None
            else answer
        ),
        "llm_calls": 2 if calls else 1,
        "tool_call_count": len(calls),
        "tool_calls": calls,
        "elapsed_seconds": elapsed,
        "error": None
    }


def make_rag_call(ids):

    return make_call(
        "search_battery_knowledge",
        arguments={
            "query": "battery knowledge",
            "top_k": 3
        },
        result={
            "results": [
                {
                    "chunk_id": chunk_id,
                    "content": "Synthetic test evidence",
                    "source": chunk_id.split(":")[0],
                    "section": "Test section",
                    "score": 0.9
                }
                for chunk_id in ids
            ]
        }
    )


# ========================================
# Dataset validation
# ========================================

def test_load_golden_dataset():

    dataset = load_dataset()

    assert len(dataset.cases) == 6

    validate_project_references(dataset)


def test_missing_dataset(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_dataset(tmp_path / "missing.json")


def test_duplicate_case_ids():

    data = load_dataset().model_dump()

    data["cases"].append(data["cases"][0])

    with pytest.raises(ValidationError):

        GoldenDataset.model_validate(data)


def test_unknown_expected_tool():

    dataset = load_dataset()

    dataset.cases[0].expected_tools.append(
        "unknown_tool"
    )

    with pytest.raises(ValueError):

        validate_project_references(dataset)


def test_negative_tolerance():

    with pytest.raises(ValidationError):

        ExpectedNumber(
            name="actual_soh",
            value=72.2937,
            tolerance=-0.05,
            unit="%"
        )


# ========================================
# Runner
# ========================================

def test_extract_tool_calls():

    messages = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "query_battery_status",
                    "args": {"battery_id": "B0018"},
                    "id": "call_1",
                    "type": "tool_call"
                }
            ]
        ),
        ToolMessage(
            content='{"cycle": 132}',
            name="query_battery_status",
            tool_call_id="call_1",
            status="success"
        )
    ]

    records = extract_tool_calls(messages)

    assert len(records) == 1

    assert records[0]["arguments"] == {
        "battery_id": "B0018"
    }

    assert records[0]["result"] == {
        "cycle": 132
    }


def test_runner_success(case_map):

    class FakeGraph:

        def invoke(self, state, config):

            return {
                "messages": [
                    *state["messages"],
                    AIMessage(content="测试回答")
                ]
            }

    record = evaluate_case(
        FakeGraph(),
        case_map["EVAL_006"]
    )

    assert record["status"] == "completed"

    assert record["llm_calls"] == 1

    assert record["tool_call_count"] == 0

    assert record["elapsed_seconds"] >= 0


def test_runner_exception(case_map):

    class BrokenGraph:

        def invoke(self, state, config):

            raise RuntimeError("Mock failure")

    record = evaluate_case(
        BrokenGraph(),
        case_map["EVAL_001"]
    )

    assert record["status"] == "failed"

    assert record["error"]["type"] == "RuntimeError"

    assert record["elapsed_seconds"] >= 0


# ========================================
# Tool metrics
# ========================================

@pytest.mark.parametrize(
    "arguments,status,expected",
    [
        ({"battery_id": "B0018"}, "success", True),
        ({"battery_id": "B0005"}, "success", False),
        ({"battery_id": "B0018"}, "error", False)
    ]
)
def test_tool_arguments(
    case_map,
    arguments,
    status,
    expected
):

    case = case_map["EVAL_001"]

    call = make_call(
        "query_battery_status",
        arguments,
        status=status
    )

    result = evaluate_tools(
        case,
        make_record(case, [call])
    )

    assert result["task_pass"] == expected


def test_missing_required_tool(case_map):

    case = case_map["EVAL_001"]

    result = evaluate_tools(
        case,
        make_record(case, [])
    )

    assert result["tool_recall"] == 0

    assert not result["task_pass"]


def test_unnecessary_tool_call(case_map):

    case = case_map["EVAL_006"]

    result = evaluate_tools(
        case,
        make_record(
            case,
            [make_call("query_battery_status")]
        )
    )

    assert not result["task_pass"]


def test_business_error():

    call = make_call(
        "query_battery_status",
        result={"error": "Battery not found"}
    )

    assert not is_successful_call(call)


# ========================================
# Retrieval metrics
# ========================================

@pytest.mark.parametrize(
    "retrieved,k,hit,recall,rr",
    [
        (["a", "b"], 2, 1, 1, 1),
        (["x", "a"], 2, 1, 0.5, 0.5),
        (["x", "y"], 2, 0, 0, 0),
        (["a", "a"], 2, 1, 0.5, 1),
        (["x", "a"], 1, 0, 0, 0)
    ]
)
def test_retrieval_metrics(
    retrieved,
    k,
    hit,
    recall,
    rr
):

    result = calculate_retrieval_metrics(
        retrieved,
        ["a", "b"],
        k
    )

    assert result["hit_rate"] == hit

    assert result["recall"] == recall

    assert result["reciprocal_rank"] == rr


def test_missing_retrieval_call(case_map):

    case = case_map["EVAL_004"]

    result = evaluate_retrieval(
        case,
        make_record(case, []),
        k=3
    )

    assert result["hit_rate"] == 0

    assert result["recall"] == 0

    assert result["mrr"] == 0


# ========================================
# Numerical metrics
# ========================================

@pytest.mark.parametrize(
    "answer,status",
    [
        ("有符号误差：+2.45 百分点", "PASS"),
        ("有符号误差：+2.45 个百分点", "PASS"),
        ("有符号误差：+2.45 pp", "PASS"),
        ("模型高估了约 2.45 个百分点", "PASS"),
        ("模型低估了 2.45 个百分点", "FAIL"),
        ("有符号误差：+3.45 百分点", "FAIL"),
        ("绝对误差：2.45 百分点", "REVIEW"),
        ("模型估计 SOH 为 74.74%", "REVIEW")
    ]
)
def test_signed_error_scoring(answer, status):

    expected = ExpectedNumber(
        name="signed_error",
        value=2.4505,
        tolerance=0.05,
        unit="pp"
    )

    result = evaluate_number(expected, answer)

    assert result["status"] == status


def test_conflicting_numerical_values():

    expected = ExpectedNumber(
        name="actual_soh",
        value=72.2937,
        tolerance=0.05,
        unit="%"
    )

    answer = (
        "实际 SOH 为 72.29%\n"
        "实际 SOH 为 80.00%"
    )

    result = evaluate_number(expected, answer)

    assert result["status"] == "REVIEW"


# ========================================
# Citation metrics
# ========================================

def test_duplicate_citations():

    answer = (
        "[知识来源: test.md:1]\n"
        "[知识来源: test.md:1]"
    )

    assert extract_citations(answer) == [
        "test.md:1"
    ]


@pytest.mark.parametrize(
    "answer,expected",
    [
        ("[知识来源: test.md:1]", True),
        ("[知识来源: test.md:99]", False),
        ("没有任何引用", False)
    ]
)
def test_citation_validation(
    case_map,
    answer,
    expected
):

    case = case_map["EVAL_004"]

    record = make_record(
        case,
        [make_rag_call(["test.md:1"])],
        answer=answer
    )

    result = evaluate_citations(case, record)

    assert result["task_pass"] == expected


# ========================================
# Performance metrics
# ========================================

def test_percentile():

    values = [1, 2, 3, 4, 5, 6]

    assert percentile(values, 95) == 6

    assert percentile(values, 50) == 3


def test_empty_percentile():

    assert percentile([], 95) is None


def test_invalid_percentile():

    with pytest.raises(ValueError):

        percentile([1, 2], 101)


# ========================================
# Synthetic full evaluation report
# ========================================

@pytest.fixture
def synthetic_report(tmp_path):

    dataset = load_dataset()

    records = []

    for index, case in enumerate(
        dataset.cases,
        start=1
    ):

        calls = []

        answer = case.reference_answer

        for name in case.expected_tools:

            if name == "search_battery_knowledge":

                ids = (
                    case.relevant_chunk_ids
                    or ["anomaly_detection.md:6"]
                )

                calls.append(make_rag_call(ids))

                answer += (
                    f"\n[知识来源: {ids[0]}]"
                )

            else:

                calls.append(
                    make_call(
                        name,
                        case.expected_arguments.get(
                            name, {}
                        )
                    )
                )

        records.append(
            make_record(
                case,
                calls,
                answer=answer,
                elapsed=float(index)
            )
        )

    report = {
        "dataset_name": dataset.dataset_name,
        "dataset_version": dataset.version,
        "total_cases": len(records),
        "completed_cases": len(records),
        "failed_cases": 0,
        "records": records
    }

    path = tmp_path / "raw_run_test.json"

    path.write_text(
        json.dumps(report, ensure_ascii=False),
        encoding="utf-8"
    )

    return path


def test_performance_summary(synthetic_report):

    result = evaluate_performance_report(
        synthetic_report
    )["summary"]

    assert result["completion_rate"] == 1

    assert result["mean_latency_seconds"] == 3.5

    assert result["p50_latency_seconds"] == 3.5

    assert result["p95_latency_seconds"] == 6

    assert result["total_tool_calls"] == 8

    assert result["tool_success_rate"] == 1


# ========================================
# Report generation
# ========================================

def test_comprehensive_report(synthetic_report):

    result = generate_evaluation(
        synthetic_report
    )

    assert result["tool_metrics"]["summary"][
        "tool_task_pass_rate"
    ] == 1

    assert result["retrieval_metrics"]["summary"][
        "recall"
    ] == 1

    assert result["numerical_metrics"]["summary"][
        "numerical_accuracy"
    ] == 1

    assert result["citation_metrics"]["summary"][
        "citation_precision"
    ] == 1

    assert len(result["source_sha256"]) == 64

    assert result["manual_review"] == []


def test_save_reports(synthetic_report):

    evaluation = generate_evaluation(
        synthetic_report
    )

    json_path, markdown_path = save_reports(
        evaluation,
        synthetic_report
    )

    assert json_path.is_file()

    assert markdown_path.is_file()

    assert synthetic_report.is_file()

    saved = json.loads(
        json_path.read_text(encoding="utf-8")
    )

    assert saved == evaluation

    assert "## 7. Limitations" in (
        markdown_path.read_text(encoding="utf-8")
    )


def test_markdown_report(synthetic_report):

    evaluation = generate_evaluation(
        synthetic_report
    )

    markdown = build_markdown(evaluation)

    assert "Quality Metrics" in markdown

    assert "Performance Metrics" in markdown

    assert "Manual Faithfulness Review" in markdown


def test_manual_review_wrong_run(synthetic_report):

    with pytest.raises(ValueError):

        generate_evaluation(
            synthetic_report,
            include_review=True
        )

