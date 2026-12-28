import pytest

from evaluation.dataset_loader import (
    DATASET_PATH,
    load_dataset,
    load_dataset_for_report,
    validate_project_references
)

from evaluation.runner import run_evaluation
from tools.registry import TOOL_REGISTRY


V2_PATH = DATASET_PATH.with_name(
    "golden_dataset_v2.json"
)


@pytest.mark.parametrize(
    "version, count",
    [
        ("1.0.0", 6),
        ("2.0.0", 30)
    ]
)
def test_dataset_auto_selection(version, count):

    original = load_dataset()

    report = {
        "dataset_name": original.dataset_name,
        "dataset_version": version
    }

    dataset = load_dataset_for_report(report)

    assert dataset.version == version
    assert len(dataset.cases) == count


def test_v2_preserves_original_cases():

    original = load_dataset()
    expanded = load_dataset(V2_PATH)

    assert expanded.cases[:6] == original.cases


def test_v2_project_references():

    dataset = load_dataset(V2_PATH)

    validate_project_references(dataset)


def test_v2_tool_coverage():

    dataset = load_dataset(V2_PATH)

    covered = {
        tool
        for case in dataset.cases
        for tool in case.expected_tools
    }

    # V2 covers the battery tools only.
    battery_tools = {
        name for name in TOOL_REGISTRY
        if "battery" in name
    }

    assert covered == battery_tools


def test_v2_retrieval_annotations():

    dataset = load_dataset(V2_PATH)

    annotated = [
        case
        for case in dataset.cases
        if case.relevant_chunk_ids
    ]

    assert len(annotated) == 7


def test_explicit_dataset_selection():

    original = load_dataset()

    dataset = load_dataset_for_report(
        {
            "dataset_name": original.dataset_name,
            "dataset_version": "2.0.0"
        },
        V2_PATH
    )

    assert len(dataset.cases) == 30


def test_mismatched_dataset_version():

    original = load_dataset()

    with pytest.raises(ValueError):

        load_dataset_for_report(
            {
                "dataset_name": original.dataset_name,
                "dataset_version": "2.0.0"
            },
            DATASET_PATH
        )


def test_mismatched_dataset_name():

    with pytest.raises(ValueError):

        load_dataset_for_report(
            {
                "dataset_name": "unknown_dataset",
                "dataset_version": "2.0.0"
            }
        )


def test_unknown_dataset_version():

    original = load_dataset()

    with pytest.raises(ValueError):

        load_dataset_for_report(
            {
                "dataset_name": original.dataset_name,
                "dataset_version": "99.0.0"
            }
        )


def test_v2_case_rejected_in_v1():

    with pytest.raises(
        ValueError,
        match="Unknown case ID"
    ):
        run_evaluation(case_id="EVAL_030")
