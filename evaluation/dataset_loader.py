
import json

from pathlib import Path
from collections import Counter
from typing import Literal, Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "evaluation"
    / "datasets"
    / "golden_dataset.json"
)


NonEmptyString = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]


# ========================================
# Expected Numerical Result
# ========================================

class ExpectedNumber(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    name: NonEmptyString

    value: float = Field(
        allow_inf_nan=False
    )

    tolerance: float = Field(
        ge=0,
        allow_inf_nan=False
    )

    unit: Literal["%", "pp", "cycle", "count"]


# ========================================
# Evaluation Case
# ========================================

class EvaluationCase(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    case_id: NonEmptyString

    category: NonEmptyString

    difficulty: Literal[
        "easy",
        "medium",
        "hard"
    ]

    question: NonEmptyString

    expected_tools: list[NonEmptyString]

    expected_arguments: dict[str, dict]

    expected_numbers: list[ExpectedNumber]

    relevant_chunk_ids: list[NonEmptyString] = Field(
        default_factory=list
    )

    citation_required: bool = False

    reference_answer: NonEmptyString

    @model_validator(mode="after")
    def validate_case(self):

        if len(self.expected_tools) != len(
            set(self.expected_tools)
        ):
            raise ValueError(
                "Duplicate expected tools"
            )

        if not set(self.expected_arguments).issubset(
            self.expected_tools
        ):
            raise ValueError(
                "Arguments reference unexpected tools"
            )

        number_names = [
            item.name
            for item in self.expected_numbers
        ]

        if len(number_names) != len(set(number_names)):
            raise ValueError(
                "Duplicate expected number names"
            )

        if len(self.relevant_chunk_ids) != len(
            set(self.relevant_chunk_ids)
        ):
            raise ValueError(
                "Duplicate relevant chunk IDs"
            )

        if (
            self.citation_required
            or self.relevant_chunk_ids
        ) and (
            "search_battery_knowledge"
            not in self.expected_tools
        ):
            raise ValueError(
                "Knowledge evaluation requires RAG tool"
            )

        return self


# ========================================
# Golden Dataset
# ========================================

class GoldenDataset(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    dataset_name: NonEmptyString

    version: NonEmptyString

    description: NonEmptyString

    cases: list[EvaluationCase] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_unique_ids(self):

        ids = [
            case.case_id
            for case in self.cases
        ]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate evaluation case IDs"
            )

        return self


# ========================================
# Dataset Loader
# ========================================

def load_dataset(
    path: Path = DATASET_PATH
) -> GoldenDataset:

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    raw_data = json.loads(
        path.read_text(encoding="utf-8")
    )

    return GoldenDataset.model_validate(
        raw_data
    )


# ========================================
# Project Reference Validation
# ========================================

def load_dataset_for_report(
    report: dict,
    path: Path | None = None
) -> GoldenDataset:

    version = report.get("dataset_version")

    if path is None:
        known_datasets = {
            "1.0.0": DATASET_PATH,
            "2.0.0": DATASET_PATH.with_name(
                "golden_dataset_v2.json"
            )
        }

        if version not in known_datasets:
            raise ValueError(
                f"Unknown dataset version: {version}"
            )

        path = known_datasets[version]

    dataset = load_dataset(path)

    if (
        report.get("dataset_name") != dataset.dataset_name
        or version != dataset.version
    ):
        raise ValueError("Report and dataset version mismatch")

    return dataset


def validate_project_references(
    dataset: GoldenDataset
) -> None:

    from tools.registry import TOOLS, TOOL_REGISTRY
    from rag.document_loader import load_documents
    from rag.text_splitter import split_documents

    registered_tools = set(TOOL_REGISTRY)

    tool_parameters = {
        spec["function"]["name"]: set(
            spec["function"]["parameters"]
            .get("properties", {})
        )
        for spec in TOOLS
    }

    chunks = split_documents(
        load_documents()
    )

    valid_chunk_ids = {
        chunk.metadata["chunk_id"]
        for chunk in chunks
    }

    for case in dataset.cases:

        unknown_tools = (
            set(case.expected_tools)
            - registered_tools
        )

        if unknown_tools:
            raise ValueError(
                f"{case.case_id}: "
                f"Unknown tools: {unknown_tools}"
            )

        for name, arguments in (
            case.expected_arguments.items()
        ):

            unknown_arguments = (
                set(arguments)
                - tool_parameters[name]
            )

            if unknown_arguments:
                raise ValueError(
                    f"{case.case_id}: "
                    f"Unknown arguments: "
                    f"{unknown_arguments}"
                )

        unknown_chunks = (
            set(case.relevant_chunk_ids)
            - valid_chunk_ids
        )

        if unknown_chunks:
            raise ValueError(
                f"{case.case_id}: "
                f"Unknown chunks: {unknown_chunks}"
            )

    print("Registered tools:", len(registered_tools))

    print("Knowledge chunks:", len(valid_chunk_ids))

    print("Project references: PASSED")


# ========================================
# CLI
# ========================================

if __name__ == "__main__":

    dataset = load_dataset()

    print("===== DATASET VALIDATION =====")

    print("Dataset:", dataset.dataset_name)

    print("Version:", dataset.version)

    print("Total cases:", len(dataset.cases))

    print("\nValidated evaluation cases:")

    for case in dataset.cases:

        print(
            f"{case.case_id} | "
            f"{case.category} | "
            f"{case.difficulty} | "
            f"Tools: {len(case.expected_tools)} | "
            f"Numbers: {len(case.expected_numbers)}"
        )

    print("\nCategory distribution:")

    for category, count in Counter(
        case.category
        for case in dataset.cases
    ).items():

        print(category, ":", count)

    print("\nSchema validation: PASSED")

    validate_project_references(dataset)

    print("\n===== DATASET VALIDATION SUCCESS =====")

