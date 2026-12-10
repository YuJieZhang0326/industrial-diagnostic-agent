
from pathlib import Path

from langchain_core.documents import Document


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOCUMENT_DIR = (
    PROJECT_ROOT / "knowledge" / "documents"
)


def load_documents(
    directory: Path = DOCUMENT_DIR
) -> list[Document]:

    directory = Path(directory)

    if not directory.is_dir():
        raise FileNotFoundError(
            f"Document directory not found: {directory}"
        )

    documents = []

    for path in sorted(directory.glob("*.md")):

        content = path.read_text(
            encoding="utf-8"
        ).strip()

        if not content:
            continue

        title = next(
            (
                line[2:].strip()
                for line in content.splitlines()
                if line.startswith("# ")
            ),
            path.stem
        )

        document = Document(
            page_content=content,
            metadata={
                "source": path.name,
                "title": title,
                "file_type": "markdown",
                "char_count": len(content)
            }
        )

        documents.append(document)

    if not documents:
        raise ValueError(
            "No valid documents found"
        )

    return documents


if __name__ == "__main__":

    documents = load_documents()

    print("===== DOCUMENT LOADING =====")

    print("Total documents:", len(documents))

    for i, document in enumerate(
        documents, start=1
    ):

        print(f"\n===== DOCUMENT {i} =====")

        print(
            "Source:",
            document.metadata["source"]
        )

        print(
            "Title:",
            document.metadata["title"]
        )

        print(
            "Characters:",
            document.metadata["char_count"]
        )

        print(
            "Preview:",
            document.page_content[:150]
        )

    total_chars = sum(
        len(document.page_content)
        for document in documents
    )

    print("\n===== LOADING SUMMARY =====")

    print("Total documents:", len(documents))
    print("Total characters:", total_chars)

    print("\n===== DOCUMENT LOADER SUCCESS =====")

