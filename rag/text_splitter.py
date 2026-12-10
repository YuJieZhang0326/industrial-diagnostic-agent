
import re

from langchain_core.documents import Document

from rag.document_loader import load_documents


def split_document(
    document: Document
) -> list[Document]:

    chunks = []

    sections = re.split(
        r"(?m)^##[ \t]+",
        document.page_content
    )

    source = document.metadata["source"]
    title = document.metadata["title"]

    source_references = ""

    # Extract source references

    for section in sections[1:]:

        heading, _, body = section.partition("\n")

        if heading.strip() == "来源":

            source_references = body.strip()

    # Build knowledge chunks

    for index, section in enumerate(
        sections[1:], start=1
    ):

        heading, _, body = section.partition("\n")

        heading = heading.strip()
        body = body.strip()

        if not body or heading == "来源":
            continue

        content = (
            f"# {title}\n\n"
            f"## {heading}\n\n"
            f"{body}"
        )

        chunk = Document(
            page_content=content,
            metadata={
                **document.metadata,
                "section": heading,
                "chunk_id": f"{source}:{index}",
                "chunk_index": index,
                "char_count": len(content),
                "source_references": source_references
            }
        )

        chunks.append(chunk)

    return chunks


def split_documents(
    documents: list[Document]
) -> list[Document]:

    chunks = []

    for document in documents:

        chunks.extend(
            split_document(document)
        )

    if not chunks:
        raise ValueError("No valid chunks found")

    return chunks


if __name__ == "__main__":

    documents = load_documents()

    chunks = split_documents(documents)

    print("===== TEXT CHUNKING =====")

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))

    for chunk in chunks:

        print("\n------------------------------")

        print("Chunk ID:", chunk.metadata["chunk_id"])

        print("Source:", chunk.metadata["source"])

        print("Section:", chunk.metadata["section"])

        print("Characters:", len(chunk.page_content))

        print("Preview:", chunk.page_content[:100])

    lengths = [
        len(chunk.page_content)
        for chunk in chunks
    ]

    print("\n===== CHUNKING SUMMARY =====")

    print("Total documents:", len(documents))
    print("Total chunks:", len(chunks))
    print("Min characters:", min(lengths))
    print("Max characters:", max(lengths))
    print("Average characters:", round(
        sum(lengths) / len(lengths), 2
    ))

    chunk_ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(chunk_ids) == len(set(chunk_ids))

    print("Chunk IDs unique: True")

    print("\n===== TEXT SPLITTER SUCCESS =====")
