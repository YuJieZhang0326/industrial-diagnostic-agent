
import json
from pathlib import Path
from hashlib import sha256

import faiss
import numpy as np

from langchain_core.documents import Document

from rag.document_loader import (
    DOCUMENT_DIR,
    load_documents
)
from rag.text_splitter import split_documents
from rag.embedding import (
    embed_documents,
    MODEL_NAME,
    EMBEDDING_DIMENSION
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INDEX_DIR = PROJECT_ROOT / "knowledge" / "index"

# Separate store: battery retrieval results stay unchanged.
COMPRESSOR_DOCUMENT_DIR = (
    PROJECT_ROOT / "knowledge" / "compressor"
)

COMPRESSOR_INDEX_DIR = INDEX_DIR / "compressor"


# 1. Build and save vector store

def build_vector_store(
    directory: Path = INDEX_DIR,
    document_dir: Path = DOCUMENT_DIR
):

    directory = Path(directory)

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

    documents = load_documents(document_dir)

    chunks = split_documents(documents)

    vectors = embed_documents(chunks)

    vectors = np.ascontiguousarray(
        vectors,
        dtype=np.float32
    )

    index = faiss.IndexFlatIP(
        EMBEDDING_DIMENSION
    )

    index.add(vectors)

    index_path = (
        directory / "battery_knowledge.faiss"
    )

    metadata_path = directory / "chunks.json"

    faiss.write_index(
        index,
        str(index_path)
    )

    metadata = {
        "model_name": MODEL_NAME,
        "embedding_dimension": EMBEDDING_DIMENSION,
        "index_type": "IndexFlatIP",
        "normalized": True,
        "chunk_count": len(chunks),
        "index_sha256": sha256(
            index_path.read_bytes()
        ).hexdigest(),
        "chunks": [
            {
                "page_content": chunk.page_content,
                "metadata": chunk.metadata
            }
            for chunk in chunks
        ]
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    return index, chunks


# 2. Load existing vector store

def load_vector_store(
    directory: Path = INDEX_DIR
):

    directory = Path(directory)

    index_path = (
        directory / "battery_knowledge.faiss"
    )

    metadata_path = directory / "chunks.json"

    if not index_path.is_file():
        raise FileNotFoundError(
            "FAISS index not found"
        )

    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Chunk metadata not found"
        )

    metadata = json.loads(
        metadata_path.read_text(
            encoding="utf-8"
        )
    )

    if metadata["model_name"] != MODEL_NAME:
        raise ValueError("Embedding model mismatch")

    if metadata["embedding_dimension"] != EMBEDDING_DIMENSION:
        raise ValueError("Embedding dimension mismatch")

    if metadata["index_type"] != "IndexFlatIP":
        raise ValueError("Invalid index type")

    if metadata["normalized"] is not True:
        raise ValueError("Expected normalized vectors")

    actual_hash = sha256(
        index_path.read_bytes()
    ).hexdigest()

    if actual_hash != metadata["index_sha256"]:
        raise ValueError("Index checksum mismatch")

    index = faiss.read_index(
        str(index_path)
    )

    chunks = [
        Document(
            page_content=item["page_content"],
            metadata=item["metadata"]
        )
        for item in metadata["chunks"]
    ]

    if index.d != EMBEDDING_DIMENSION:
        raise ValueError("Invalid index dimension")

    if index.metric_type != faiss.METRIC_INNER_PRODUCT:
        raise ValueError("Invalid index metric")

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks count mismatch")

    if len(chunks) != metadata["chunk_count"]:
        raise ValueError("Invalid chunk count")

    return index, chunks


# 3. Build and verify

if __name__ == "__main__":

    print("===== BUILDING VECTOR STORE =====")

    index, chunks = build_vector_store()

    print("Index type:", type(index).__name__)
    print("Dimension:", index.d)
    print("Total vectors:", index.ntotal)
    print("Total chunks:", len(chunks))

    print("\n===== SAVED FILES =====")

    for path in sorted(INDEX_DIR.iterdir()):

        if path.is_file():

            print(
                path.name,
                round(path.stat().st_size / 1024, 2),
                "KiB"
            )

    print("\n===== LOADING VECTOR STORE =====")

    loaded_index, loaded_chunks = load_vector_store()

    print("Loaded dimension:", loaded_index.d)

    print("Loaded vectors:", loaded_index.ntotal)

    print("Loaded chunks:", len(loaded_chunks))

    original_vectors = index.reconstruct_n(
        0, index.ntotal
    )

    loaded_vectors = loaded_index.reconstruct_n(
        0, loaded_index.ntotal
    )

    assert np.array_equal(
        original_vectors,
        loaded_vectors
    )

    assert [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ] == [
        chunk.metadata["chunk_id"]
        for chunk in loaded_chunks
    ]

    print("Vector consistency: True")
    print("Chunk ID consistency: True")

    _, compressor_chunks = build_vector_store(
        COMPRESSOR_INDEX_DIR,
        COMPRESSOR_DOCUMENT_DIR
    )

    load_vector_store(COMPRESSOR_INDEX_DIR)

    print("Compressor chunks:", len(compressor_chunks))

    print("\n===== VECTOR STORE SUCCESS =====")

