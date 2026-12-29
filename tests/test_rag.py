
import json

import faiss
import numpy as np
import pytest

from langchain_core.documents import Document

from rag.document_loader import load_documents
from rag.text_splitter import split_documents
from rag.embedding import embed_documents, embed_query
from examples.brute_force_retriever import retrieve
from rag.faiss_retriever import search_index

import rag.embedding as embedding_module
import examples.brute_force_retriever as retriever_module
import rag.vector_store as vector_store_module
import tools.knowledge as knowledge_module


# ========================================
# Fixtures
# ========================================

@pytest.fixture
def sample_documents():

    return [
        Document(
            page_content=(
                "# 电池知识\n\n"
                "## SOH 定义\n\n"
                "SOH 表示电池健康状态。\n\n"
                "## 异常检测\n\n"
                "异常评分不是故障概率。\n\n"
                "## 来源\n\n"
                "Project test reference"
            ),
            metadata={
                "source": "test.md",
                "title": "电池知识",
                "file_type": "markdown"
            }
        )
    ]


@pytest.fixture
def sample_chunks(sample_documents):

    return split_documents(sample_documents)


@pytest.fixture
def sample_vectors():

    vectors = np.zeros(
        (2, 384),
        dtype=np.float32
    )

    vectors[0, 0] = 1.0
    vectors[1, 1] = 1.0

    return vectors


@pytest.fixture
def query_vector():

    vector = np.zeros(
        384,
        dtype=np.float32
    )

    vector[1] = 1.0

    return vector


@pytest.fixture
def sample_index(sample_vectors):

    index = faiss.IndexFlatIP(384)

    index.add(sample_vectors)

    return index


# ========================================
# Document Loader
# ========================================

def test_load_project_documents():

    documents = load_documents()

    assert len(documents) == 3

    assert {
        doc.metadata["source"]
        for doc in documents
    } == {
        "battery_soh.md",
        "soh_estimation.md",
        "anomaly_detection.md"
    }


def test_load_missing_directory(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_documents(tmp_path / "missing")


def test_load_empty_directory(tmp_path):

    with pytest.raises(ValueError):

        load_documents(tmp_path)


def test_skip_empty_document(tmp_path):

    (tmp_path / "empty.md").write_text(
        "",
        encoding="utf-8"
    )

    (tmp_path / "valid.md").write_text(
        "# Test\n\nValid content",
        encoding="utf-8"
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1

    assert documents[0].metadata["source"] == "valid.md"


# ========================================
# Text Splitter
# ========================================

def test_project_chunk_count():

    chunks = split_documents(load_documents())

    assert len(chunks) == 16


def test_split_sections(sample_chunks):

    assert len(sample_chunks) == 2

    assert sample_chunks[0].metadata["section"] == "SOH 定义"

    assert sample_chunks[1].metadata["section"] == "异常检测"


def test_chunk_ids_unique():

    chunks = split_documents(load_documents())

    ids = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
    ]

    assert len(ids) == len(set(ids))


def test_chunk_metadata(sample_chunks):

    for chunk in sample_chunks:

        assert chunk.metadata["source"] == "test.md"

        assert chunk.metadata["title"] == "电池知识"

        assert chunk.metadata["char_count"] == len(
            chunk.page_content
        )


def test_source_references(sample_chunks):

    for chunk in sample_chunks:

        assert chunk.metadata["section"] != "来源"

        assert (
            chunk.metadata["source_references"]
            == "Project test reference"
        )


def test_split_empty_documents():

    with pytest.raises(ValueError):

        split_documents([])


# ========================================
# Embedding
# ========================================

def test_document_embedding_prefix(
    monkeypatch,
    sample_chunks,
    sample_vectors
):

    captured = []

    def fake_encode(texts):

        captured.extend(texts)

        return sample_vectors

    monkeypatch.setattr(
        embedding_module,
        "encode_texts",
        fake_encode
    )

    vectors = embed_documents(sample_chunks)

    assert vectors.shape == (2, 384)

    assert all(
        text.startswith("passage: ")
        for text in captured
    )


def test_query_embedding_prefix(
    monkeypatch,
    query_vector
):

    def fake_encode(texts):

        assert texts == ["query: test question"]

        return query_vector.reshape(1, -1)

    monkeypatch.setattr(
        embedding_module,
        "encode_texts",
        fake_encode
    )

    result = embed_query("test question")

    assert result.shape == (384,)

    assert np.isclose(
        np.linalg.norm(result),
        1.0
    )


@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123]
)
def test_invalid_query_embedding(query):

    with pytest.raises(ValueError):

        embed_query(query)


def test_empty_document_embedding():

    with pytest.raises(ValueError):

        embed_documents([])


# ========================================
# NumPy Retrieval
# ========================================

def test_numpy_retrieval(
    monkeypatch,
    sample_chunks,
    sample_vectors,
    query_vector
):

    monkeypatch.setattr(
        retriever_module,
        "embed_query",
        lambda query: query_vector
    )

    results = retrieve(
        "test query",
        sample_chunks,
        sample_vectors,
        top_k=2
    )

    assert len(results) == 2

    assert results[0]["section"] == "异常检测"

    assert results[0]["score"] == pytest.approx(1.0)

    assert results[1]["score"] == pytest.approx(0.0)


# ========================================
# FAISS Retrieval
# ========================================

def test_faiss_ranking(
    sample_index,
    sample_chunks,
    query_vector
):

    results = search_index(
        sample_index,
        sample_chunks,
        query_vector,
        top_k=2
    )

    assert len(results) == 2

    assert results[0]["section"] == "异常检测"

    assert results[0]["score"] == pytest.approx(1.0)

    assert results[1]["score"] == pytest.approx(0.0)


def test_faiss_top_k_limit(
    sample_index,
    sample_chunks,
    query_vector
):

    results = search_index(
        sample_index,
        sample_chunks,
        query_vector,
        top_k=10
    )

    assert len(results) == 2


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True]
)
def test_faiss_invalid_top_k(
    sample_index,
    sample_chunks,
    query_vector,
    top_k
):

    with pytest.raises(ValueError):

        search_index(
            sample_index,
            sample_chunks,
            query_vector,
            top_k=top_k
        )


def test_faiss_invalid_dimension(
    sample_index,
    sample_chunks
):

    with pytest.raises(ValueError):

        search_index(
            sample_index,
            sample_chunks,
            np.zeros(100, dtype=np.float32)
        )


def test_faiss_unnormalized_query(
    sample_index,
    sample_chunks,
    query_vector
):

    with pytest.raises(ValueError):

        search_index(
            sample_index,
            sample_chunks,
            query_vector * 2
        )


def test_faiss_numpy_consistency(
    sample_index,
    sample_chunks,
    sample_vectors,
    query_vector
):

    results = search_index(
        sample_index,
        sample_chunks,
        query_vector,
        top_k=2
    )

    scores = sample_vectors @ query_vector

    indices = np.argsort(-scores)

    assert [
        result["chunk_id"]
        for result in results
    ] == [
        sample_chunks[i].metadata["chunk_id"]
        for i in indices
    ]


# ========================================
# Vector Store
# ========================================

@pytest.fixture
def saved_store(
    tmp_path,
    monkeypatch,
    sample_documents,
    sample_vectors
):

    monkeypatch.setattr(
        vector_store_module,
        "load_documents",
        lambda directory: sample_documents
    )

    monkeypatch.setattr(
        vector_store_module,
        "embed_documents",
        lambda chunks: sample_vectors
    )

    vector_store_module.build_vector_store(
        tmp_path
    )

    return tmp_path


def test_vector_store_round_trip(
    saved_store,
    sample_vectors
):

    index, chunks = (
        vector_store_module.load_vector_store(
            saved_store
        )
    )

    assert index.d == 384

    assert index.ntotal == 2

    assert len(chunks) == 2

    assert np.array_equal(
        index.reconstruct_n(0, 2),
        sample_vectors
    )


def test_missing_vector_store(tmp_path):

    with pytest.raises(FileNotFoundError):

        vector_store_module.load_vector_store(
            tmp_path
        )


def test_corrupted_index(saved_store):

    path = saved_store / "battery_knowledge.faiss"

    with path.open("ab") as file:

        file.write(b"corrupted")

    with pytest.raises(
        ValueError,
        match="checksum"
    ):

        vector_store_module.load_vector_store(
            saved_store
        )


def test_embedding_model_mismatch(saved_store):

    path = saved_store / "chunks.json"

    metadata = json.loads(
        path.read_text(encoding="utf-8")
    )

    metadata["model_name"] = "wrong-model"

    path.write_text(
        json.dumps(metadata),
        encoding="utf-8"
    )

    with pytest.raises(
        ValueError,
        match="model mismatch"
    ):

        vector_store_module.load_vector_store(
            saved_store
        )


# ========================================
# Knowledge Tool
# ========================================

@pytest.mark.parametrize(
    "query",
    ["", "   ", None, 123]
)
def test_knowledge_invalid_query(query):

    with pytest.raises(ValueError):

        knowledge_module.search_battery_knowledge(
            query
        )


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 11, 1.5, True]
)
def test_knowledge_invalid_top_k(top_k):

    with pytest.raises(ValueError):

        knowledge_module.search_battery_knowledge(
            "test query",
            top_k
        )


def test_knowledge_tool_response(
    monkeypatch,
    sample_index,
    sample_chunks,
    query_vector
):

    monkeypatch.setattr(
        knowledge_module,
        "get_knowledge_store",
        lambda: (sample_index, sample_chunks)
    )

    def fake_retrieve(
        query,
        index,
        chunks,
        top_k
    ):

        return search_index(
            index,
            chunks,
            query_vector,
            top_k
        )

    monkeypatch.setattr(
        knowledge_module,
        "retrieve_faiss",
        fake_retrieve
    )

    result = (
        knowledge_module.search_battery_knowledge(
            "异常评分",
            top_k=1
        )
    )

    assert result["total_candidates"] == 2

    assert result["returned_results"] == 1

    assert result["score_type"] == "cosine_similarity"

    assert result["results"][0]["section"] == "异常检测"

    assert "disclaimer" in result

    json.dumps(result, allow_nan=False)


def test_knowledge_store_cache(
    monkeypatch,
    sample_index,
    sample_chunks
):

    calls = []

    def fake_load():

        calls.append(1)

        return sample_index, sample_chunks

    knowledge_module.get_knowledge_store.cache_clear()

    monkeypatch.setattr(
        knowledge_module,
        "load_vector_store",
        fake_load
    )

    try:

        first = knowledge_module.get_knowledge_store()

        second = knowledge_module.get_knowledge_store()

        assert first is second

        assert len(calls) == 1

        assert (
            knowledge_module
            .get_knowledge_store
            .cache_info()
            .hits == 1
        )

    finally:

        knowledge_module.get_knowledge_store.cache_clear()

