
import numpy as np

from rag.embedding import (
    embed_query,
    EMBEDDING_DIMENSION
)

from rag.vector_store import load_vector_store


def search_index(
    index,
    chunks,
    query_vector: np.ndarray,
    top_k: int = 3
) -> list[dict]:

    if type(top_k) is not int or top_k <= 0:
        raise ValueError(
            "top_k must be a positive integer"
        )

    if not chunks:
        raise ValueError("Chunks cannot be empty")

    if index.ntotal != len(chunks):
        raise ValueError("Index and chunks mismatch")

    if query_vector.shape != (EMBEDDING_DIMENSION,):
        raise ValueError("Invalid query vector shape")

    if not np.isfinite(query_vector).all():
        raise ValueError("Invalid query vector")

    if not np.isclose(
        np.linalg.norm(query_vector),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Query vector must be normalized")

    # 1. Limit retrieval count

    top_k = min(top_k, index.ntotal)

    # 2. Convert query to a 2D matrix

    query_matrix = np.ascontiguousarray(
        query_vector.reshape(1, -1),
        dtype=np.float32
    )

    # 3. Search FAISS index

    scores, indices = index.search(
        query_matrix,
        top_k
    )

    # 4. Retrieve original chunks

    results = []

    for rank, (score, position) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if not 0 <= position < len(chunks):
            raise ValueError("Invalid chunk position")

        chunk = chunks[int(position)]

        results.append({
            "rank": rank,
            "score": float(score),
            "chunk_id": chunk.metadata["chunk_id"],
            "source": chunk.metadata["source"],
            "title": chunk.metadata["title"],
            "section": chunk.metadata["section"],
            "content": chunk.page_content,
            "source_references": chunk.metadata[
                "source_references"
            ]
        })

    return results


def retrieve_faiss(
    query: str,
    index,
    chunks,
    top_k: int = 3
) -> list[dict]:

    query_vector = embed_query(query)

    return search_index(
        index,
        chunks,
        query_vector,
        top_k
    )


if __name__ == "__main__":

    print("===== LOADING VECTOR STORE =====")

    index, chunks = load_vector_store()

    print("Total vectors:", index.ntotal)
    print("Dimension:", index.d)

    query = input(
        "\n请输入检索问题："
    ).strip()

    query_vector = embed_query(query)

    results = search_index(
        index,
        chunks,
        query_vector,
        top_k=3
    )

    print("\n===== FAISS TOP-K RESULTS =====")

    for result in results:

        print("\n------------------------------")

        print("Rank:", result["rank"])
        print("Score:", round(result["score"], 6))
        print("Chunk ID:", result["chunk_id"])
        print("Section:", result["section"])

        print("\nContent:")
        print(result["content"])

    # 5. Compare with NumPy exact search

    document_vectors = index.reconstruct_n(
        0,
        index.ntotal
    )

    numpy_scores = document_vectors @ query_vector

    numpy_indices = np.argsort(
        -numpy_scores,
        kind="stable"
    )[:3]

    numpy_chunk_ids = [
        chunks[int(i)].metadata["chunk_id"]
        for i in numpy_indices
    ]

    faiss_chunk_ids = [
        result["chunk_id"]
        for result in results
    ]

    faiss_scores = np.array([
        result["score"]
        for result in results
    ])

    scores_match = np.allclose(
        faiss_scores,
        numpy_scores[numpy_indices],
        atol=1e-5
    )

    print("\n===== NUMPY VS FAISS =====")

    print("NumPy ranking:", numpy_chunk_ids)

    print("FAISS ranking:", faiss_chunk_ids)

    print(
        "Ranking consistency:",
        numpy_chunk_ids == faiss_chunk_ids
    )

    print("Score consistency:", scores_match)

    assert scores_match

    print("\n===== FAISS RETRIEVAL SUCCESS =====")

