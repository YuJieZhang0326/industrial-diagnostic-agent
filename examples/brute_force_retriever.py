
import numpy as np

from langchain_core.documents import Document

from rag.document_loader import load_documents
from rag.text_splitter import split_documents
from rag.embedding import embed_documents, embed_query


def retrieve(
    query: str,
    chunks: list[Document],
    document_vectors: np.ndarray,
    top_k: int = 3
) -> list[dict]:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    if not chunks:
        raise ValueError("Chunks cannot be empty")

    if type(top_k) is not int or top_k <= 0:
        raise ValueError("top_k must be a positive integer")

    if document_vectors.shape != (len(chunks), 384):
        raise ValueError("Invalid document vector shape")

    if not np.isfinite(document_vectors).all():
        raise ValueError("Invalid document vectors")

    if not np.allclose(
        np.linalg.norm(document_vectors, axis=1),
        1.0,
        atol=1e-5
    ):
        raise ValueError("Document vectors must be normalized")

    # 1. Encode user query

    query_vector = embed_query(query)

    # 2. Calculate cosine similarity

    scores = document_vectors @ query_vector

    # 3. Sort scores in descending order

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    # 4. Select Top-K results

    top_indices = ranked_indices[:top_k]

    results = []

    for rank, index in enumerate(
        top_indices, start=1
    ):

        chunk = chunks[int(index)]

        results.append({
            "rank": rank,
            "score": float(scores[index]),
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


if __name__ == "__main__":

    print("===== BUILDING KNOWLEDGE VECTORS =====")

    documents = load_documents()

    chunks = split_documents(documents)

    document_vectors = embed_documents(chunks)

    print("Documents:", len(documents))
    print("Chunks:", len(chunks))
    print("Vector shape:", document_vectors.shape)

    query = input("\n请输入检索问题：").strip()

    results = retrieve(
        query=query,
        chunks=chunks,
        document_vectors=document_vectors,
        top_k=3
    )

    print("\n===== TOP-K RETRIEVAL RESULTS =====")

    for result in results:

        print("\n------------------------------")

        print("Rank:", result["rank"])

        print("Score:", round(result["score"], 6))

        print("Chunk ID:", result["chunk_id"])

        print("Source:", result["source"])

        print("Section:", result["section"])

        print("\nContent:")

        print(result["content"])

    print("\n===== RETRIEVAL SUMMARY =====")

    print("Query:", query)

    print("Total candidates:", len(chunks))

    print("Returned results:", len(results))

    print("\n===== RETRIEVAL SUCCESS =====")

