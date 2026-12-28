
import json

from functools import lru_cache

from rag.embedding import MODEL_NAME
from rag.vector_store import (
    COMPRESSOR_INDEX_DIR,
    load_vector_store
)
from rag.faiss_retriever import retrieve_faiss


@lru_cache(maxsize=1)
def get_knowledge_store():

    return load_vector_store()


@lru_cache(maxsize=1)
def get_compressor_store():

    return load_vector_store(COMPRESSOR_INDEX_DIR)


def search_battery_knowledge(
    query: str,
    top_k: int = 3
) -> dict:

    return search_store(query, top_k, get_knowledge_store)


def search_compressor_knowledge(
    query: str,
    top_k: int = 3
) -> dict:

    return search_store(query, top_k, get_compressor_store)


def search_store(query: str, top_k: int, get_store) -> dict:

    # 1. Validate input

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Query cannot be empty"
        )

    if type(top_k) is not int or not 1 <= top_k <= 10:

        raise ValueError(
            "top_k must be an integer between 1 and 10"
        )

    query = query.strip()

    # 2. Load cached knowledge store

    index, chunks = get_store()

    # 3. Retrieve relevant knowledge

    results = retrieve_faiss(
        query=query,
        index=index,
        chunks=chunks,
        top_k=top_k
    )

    # 4. Build structured response

    return {
        "query": query,

        "embedding_model": MODEL_NAME,

        "retrieval_method": "FAISS IndexFlatIP",

        "score_type": "cosine_similarity",

        "total_candidates": len(chunks),

        "requested_top_k": top_k,

        "returned_results": len(results),

        "results": results,

        "disclaimer": (
            "Retrieved passages are project knowledge "
            "summaries and technical references. "
            "Similarity scores are not probabilities "
            "or evidence of factual correctness. "
            "Retrieved passages may be irrelevant. "
            "Not an industrial safety certification."
        )
    }


if __name__ == "__main__":

    print("===== KNOWLEDGE TOOL TEST =====")

    result = search_battery_knowledge(
        query="Isolation Forest 的异常评分是故障概率吗？",
        top_k=3
    )

    print(json.dumps(
        result,
        indent=4,
        ensure_ascii=False,
        allow_nan=False
    ))

    print("\n===== CACHE CHECK =====")

    print(get_knowledge_store.cache_info())

    print("\n===== KNOWLEDGE TOOL SUCCESS =====")
0
