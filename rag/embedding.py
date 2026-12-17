import os


from functools import lru_cache

import numpy as np
import torch

from sentence_transformers import SentenceTransformer
from langchain_core.documents import Document

from rag.document_loader import load_documents
from rag.text_splitter import split_documents


MODEL_NAME = "intfloat/multilingual-e5-small"
EMBEDDING_DIMENSION = 384


@lru_cache(maxsize=1)
def load_embedding_model():

    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    model_source = (
        os.getenv("DIAGNOSTIC_EMBEDDING_MODEL_PATH")
        or MODEL_NAME
    )

    model = SentenceTransformer(
        model_source,
        device=device,
        local_files_only=True
    )

    if model.get_embedding_dimension() != EMBEDDING_DIMENSION:
        raise ValueError("Unexpected embedding dimension")

    return model


def encode_texts(
    texts: list[str]
) -> np.ndarray:

    if not texts:
        raise ValueError("Texts cannot be empty")

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    expected_shape = (
        len(texts),
        EMBEDDING_DIMENSION
    )

    if embeddings.shape != expected_shape:
        raise ValueError("Invalid embedding shape")

    if not np.isfinite(embeddings).all():
        raise ValueError("Non-finite embedding values")

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized")

    return embeddings


def embed_documents(
    documents: list[Document]
) -> np.ndarray:

    if not documents:
        raise ValueError("Documents cannot be empty")

    texts = []

    for document in documents:

        content = document.page_content.strip()

        if not content:
            raise ValueError("Document content cannot be empty")

        texts.append(
            f"passage: {content}"
        )

    return encode_texts(texts)


def embed_query(
    query: str
) -> np.ndarray:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty")

    embeddings = encode_texts([
        f"query: {query.strip()}"
    ])

    return embeddings[0]


if __name__ == "__main__":

    model = load_embedding_model()

    print("===== EMBEDDING MODEL =====")

    print("Model:", MODEL_NAME)
    print("Device:", model.device)
    print("Dimension:", model.get_embedding_dimension())
    print("Max sequence length:", model.max_seq_length)

    documents = load_documents()

    chunks = split_documents(documents)

    print("\n===== DOCUMENT EMBEDDINGS =====")

    vectors = embed_documents(chunks)

    print("Total chunks:", len(chunks))
    print("Vector shape:", vectors.shape)
    print("Data type:", vectors.dtype)
    print("Total values:", vectors.size)
    print("Memory bytes:", vectors.nbytes)

    print("\nFirst vector preview:")

    print(vectors[0][:10])

    print("\n===== QUERY EMBEDDING =====")

    query = "Isolation Forest 的异常评分是故障概率吗？"

    query_vector = embed_query(query)

    print("Query:", query)
    print("Query shape:", query_vector.shape)

    print("Query vector preview:")
    print(query_vector[:10])

    print("\n===== NORMALIZATION CHECK =====")

    norms = np.linalg.norm(
        vectors,
        axis=1
    )

    print("Min document norm:", float(norms.min()))
    print("Max document norm:", float(norms.max()))

    print("Query norm:", float(
        np.linalg.norm(query_vector)
    ))

    print("\n===== EMBEDDING SUCCESS =====")

