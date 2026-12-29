"""Compare keyword retrieval with E5 vectors on the same questions.

The original question is used as the query, without an Agent or LLM.
The dense method needs the local embedding model; keyword does not.

    python -m evaluation.retrieval_baseline
    python -m evaluation.retrieval_baseline --dense
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from rag.document_loader import load_documents
from rag.text_splitter import split_documents


DATASET = (
    Path(__file__).resolve().parent
    / "datasets"
    / "golden_dataset_v2.json"
)


def load_cases() -> list[dict]:
    cases = json.loads(DATASET.read_text(encoding="utf-8"))["cases"]
    return [case for case in cases if case.get("relevant_chunk_ids")]


def keyword_scores(texts: list[str], questions: list[str]) -> np.ndarray:
    # Character n-grams avoid the need for Chinese word segmentation.
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 3))
    matrix = vectorizer.fit_transform(texts)
    return (vectorizer.transform(questions) @ matrix.T).toarray()


def dense_scores(chunks: list, questions: list[str]) -> np.ndarray:
    from rag.embedding import embed_documents, embed_query

    vectors = embed_documents(chunks)
    return np.stack([vectors @ embed_query(q) for q in questions])


def recall_at_k(scores, chunk_ids, cases, k: int = 3) -> list[float]:
    recalls = []

    for row, case in zip(scores, cases, strict=True):
        order = np.argsort(-row, kind="stable")[:k]
        found = {chunk_ids[i] for i in order}
        relevant = set(case["relevant_chunk_ids"])
        recalls.append(len(found & relevant) / len(relevant))

    return recalls


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    args = parser.parse_args()

    chunks = split_documents(load_documents())
    chunk_ids = [chunk.metadata["chunk_id"] for chunk in chunks]
    texts = [chunk.page_content for chunk in chunks]
    cases = load_cases()
    questions = [case["question"] for case in cases]

    print(f"Chunks: {len(chunks)} | Characters: {sum(map(len, texts))}")
    methods = {"keyword": keyword_scores(texts, questions)}

    if args.dense:
        methods["dense"] = dense_scores(chunks, questions)

    for name, scores in methods.items():
        recalls = recall_at_k(scores, chunk_ids, cases)
        print(f"{name}: Recall@3 {np.mean(recalls):.2%} ({len(cases)} cases)")

        for case, recall in zip(cases, recalls, strict=True):
            print(f"  {case['case_id']}: {recall:.0%}")


if __name__ == "__main__":
    main()
