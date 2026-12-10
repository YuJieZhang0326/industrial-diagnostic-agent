


---

## Day 6 — RAG Knowledge Base

### Overview

The industrial diagnostic agent integrates Retrieval-Augmented
Generation (RAG) with SQL queries, XGBoost SOH estimation,
multi-method anomaly detection and LangGraph orchestration.

### RAG Architecture

```mermaid
flowchart TD
    A[Markdown Knowledge Documents] --> B[Document Loader]
    B --> C[Header-based Chunking]
    C --> D[Multilingual E5 Embedding]
    D --> E[FAISS IndexFlatIP]
    E --> F[Persistent Vector Store]
    Q[User Query] --> G[Query Embedding]
    G --> H[Top-K Semantic Retrieval]
    F --> H
    H --> I[Knowledge Retrieval Tool]
    I --> J[LangGraph Agent]
    J --> K[Grounded Diagnostic Report]
```

### Knowledge Base

- 3 domain knowledge documents
- 16 semantic knowledge chunks
- 384-dimensional normalized embeddings
- 6144 float32 embedding values
- Source metadata and unique chunk identifiers

### Technology Stack

| Component | Technology |
|---|---|
| Embedding model | intfloat/multilingual-e5-small |
| Embedding framework | Sentence Transformers |
| Local inference | PyTorch / Apple MPS |
| Vector search | FAISS IndexFlatIP |
| Similarity metric | Cosine similarity |
| Vector storage | FAISS binary index |
| Metadata storage | JSON |
| File integrity | SHA-256 |
| Agent orchestration | LangGraph |

### RAG Modules

| Module | Responsibility |
|---|---|
| rag/document_loader.py | Load Markdown documents |
| rag/text_splitter.py | Header-based text chunking |
| rag/embedding.py | Document and query embeddings |
| rag/retriever.py | NumPy exact retrieval |
| rag/vector_store.py | Build and load vector indexes |
| rag/faiss_retriever.py | FAISS Top-K retrieval |
| tools/knowledge.py | Agent knowledge retrieval tool |

### Agent Tool Integration

The agent supports eight business tools:

- query_battery_status
- query_battery_history
- query_battery_ranking
- query_battery_statistics
- query_battery_anomalies
- estimate_battery_soh
- detect_battery_ml_anomalies
- search_battery_knowledge

The LLM can rewrite retrieval queries, select Top-K values,
retrieve relevant knowledge and cite returned chunk IDs.

### Runtime Compatibility

During integration testing on Apple Silicon, importing
the complete tool registry caused a native segmentation fault
during XGBoost inference.

The investigation included:

1. Python faulthandler diagnostics.
2. LangGraph concurrency restriction.
3. Direct sequential business tool execution.
4. Isolated XGBoost versus full-registry A/B testing.
5. OpenMP runtime compatibility testing.

Setting OMP_NUM_THREADS=1 successfully mitigated the
observed crash in direct integration and full Agent tests.

The exact native-library root cause remains unconfirmed.

The project provides a startup script that sets this
environment variable before importing numerical libraries.

### Quick Start

Install project dependencies:

```bash
uv sync
```

Download and cache the embedding model:

```bash
./scripts/run_project.sh python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
```

Build or rebuild the knowledge index:

```bash
./scripts/run_project.sh python -m rag.vector_store
```

Start the LangGraph Agent:

```bash
./scripts/run_project.sh
```

Start the multi-turn memory Agent:

```bash
./scripts/run_project.sh python -m agent.memory_agent
```

Run automated tests:

```bash
./scripts/run_project.sh python -m pytest -q
```

The complete diagnostic workflow also requires the local
battery database, trained ML artifacts and DeepSeek API
configuration described in the earlier project sections.

### Validation

Day 6 added:

- 42 RAG unit tests
- 3 RAG Agent integration tests

All 45 new tests passed in their respective test suites.
The previous 134 regression tests also passed.

Total test cases: 179.

Full regression suite: 179 passed in 2.50 seconds.

### End-to-End Demonstration

Battery B0018 diagnostic example:

| Metric | Result |
|---|---|
| Latest experimental cycle | 132 |
| Actual SOH | 72.2937% |
| Estimated SOH | 74.7442% |
| Signed estimation error | +2.4505 pp |
| Anomaly candidates | 7 |
| Top review cycles | 106, 46, 121 |
| LLM calls | 2 |
| Tool calls | 7 |
| Process exit code | 0 |

### Limitations

- Knowledge summaries are not certified industrial standards.
- Retrieval similarity is not a probability of correctness.
- Anomaly scores are not failure probabilities.
- SOH estimation is post-discharge, not future lifetime prediction.
- B0018 has been used for exploratory model evaluation.
- Citation correctness and retrieval quality require further evaluation.
- Knowledge index rebuilding is required after document updates.
- Retrieved knowledge is sent to the remote LLM during answer generation.
- The OpenMP configuration is a compatibility workaround.
- This project is not an industrial safety certification system.
