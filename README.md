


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


---

## Day 7 — Agent Evaluation

### Overview

The project includes an evaluation framework for measuring
Agent tool selection, argument correctness, retrieval quality,
numerical accuracy, citation traceability and performance.

The framework separates workflow execution success from
answer correctness and semantic faithfulness.

### Evaluation Architecture

```mermaid
flowchart TD
    A[Golden Dataset] --> B[Pydantic Validation]
    B --> C[Evaluation Runner]
    C --> D[DeepSeek and LangGraph]
    D --> E[Raw Execution Report]
    E --> F[Tool Metrics]
    E --> G[Retrieval Metrics]
    E --> H[Numerical Metrics]
    E --> I[Citation Metrics]
    E --> J[Performance Metrics]
    F --> K[Report Generator]
    G --> K
    H --> K
    I --> K
    J --> K
    L[Manual Faithfulness Review] --> K
    K --> M[JSON and Markdown Reports]
```

### Evaluation Modules

| Module | Responsibility |
|---|---|
| evaluation/dataset_loader.py | Dataset schema and reference validation |
| evaluation/runner.py | Real Agent execution and trace collection |
| evaluation/metrics.py | Tool selection and argument evaluation |
| evaluation/retrieval_metrics.py | Hit Rate, Recall and MRR |
| evaluation/numerical_metrics.py | Context-aware numerical extraction |
| evaluation/citation_metrics.py | Citation traceability |
| evaluation/performance_metrics.py | Latency and execution statistics |
| evaluation/report.py | Comprehensive report generation |

### Golden Dataset

Version 1.0.0 contains six development evaluation cases:

- SQL database queries
- XGBoost SOH estimation
- Multi-method anomaly detection
- RAG knowledge retrieval
- Combined industrial diagnosis
- General conversation without tool calls

The dataset defines expected tools, argument constraints,
reference numbers, numerical tolerances, relevant chunk IDs
and citation requirements.

### Evaluation Results

Baseline development evaluation, December 14, 2026.

| Metric | Result | Coverage |
|---|---|---|
| Completion rate | 100% | 6/6 cases |
| Tool task pass rate | 100% | 6/6 cases |
| Macro tool recall | 100% | 5 applicable cases |
| Macro tool precision | 100% | 5 applicable cases |
| Argument accuracy | 100% | 6/6 checks |
| Hit Rate@3 | 100% | 1 annotated case |
| Recall@3 | 100% | 2/2 relevant chunks |
| MRR@3 | 1.0000 | 1 annotated case |
| Numerical accuracy | 100% | 8/8 checks |
| Citation precision | 100% | 10/10 citations |
| Citation coverage | 100% | 2/2 required cases |
| Citation task pass rate | 100% | 2/2 cases |
| Tool execution success rate | 100% | 8/8 calls |

### Performance Results

| Metric | Result |
|---|---|
| Mean latency | 3.7672 s |
| P50 latency | 3.2729 s |
| P95 latency | 6.5180 s |
| Minimum latency | 1.8040 s |
| Maximum latency | 6.5180 s |
| Total case execution time | 22.6030 s |
| Total LLM calls | 11 |
| Total tool calls | 8 |
| Average LLM calls | 1.8333 |
| Average tool calls | 1.3333 |

The slowest case was EVAL_004, the RAG knowledge query.

### Manual Faithfulness Review

- EVAL_004: PASS. Core technical conclusions agree
  with retrieved evidence.
- EVAL_005: PASS_WITH_CAVEATS. Core numerical conclusions
  and diagnostic limitations are correct, but the SOH
  anomaly rule should explicitly use absolute changes.
  Not all individual tool-output claims were independently checked.

### Evaluator Validation

The initial numerical evaluator scored seven out of eight
checks correctly.

Manual inspection identified a scoring-rule limitation:
the evaluator did not recognize the Chinese expression
for percentage points without a preceding quantifier.

The extraction rules were improved without changing
the original Agent answers, reference values or tolerances.

After the correction, eight out of eight checks passed.
Positive and negative test cases were added to validate
the revised scoring logic.

### Usage

Validate the evaluation dataset:

```bash
./scripts/run_project.sh python -m evaluation.dataset_loader
```

Run a single evaluation case:

```bash
./scripts/run_project.sh python -m evaluation.runner --case EVAL_001
```

Run the complete evaluation dataset:

```bash
./scripts/run_project.sh python -m evaluation.runner
```

Generate an evaluation report from a saved raw report:

```bash
./scripts/run_project.sh python -m evaluation.report \
  --report evaluation/reports/raw_run_TIMESTAMP.json \
  --k 3
```

Replace TIMESTAMP with the actual generated report filename.

Running the evaluation runner requires DeepSeek API access.
Scoring existing reports does not require additional API calls.

Generated reports are local evaluation artifacts.

### Automated Testing

Day 7 added 41 evaluation tests covering:

- Dataset schema validation
- Execution trace extraction
- Missing tools and incorrect arguments
- Retrieval ranking metrics
- Numerical extraction and signed errors
- Missing and unsupported citations
- Latency statistics
- Comprehensive report generation

All 41 evaluation tests passed in the dedicated test suite.

The project now contains 220 automated test cases.

Full regression suite: 220 passed in 2.63 seconds.

### Limitations

- The six cases form a small development evaluation dataset.
- Only one case has retrieval relevance annotations.
- Numerical scoring uses rule-based extraction.
- Scoring rules were refined using the development run.
- Citation traceability does not prove semantic faithfulness.
- Manual review is not an automated faithfulness score.
- Single-run latency does not establish long-term stability.
- P95 uses the nearest-rank method.
- LLM call counts do not measure token consumption.
- Evaluation results do not constitute industrial safety certification.
