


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


---

## Day 8 — FastAPI Backend

### Overview

The project exposes its industrial battery diagnostic
capabilities through a FastAPI HTTP service.

The backend integrates database queries, machine learning,
LangGraph orchestration, RAG retrieval and multi-turn
conversation management.

The API documentation uses Chinese descriptions while
maintaining English identifiers and endpoint paths.

### Backend Architecture

```mermaid
flowchart TD
    A[Client / Swagger / Streamlit] --> B[Request Logging Middleware]
    B --> C[FastAPI Application]
    C --> D[System Routes]
    C --> E[Battery Routes]
    C --> F[Agent Routes]
    C --> G[Session Routes]
    C --> H[Global Exception Handlers]
    E --> I[SQLite and ML Services]
    F --> J[LangGraph Agent]
    G --> K[Session Manager]
    K --> L[InMemorySaver]
    K --> J
    J --> M[DeepSeek]
    J --> N[Business Tools]
    N --> I
    N --> O[RAG and FAISS]
```

### Backend Modules

| Module | Responsibility |
|---|---|
| api/main.py | Application configuration and route registration |
| api/schemas.py | Pydantic request and response models |
| api/battery_routes.py | Database and machine learning endpoints |
| api/agent_routes.py | Stateless AI diagnostic endpoint |
| api/session_manager.py | Conversation state and session management |
| api/session_routes.py | Multi-turn conversation endpoints |
| api/error_handlers.py | Unified Chinese error responses |
| api/middleware.py | Request tracing and latency logging |

### REST API Endpoints

| Method | Endpoint | Function |
|---|---|---|
| GET | / | System information |
| GET | /health | Web service health check |
| GET | /api/batteries/{battery_id}/status | Latest battery status |
| GET | /api/batteries/{battery_id}/history | Historical cycle records |
| GET | /api/batteries/{battery_id}/soh | XGBoost SOH estimation |
| GET | /api/batteries/{battery_id}/anomalies | Multi-method anomaly screening |
| POST | /api/agent/chat | Stateless AI diagnosis |
| POST | /api/agent/sessions | Create a conversation session |
| POST | /api/agent/sessions/{session_id}/chat | Multi-turn AI diagnosis |

### Start the Backend

```bash
./scripts/run_project.sh python -m uvicorn api.main:app \
  --host 127.0.0.1 \
  --port 8000 \
  --no-access-log
```

Local service addresses:

- Swagger UI: http://127.0.0.1:8000/docs
- ReDoc: http://127.0.0.1:8000/redoc
- OpenAPI schema: http://127.0.0.1:8000/openapi.json
- Health check: http://127.0.0.1:8000/health

### API Examples

Query the latest battery status:

```bash
curl http://127.0.0.1:8000/api/batteries/B0018/status
```

Estimate battery SOH:

```bash
curl http://127.0.0.1:8000/api/batteries/B0018/soh
```

Send an AI diagnostic question:

```bash
curl -X POST http://127.0.0.1:8000/api/agent/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"请分析B0018电池的健康状态"}'
```

Create a conversation session:

```bash
curl -X POST http://127.0.0.1:8000/api/agent/sessions
```

Send a question using the returned session ID:

```bash
curl -X POST \
  http://127.0.0.1:8000/api/agent/sessions/SESSION_ID/chat \
  -H "Content-Type: application/json" \
  -d '{"question":"查询B0018电池的实际SOH"}'
```

Replace SESSION_ID with the actual returned session ID.

Agent endpoints require DeepSeek API access.
Direct battery endpoints do not call the LLM.

### Session Management

The session manager generates UUID-based session IDs and
uses LangGraph InMemorySaver to retain conversation history.

Each session maps to an independent LangGraph thread ID.

Multi-turn conversation was verified through real Agent
requests, including follow-up questions without explicitly
repeating the battery identifier.

Cross-session context isolation was verified using a real
LangGraph checkpointer with deterministic simulated model
responses.

A process-wide lock serializes stateful Agent requests.

### Request Validation and Error Handling

Agent questions are limited to 1-2000 characters after
whitespace trimming.

Unknown request fields and incorrect data types are rejected.

| HTTP Status | Meaning |
|---|---|
| 200 | Successful request |
| 201 | Session created |
| 404 | Resource not found |
| 405 | Method not allowed |
| 422 | Request validation failed |
| 500 | Internal processing error |

Validation errors use a custom Chinese response structure.

Internal error details are not exposed in HTTP responses.

OpenAPI documentation describes the custom validation
response structure.

### Request Observability

The ASGI middleware generates a unique request ID for
each HTTP request.

Logs include:

- Request ID
- HTTP method
- Route template
- Response status
- Processing duration
- Unhandled exception indicator

The response includes an X-Request-ID header for tracing.

Unhandled internal errors retain the same request ID
in the response and exception log.

### Backend Verification Results

Development verification, December 15, 2026.

| Metric | Result |
|---|---|
| Registered API paths | 9 |
| Live HTTP verification | 12/12 passed |
| Unique request IDs in live verification | 12/12 |
| Integrated error and middleware checks | 9/9 passed |
| Updated OpenAPI validation responses | 6 |
| API automated tests | 36/36 passed |
| API test execution time | 2.46 seconds |

Verified B0018 business results:

| Metric | Result |
|---|---|
| Latest experimental cycle | 132 |
| Actual SOH | 72.2937% |
| Estimated SOH | 74.7442% |
| Signed estimation error | +2.4505 percentage points |
| Anomaly candidates | 7 |
| Evaluated differential cycles | 131 |

A real single-turn Agent API request completed in
1.3884 seconds, with two LLM calls and one business
tool call.

This is an individual development observation, not a
production latency benchmark.

### Automated Testing

Day 8 added 36 API tests covering:

- System endpoints
- Database and machine learning endpoints
- Request parameter validation
- Agent response serialization
- Session creation and invalid session handling
- Conversation memory and context isolation
- Request ID generation
- Exception response handling
- Swagger and OpenAPI documentation

All 36 API tests passed in the dedicated test suite.

The project now contains 256 automated test cases.

Run the API test suite:

```bash
./scripts/run_project.sh python -m pytest tests/test_api.py -v
```

The API tests use real local database and model artifacts,
but simulated LLM responses to avoid external API costs.

### Limitations

- The backend is intended for local development and demonstration.
- No user authentication or authorization is implemented.
- Session history is stored in memory and lost after restart.
- Session expiration and history size limits are not implemented.
- Multiple server processes do not share in-memory sessions.
- Stateful Agent requests are serialized using a global lock.
- Concurrent mixed-workload performance has not been established.
- Health checks do not verify every downstream dependency.
- Full logging redaction and log rotation are not implemented.
- Some business endpoints return tool dictionaries rather than
  dedicated response schemas.
- Local data and trained model artifacts are required.
- Existing NumPy and Joblib deprecation warnings remain.
- Diagnostic results are not industrial safety certification.

## Day 9 — Streamlit Frontend

Implemented a Chinese-language interactive industrial battery
diagnostic platform using Streamlit and Plotly.

### Frontend Features

- Battery health dashboard with SOH gauge and experimental metrics.
- Cross-battery SOH comparison.
- Interactive historical SOH and discharge capacity trends.
- XGBoost post-discharge SOH estimation visualization.
- Signed and absolute estimation error analysis.
- Multi-method anomaly detection comparison.
- Anomaly agreement distribution and review candidate tables.
- Multi-turn AI diagnostic chat powered by LangGraph.
- Markdown diagnostic reports with RAG knowledge citations.
- LLM call counts, tool call counts and execution latency.
- Backend connectivity checks and runtime dependency information.
- Chinese error messages and session reset controls.

### Architecture

```mermaid
flowchart TD
    U[User] --> F[Streamlit Frontend]
    F --> C[HTTPX API Client]
    C --> A[FastAPI Backend]
    A --> SQL[SQLite Database]
    A --> ML[XGBoost and Isolation Forest]
    A --> G[LangGraph Agent]
    G --> SQL
    G --> ML
    G --> R[FAISS Knowledge Retrieval]
    G --> L[DeepSeek LLM]
```

### Directory Structure

```text
frontend/
    __init__.py
    app.py
    api_client.py
    dashboard.py
    history.py
    model_estimation.py
    anomalies.py
    chat.py
    system_status.py

.streamlit/
    config.toml

tests/
    test_frontend.py
    test_frontend_api.py
```

### Running the Application

Start the FastAPI backend in one terminal:

```bash
./scripts/run_project.sh python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the Streamlit frontend in another terminal:

```bash
./scripts/run_project.sh python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Local service addresses:

- Frontend: http://127.0.0.1:8501
- Backend: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

The frontend communicates with the backend through HTTP APIs
instead of directly accessing databases or machine learning models.

### Example: Battery B0018

| Metric | Result |
|---|---:|
| Latest experimental cycle | 132 |
| Actual SOH | 72.2937% |
| XGBoost estimated SOH | 74.7442% |
| Signed estimation error | +2.4505 pp |
| Evaluated anomaly cycles | 131 |
| Anomaly candidates | 7 |
| Three-method agreement | 4 |

### Automated Testing

Day 9 added:

- 18 frontend API client tests.
- 10 Streamlit application tests.

The API tests use mocked HTTP transport to validate requests,
timeouts, response formats and error handling.

Streamlit AppTest verifies dashboard rendering, navigation,
battery selection, historical trends, model estimation,
anomaly detection, session reuse and session resets.

Full regression test result:

```text
284 passed, 3603 warnings in 4.50s
```

### Limitations

- The application is designed for local development and demonstration.
- Historical visualization is limited to the latest 100 records.
- Anomaly detail responses are limited to 10 records.
- Conversation sessions are stored in backend memory.
- Session reset does not delete previous backend sessions.
- Chat responses are returned as complete responses, not token streams.
- AI requests require remote DeepSeek API access.
- Backend health checks do not verify every dependency.
- Mocked frontend tests do not measure model or LLM correctness.
- Existing NumPy and Joblib deprecation warnings remain.
- Historical experimental analysis is not real-time monitoring.
- Diagnostic results do not constitute industrial safety certification.

## Day 10 — Docker Deployment

Containerized the industrial diagnostic platform using
Docker and Docker Compose.

### Deployment Architecture

```mermaid
flowchart TD
    U[Local Browser] --> F[Streamlit Container]
    F --> B[FastAPI Container]
    B --> S[SQLite Database]
    B --> M[Machine Learning Artifacts]
    B --> E[Local Embedding Model]
    B --> R[FAISS Knowledge Index]
    B --> L[Remote DeepSeek API]
```

### Deployment Features

- Shared Python 3.12 Linux container image.
- Locked Python dependencies installed using uv.
- Separate frontend and backend containers.
- Internal Docker service communication.
- Backend health checks and startup dependencies.
- Read-only database and model artifact mounts.
- Runtime API credential injection.
- Configurable internal and public API URLs.
- Localhost-only published service ports.
- Automated deployment smoke testing.

### Required Local Resources

The following resources must be prepared before deployment:

- data/processed/battery.db
- artifacts/xgboost_soh_model.joblib
- artifacts/isolation_forest_model.joblib
- artifacts/embedding_model/
- knowledge/index/battery_knowledge.faiss
- knowledge/index/chunks.json
- .env containing the required API configuration

Generated data, models, knowledge indexes and credentials
are not included in the Docker image.

Prepare or transfer the required resources separately.
Loading serialized machine learning artifacts requires
trusted artifact sources.

### Embedding Model Portability

Hugging Face model loading initially failed inside the Linux
container because cached model weights referenced a shared
blob directory outside the mounted repository cache.

The issue was resolved by exporting the cached embedding
model as a standalone directory containing regular files
instead of symbolic links.

Export the existing compatible local model:

```bash
./scripts/run_project.sh python -m scripts.prepare_embedding_model
```

The exported directory is excluded from Git and Docker
build contexts.

The container loads the standalone model using the
DIAGNOSTIC_EMBEDDING_MODEL_PATH environment variable.

The original logical embedding model identifier remains
unchanged. Use weights compatible with the existing FAISS
index and rebuild the index if the embedding model changes.

### Running with Docker Compose

First build the shared application image:

```bash
docker compose build backend
```

Start both services:

```bash
docker compose up -d
```

Check container status:

```bash
docker compose ps
```

Access the services:

- Frontend: http://127.0.0.1:8501
- Backend: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs

Stop and remove the containers:

```bash
docker compose down
```

Host-side data and model artifacts are retained.

### Deployment Validation

Tested on Apple Silicon macOS using:

| Component | Version or Environment |
|---|---|
| Docker Engine | 29.10.2 |
| Docker Compose | v5.8.1 |
| Container OS | Linux |
| Container architecture | aarch64 |
| Container Python | 3.12.16 |
| PyTorch | 2.15.0 |
| XGBoost | 3.3.0 |
| FAISS | 1.16.1 |
| Embedding inference device | CPU |

Cross-platform validation for battery B0018:

| Metric | macOS | Linux Container |
|---|---:|---:|
| Actual SOH | 72.2937% | 72.2937% |
| Estimated SOH | 74.7442% | 74.7442% |
| Anomaly candidates | 7 | 7 |

### Automated Deployment Smoke Test

```bash
./scripts/docker_smoke_test.sh
```

Verified:

- Published HTTP endpoints.
- Internal container networking.
- Database and historical record queries.
- XGBoost inference.
- Multi-method anomaly detection.
- API error handling.
- Local embedding model and RAG retrieval.
- Selected image file exclusion checks.

The deployment smoke test does not require remote LLM calls.

### Regression Testing

```bash
./scripts/run_project.sh python -m pytest tests/ -q --tb=short
```

The project contains 284 automated pytest test cases.

### Limitations

- Deployment has been tested on Linux ARM64.
- The initial application image occupies approximately
  10.5 GB of disk space.
- CPU inference is used for embedding inside the container.
- The smoke test is not a complete in-container regression suite.
- A fresh deployment requires data and model preparation.
- The base Python image tag and system packages are not
  fully pinned by digest or version.
- Conversation sessions remain in memory.
- Production authentication, TLS and privilege hardening
  have not been implemented.
- Diagnostic results do not constitute industrial
  safety certification.

## Day 11 — CI, Docker Optimization and Expanded Evaluation

### Continuous Integration

- GitHub Actions with Ubuntu, Python 3.12 and uv.
- Locked dependency installation.
- 122 independent test cases configured for CI.
- No local model artifacts or LLM API keys required.
- Push, pull request and manual workflow triggers.

### Docker Image Optimization

Platform-specific PyTorch dependency configuration preserves
macOS MPS support and uses CPU-only PyTorch on Linux.

| Metric | Before | After |
|---|---:|---:|
| Image disk usage | 10.5 GB | 3.32 GB |
| Content size | 3.61 GB | 906 MB |

Image disk usage decreased by approximately 68.4%.
All Docker smoke tests passed.

### Golden Dataset V2

- Preserved the original six-case development dataset.
- Expanded evaluation to 30 cases across six categories.
- Covered all eight registered Agent tools.
- Seven retrieval-annotated cases.
- Added dataset version selection and validation.
- Added 11 dataset-version regression tests.

### Evaluation Results

Source run: raw_run_20261218T074035_174690Z.json

| Metric | Result |
|---|---:|
| Completed cases | 30/30 |
| Tool task pass rate | 100% |
| Tool precision | 90.77% |
| Tool recall | 100% |
| Argument checks | 28/28 |
| Hit Rate@3 | 100% |
| Recall@3 | 96.43% |
| MRR@3 | 0.9286 |
| Numerical checks | 34/34 |
| Traceable citations | 47/47 |
| Mean latency | 2.8535 s |
| P95 latency | 5.4278 s |
| LLM calls | 56 |
| Tool calls | 48 |

### Failure Mode Analysis

Six cases contained additional tool selections, while all
required tools were called successfully.

EVAL_019 decomposed its question into two retrieval calls.
Per-call recall averaged 75%, while their combined results
covered all annotated relevant chunks.

Original evaluation results were preserved.

### Assisted Manual Review

Five sampled cases met their core expected requirements:
EVAL_010, EVAL_011, EVAL_019, EVAL_027 and EVAL_030.

This limited review does not establish comprehensive semantic
faithfulness.

### Testing

Total automated test cases: 295.

### Limitations

- V2 is not an independent final test set.
- Numerical checks cover annotated fields only.
- Citation traceability does not establish semantic faithfulness.
- Additional tool selections may increase execution cost.
- Per-call retrieval scoring may penalize decomposed queries.
- Latency measurements are based on a single run.
- Results do not constitute industrial safety certification.
