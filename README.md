# Industrial Diagnostic Agent

**工业电池智能诊断平台**

An end-to-end AI-assisted battery health analysis platform combining
industrial data, machine learning, multi-method anomaly detection,
LLM agents, retrieval-augmented generation and interactive visualization.

Built using the NASA Battery Aging Dataset.

## Project Highlights

| Metric | Result |
|---|---:|
| Historical discharge records | 636 |
| Batteries | 4 |
| Registered Agent tools | 8 |
| REST API paths | 9 |
| Dashboard modules | 6 |
| Automated tests | 295 |
| Independent CI test suite | 122 |
| Agent evaluation cases | 30 |
| Docker image disk usage reduction | 68.4% |

## Platform Demonstration

### Battery Health Overview

![Battery Health Overview](docs/screenshots/01_health_overview.png)

### AI-assisted Diagnostic Report

![AI-assisted Diagnostic Report](docs/screenshots/05_ai_diagnosis.png)

[View all six dashboard modules](docs/screenshots/README.md)

## Core Features

- **Industrial database:** SQLite-based battery status, history,
  ranking, statistics and SOH fluctuation queries.
- **Machine learning:** XGBoost post-discharge SOH estimation.
- **Anomaly detection:** SOH rules, Z-Score and Isolation Forest.
- **Agent orchestration:** DeepSeek, LangChain and LangGraph with
  tool calling and multi-turn conversations.
- **RAG:** Multilingual E5 embeddings, FAISS vector retrieval
  and traceable knowledge references.
- **Backend:** FastAPI, Pydantic validation, request identifiers
  and unified error handling.
- **Frontend:** Chinese Streamlit dashboard with interactive
  Plotly visualizations.
- **Engineering:** Docker Compose, uv dependency locking,
  automated testing and GitHub Actions.

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit]
    UI --> API[FastAPI]
    API --> AG[LangGraph Agent]
    AG <--> LLM[DeepSeek LLM]
    AG --> TOOLS[8 Diagnostic Tools]
    TOOLS --> DB[(SQLite)]
    TOOLS --> ML[XGBoost]
    TOOLS --> AD[Anomaly Detection]
    TOOLS --> RAG[Embedding and FAISS]
    API --> DATA[Direct Diagnostic Services]
    DATA --> DB
    DATA --> ML
    DATA --> AD
```

See [detailed system architecture](docs/architecture.md).

## Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.12, SQL |
| Data | Pandas, NumPy, SQLite |
| Machine learning | XGBoost, Scikit-learn, Joblib |
| Agent | DeepSeek, LangChain, LangGraph |
| Retrieval | Sentence Transformers, FAISS |
| Backend | FastAPI, Pydantic, HTTPX |
| Frontend | Streamlit, Plotly |
| Testing | Pytest, Streamlit AppTest |
| Deployment | Docker, Docker Compose, uv |
| CI | GitHub Actions |

## Example Diagnostic Results

Battery B0018, latest historical experimental record:

| Metric | Result |
|---|---:|
| Experimental cycle | 132 |
| Actual SOH | 72.2937% |
| Estimated SOH | 74.7442% |
| Signed estimation error | +2.4505 pp |
| Anomaly candidates | 7 |

These are historical experimental results, not real-time device
monitoring. Anomaly candidates are not confirmed failures.

## Agent Evaluation

The expanded V2 development evaluation contains 30 cases
and covers all eight registered tools.

| Metric | Result |
|---|---:|
| Completion rate | 100% (30/30) |
| Tool task pass rate | 100% |
| Macro tool precision | 90.77% |
| Macro tool recall | 100% |
| Argument checks | 28/28 |
| RAG Hit Rate@3 | 100% |
| RAG Recall@3 | 96.43% |
| RAG MRR@3 | 0.9286 |
| Numerical checks | 34/34 |
| Traceable citations | 47/47 |
| Mean latency | 2.85 s |
| P95 latency | 5.43 s |

Retrieval relevance is annotated for seven cases.
Numerical scoring covers 34 annotated checks in 18 cases.
Citation traceability is not semantic faithfulness.
Results are from a single development evaluation run.

## Docker Optimization

Linux uses CPU-only PyTorch while macOS retains native MPS support.

| Metric | Original | Optimized |
|---|---:|---:|
| Image disk usage | 10.5 GB | 3.32 GB |
| Content size | 3.61 GB | 906 MB |

All Docker smoke checks passed after the optimization.

## Getting Started

### Prerequisites

- Python 3.12 and uv.
- Docker Desktop with Docker Compose for container deployment.
- DeepSeek API configuration in a local .env file for live Agent calls.

Install dependencies:

```bash
uv sync --locked
```

### Required Local Resources

The full diagnostic platform requires the following local resources:

| Resource | Path |
|---|---|
| Battery database | data/processed/battery.db |
| SOH model | artifacts/xgboost_soh_model.joblib |
| Anomaly model | artifacts/isolation_forest_model.joblib |
| Embedding model | artifacts/embedding_model/ |
| FAISS index | knowledge/index/battery_knowledge.faiss |
| Knowledge chunks | knowledge/index/chunks.json |
| API configuration | .env |

Generated data, trained models and credentials are not stored
in Git or copied into the Docker image.

Prepare the database and trusted model artifacts separately
using the project data-processing pipelines and original training resources.
A clean repository clone alone does not provide all runtime resources.

### Prepare RAG Resources

Download and cache the compatible embedding model:

```bash
./scripts/run_project.sh python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('intfloat/multilingual-e5-small')"
```

Build the knowledge index and export the standalone embedding model:

```bash
./scripts/run_project.sh python -m rag.vector_store
./scripts/run_project.sh python -m scripts.prepare_embedding_model
```

### Run with Docker Compose

After preparing all required resources:

```bash
docker compose build backend
docker compose up -d
docker compose ps
```

| Service | URL |
|---|---|
| Dashboard | http://127.0.0.1:8501 |
| Backend | http://127.0.0.1:8000 |
| API documentation | http://127.0.0.1:8000/docs |

Run the deployment smoke test:

```bash
./scripts/docker_smoke_test.sh
```

### Run Tests

With the required local test resources:

```bash
./scripts/run_project.sh python -m pytest tests/ -q
```

Latest verified local result: **295 passed**.

GitHub Actions provides an independent test suite without local
database, model artifacts or LLM credentials.

[Continuous Integration workflow](../../actions)

### Run the V2 Agent Evaluation

Requires the complete runtime resources and DeepSeek API access.

```bash
./scripts/run_project.sh python -m evaluation.runner --dataset evaluation/datasets/golden_dataset_v2.json
```

Score an existing raw report without additional LLM calls:

```bash
./scripts/run_project.sh python -m evaluation.report --report PATH_TO_RAW_REPORT --dataset evaluation/datasets/golden_dataset_v2.json --k 3
```

## Project Structure

```text
industrial-diagnostic-agent/
├── agent/          # Agent orchestration and memory
├── api/            # FastAPI routes and sessions
├── database/       # Database schema and connections
├── repositories/   # Data access
├── services/       # ML and diagnostic services
├── tools/          # Agent tool registry
├── pipelines/      # Data and anomaly pipelines
├── rag/            # Knowledge retrieval
├── knowledge/      # Knowledge documents
├── evaluation/     # Agent evaluation
├── frontend/       # Streamlit dashboard
├── tests/          # Automated tests
├── scripts/        # Runtime and deployment scripts
└── docs/           # Architecture and development history
```

## Documentation

- [System architecture](docs/architecture.md)
- [Agent workflow](docs/agent_workflow.md)
- [Development history](docs/development_log.md)
- [Golden Dataset V2](evaluation/datasets/golden_dataset_v2.json)

## Limitations

- Historical laboratory data is not live device telemetry.
- SOH estimation is post-discharge, not future SOH or RUL forecasting.
- B0018 has been used for exploratory model evaluation.
- Anomaly candidates are not confirmed equipment failures.
- The evaluation dataset is not an independent final test set.
- Local sessions are not durable production session storage.
- Retrieved knowledge and selected tool results are sent to a remote LLM.
- This prototype is not intended for industrial safety certification.

## Author

YuJie Zhang (张钰杰)

Master of Artificial Intelligence, Monash University.
