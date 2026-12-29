# Industrial Diagnostic Agent

**工业设备智能诊断平台：锂电池 + 空气压缩机**

An end-to-end AI-assisted equipment diagnosis platform combining
industrial data, machine learning, multi-method anomaly detection,
LLM agents, retrieval-augmented generation and interactive visualization.

Built on two public datasets: NASA Battery Aging (4 cells) and
MetroPT-3 (one metro-train air compressor with reported failures).

## Current Status

| Module | Data and detection | Agent tools and evaluation | REST API and dashboard |
|---|:---:|:---:|:---:|
| Battery | Done | Done | Done |
| Air compressor | Done | Done | Not built; available through the AI chat |

Main entry points: `agent/langgraph_agent.py` (Agent), `api/main.py`
(backend) and `frontend/app.py` (dashboard).

## Project Highlights

| Metric | Result |
|---|---:|
| Equipment types | 2 (battery, air compressor) |
| Registered Agent tools | 13 |
| Reported compressor failures detected (May-Aug test period) | 3/3 |
| Alerts without a failure report: threshold vs Isolation Forest | 5 vs 53 |
| Agent holdout evaluation, after human review | 17/18 runs |
| Automated tests | 358 |
| Independent CI test suite | 185 |
| Docker image disk usage reduction | 68.4% |

These are small-sample results. See [Limitations](#limitations).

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
- **Battery anomaly detection:** SOH rules, Z-Score and Isolation Forest.
- **Compressor leak detection:** rolling load-ratio threshold, chosen
  over Isolation Forest on time-separated data.
- **Agent orchestration:** DeepSeek, LangChain and LangGraph with
  tool calling and multi-turn conversations.
- **RAG:** Multilingual E5 embeddings, FAISS vector retrieval
  and traceable knowledge references.
- **Backend:** FastAPI, Pydantic validation, request identifiers
  and unified error handling.
- **Frontend:** Chinese Streamlit dashboard with interactive
  Plotly visualizations.
- **Concurrency:** one lock per session, so different users do not wait
  for each other; tool failures no longer break a conversation.
- **Engineering:** Docker Compose, uv dependency locking,
  automated testing and GitHub Actions.

## System Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit]
    UI --> API[FastAPI]
    API --> AG[LangGraph Agent]
    AG <--> LLM[DeepSeek LLM]
    AG --> TOOLS[13 Diagnostic Tools]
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

## Compressor Leak Detection

Settings were selected on March-April data. The May-August period was
then scored once.

| Test period | Load threshold | Isolation Forest |
|---|---:|---:|
| Reported failures detected | 3/3 | 3/3 |
| Delay after the reported start | 41-45 min | 55-165 min |
| Alerts without a failure report | 5 | 53 |

The deployed rule raises an alert when the compressor was loaded for at
least 95% of the past hour. The simpler method was more precise, faster
and easier to explain. An alert without a report is not necessarily
false: on 2020-03-29 the compressor ran loaded all day, like a reported
failure, but no report exists.

## Battery SOH: Leakage Check

`mean_current x discharge_time` almost equals capacity, which defines
SOH. A formula without any model therefore beats XGBoost.

| Held-out battery | XGBoost R2 | Without discharge time | Formula only |
|---|---:|---:|---:|
| B0005 | 0.965 | 0.967 | 0.999 |
| B0006 | 0.580 | 0.820 | 0.998 |
| B0007 | 0.954 | 0.962 | 0.998 |
| B0018 | 0.950 | 0.967 | 0.999 |

The deployed model still uses all nine full-discharge features, so its
scores must not be read as early or partial-discharge prediction.
Reproduce with `python -m pipelines.train_soh_model --evaluate-only`.

## Agent Evaluation

### Compressor cases (current version)

20 cases, 3 runs each: questions that do not name a tool, periods with
known failures, unanswerable questions, injected tool failures and
multi-turn dialogue. 14 cases were used for development. The other 6
were run once, after the version was frozen.

| Holdout | Automatic score | After human review |
|---|---:|---:|
| Full Agent | 16/18 | 17/18 |
| Without compressor prompt rules | 16/18 | 17/18 |

- The prompt rules did not improve the holdout total.
- One real failure is open: for "the evening until the next morning" the
  Agent once skipped 00:00-06:00 and missed an alert.
- The first automatic scorer gave a perfect development score. Reading
  every answer showed it was too lenient; stricter scoring gave 36/42.

[Full results and reviewed failures](evaluation/results/compressor_v1.md)

### Battery regression (30 cases)

Repeated after the compressor tools were added, to check that existing
behaviour still works. One run per version. Most questions name the
method to use, so these scores are optimistic.

| Metric | v1.0.0 | Current |
|---|---:|---:|
| Tool task pass rate | 30/30 | 30/30 |
| Macro tool precision | 90.77% | 96.54% |
| Argument checks | 28/28 | 28/28 |
| Numerical checks | 34/34 | 34/34 |
| Traceable citations | 47/47 | 41/41 |
| RAG Recall@3 (7 cases, 16 chunks) | 96.43% | 96.43% |
| Mean latency | 2.85 s | 2.83 s |
| P95 latency | 5.43 s | 5.73 s |

Citation traceability is not semantic faithfulness.

### Is vector retrieval needed here?

Not at the current size. The knowledge base has 22 chunks, about 3,700
characters, and would fit directly in the prompt. Keyword matching also
scored higher on the 7 retrieval cases, with the original question as
the query:

| Method | Recall@3 |
|---|---:|
| Character TF-IDF (keyword) | 100.00% |
| E5 embeddings | 85.71% |

E5 missed one of two relevant chunks in two cases. The questions reuse
terms from the documents, which favours keyword matching, and 7 cases
are too few for a general conclusion. The 96.43% above used search
queries written by the Agent, so it is not directly comparable.

The RAG module is therefore a pipeline prototype. It provides citable
chunk IDs and can take larger manuals later, but this project does not
show a quality gain from embeddings.

```bash
./scripts/run_project.sh python -m evaluation.retrieval_baseline --dense
```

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
| Compressor data (optional) | data/raw/MetroPT3(AirCompressor).csv |
| FAISS index | knowledge/index/battery_knowledge.faiss |
| Knowledge chunks | knowledge/index/chunks.json |
| API configuration | .env |

Generated data, trained models and credentials are not stored
in Git or copied into the Docker image.

A clean clone does not include these resources. Build them as follows.

### Prepare Data and Models

1. Copy `multi_battery_features.csv` and `multi_battery_soh.csv` from
   [ev-battery-health-prediction](https://github.com/YuJieZhang0326/ev-battery-health-prediction/tree/main/data)
   to `data/raw/`.
2. Download [MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
   and extract the CSV to `data/raw/`.
3. Run:

```bash
./scripts/run_project.sh python -m pipelines.load_data
./scripts/run_project.sh python -m pipelines.train_soh_model
./scripts/run_project.sh python -m pipelines.train_anomaly_model
./scripts/run_project.sh python -m pipelines.load_compressor "data/raw/MetroPT3(AirCompressor).csv"
./scripts/run_project.sh python -m pipelines.evaluate_compressor --split test
```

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

Latest verified local result: **358 passed**.

GitHub Actions provides an independent test suite without local
database, model artifacts or LLM credentials.

[Continuous Integration workflow](../../actions)

### Run the Compressor Agent Evaluation

```bash
./scripts/run_project.sh python -m evaluation.compressor_eval --split dev
```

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
├── agent/          # LangGraph agent and system prompt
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
├── examples/       # Learning steps and debugging helpers
└── docs/           # Architecture and development history
```

## Documentation

- [System architecture](docs/architecture.md)
- [Agent workflow](docs/agent_workflow.md)
- [Development history](docs/development_log.md)
- [Compressor plan and detection results](docs/compressor_plan.md)
- [Compressor Agent evaluation](evaluation/results/compressor_v1.md)
- [Golden Dataset V2](evaluation/datasets/golden_dataset_v2.json)

## Limitations

- Compressor results come from one machine, one failure type (air leak)
  and three test failures. They do not show general fault diagnosis.
- The knowledge base is very small, so it cannot show a benefit of
  vector retrieval over keyword search or full-context prompting.
- Small leaks may stay below the 95% alert threshold.
- Only four batteries are available, and full-discharge features almost
  directly encode SOH.
- The dashboard charts cover batteries only; the compressor is available
  through the AI chat.
- Historical laboratory data is not live device telemetry.
- SOH estimation is post-discharge, not future SOH or RUL forecasting.
- B0018 has been used for exploratory model evaluation.
- Anomaly candidates are not confirmed equipment failures.
- The battery evaluation dataset is not an independent final test set.
- Local sessions are not durable production session storage.
- Retrieved knowledge and selected tool results are sent to a remote LLM.
- This prototype is not intended for industrial safety certification.

## Data Credits

- NASA Battery Aging Dataset, NASA Prognostics Center of Excellence.
- MetroPT-3 Dataset: Davari, Veloso, Ribeiro and Gama (2021), UCI Machine
  Learning Repository, https://doi.org/10.24432/C5VW3R, CC BY 4.0.

## Author

YuJie Zhang (张钰杰)

Master of Artificial Intelligence, Monash University.
