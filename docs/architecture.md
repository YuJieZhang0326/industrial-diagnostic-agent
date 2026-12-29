# System Architecture

## Runtime Architecture

```mermaid
flowchart TD
    U[User] --> UI[Streamlit Dashboard]
    UI -->|HTTP| API[FastAPI Backend]

    API --> SM[Session Manager]
    SM --> AG[LangGraph Agent]
    API --> SV[Diagnostic Services]

    AG <-->|Tool calling| LLM[DeepSeek LLM]
    AG --> TR[Tool Registry]

    TR --> DB[SQLite Query Tools]
    TR --> ML[XGBoost SOH Service]
    TR --> AD[Multi-method Anomaly Detection]
    TR --> CP[Compressor Window and Leak Tools]
    TR --> RAG[RAG Knowledge Retrieval]

    SV --> DB
    SV --> ML
    SV --> AD

    DB --> DATA[(SQLite: battery and compressor)]
    CP --> DATA
    ML --> MODEL[Trained XGBoost Model]
    AD --> IF[Isolation Forest Model]

    RAG --> EMB[Multilingual E5 Embedding]
    RAG --> FAISS[(FAISS Index)]
    FAISS --> DOC[Knowledge Chunks]
```

## Evaluation Architecture

```mermaid
flowchart LR
    GD[Golden Dataset] --> RUN[Evaluation Runner]
    RUN --> AG[LangGraph Agent]
    AG --> RAW[Raw Execution Report]
    RAW --> TM[Tool Metrics]
    RAW --> RM[Retrieval Metrics]
    RAW --> NM[Numerical Metrics]
    RAW --> CM[Citation Metrics]
    RAW --> PM[Performance Metrics]
    TM --> REP[Comprehensive Report]
    RM --> REP
    NM --> REP
    CM --> REP
    PM --> REP
```

## Deployment Architecture

```mermaid
flowchart LR
    B[Browser] --> F[Streamlit Container]
    F --> A[FastAPI Container]
    A --> D[(Mounted SQLite Database)]
    A --> M[Mounted ML Artifacts]
    A --> R[Mounted Embedding and FAISS Resources]
    A --> L[Remote DeepSeek API]
```

The application uses local experimental data and local ML inference.
Selected tool results and retrieved knowledge are provided to the
remote LLM during response generation.

This system is a research and engineering prototype,
not an industrial safety certification system.

## Design Decisions

| Decision | Reason |
|---|---|
| LangGraph instead of a hand-written loop | Checkpointed multi-turn state and tool error handling. The earlier loop is kept in `examples/`. |
| One lock per session | A global lock made different users wait for each other. |
| Tool exceptions become tool messages | An unanswered tool call would break later turns of the conversation. |
| Load-ratio threshold instead of Isolation Forest | Same 3/3 failures found, with 5 instead of 53 alerts without a failure report. |
| Separate battery and compressor indexes | Prevents citations from the wrong equipment type. |
| FAISS with a small knowledge base | Pipeline prototype; keyword search scored higher at this size (see README). |

## Module Boundaries

- `llm/langchain_client.py` serves the production Agent.
  `llm/client.py` is the plain OpenAI-compatible client, used only by
  `examples/`.
- `rag/faiss_retriever.py` is the only production retriever.
- `agent/prompts.py` holds the system prompt used by the Agent and the
  evaluation.
- `tools/registry.py` holds the tool schemas and the name-to-function map.
  Tool logic belongs in the other `tools/` modules.
- `examples/` may import production code; production code must not import
  `examples/`.
