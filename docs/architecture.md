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
