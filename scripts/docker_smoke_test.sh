#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "===== DOCKER SMOKE TEST ====="

# Check container status
docker compose ps

# Check published HTTP ports
curl --noproxy '*' -fsS --max-time 10 \
    http://127.0.0.1:8000/health > /dev/null

curl --noproxy '*' -fsS --max-time 10 \
    http://127.0.0.1:8501/ > /dev/null

echo "Published HTTP endpoints: PASSED"

# Check internal network and diagnostic services
docker compose exec -T frontend python - <<'PY'
from frontend.api_client import (
    BASE_URL,
    get_health,
    get_battery_status,
    get_battery_history,
    get_soh_estimate,
    get_battery_anomalies,
    APIError
)

assert BASE_URL == "http://backend:8000"
assert get_health()["status"] == "ok"

print("Internal network: PASSED")

status = get_battery_status("B0018")

assert status["cycle"] == 132
assert abs(status["soh"] - 72.2937) < 0.05

print("Database query: PASSED")

history = get_battery_history("B0018", limit=5)

assert len(history["records"]) == 5

print("History query: PASSED")

estimate = get_soh_estimate("B0018")

assert abs(estimate["predicted_soh"] - 74.7442) < 0.05

print("XGBoost inference: PASSED")

anomalies = get_battery_anomalies("B0018", limit=3)

assert anomalies["total_anomaly_candidates"] == 7

assert [
    record["cycle"]
    for record in anomalies["records"]
] == [106, 46, 121]

print("Multi-method anomaly detection: PASSED")

try:
    get_battery_status("B9999")

except APIError as exc:
    assert "404" in str(exc)

else:
    raise AssertionError("Unknown battery accepted")

print("API error handling: PASSED")
PY

# Check local embedding and knowledge retrieval
docker compose exec -T backend python - <<'PY'
from rag.embedding import load_embedding_model
from tools.knowledge import search_battery_knowledge

model = load_embedding_model()

assert model.get_embedding_dimension() == 384

result = search_battery_knowledge(
    query="Isolation Forest 的异常评分是故障概率吗？",
    top_k=3
)

assert result["returned_results"] == 3

assert any(
    item["chunk_id"] == "anomaly_detection.md:6"
    for item in result["results"]
)

print("Embedding model:", model.device)
print("RAG retrieval: PASSED")
PY

# Check image without host mounts or runtime secrets
docker run --rm -i industrial-diagnostic-agent:day10 python - <<'PY'
from pathlib import Path

excluded_paths = [
    "/app/.env",
    "/app/.git",
    "/app/.streamlit/secrets.toml",
    "/app/data/processed/battery.db",
    "/app/artifacts/xgboost_soh_model.joblib",
    "/app/artifacts/isolation_forest_model.joblib",
    "/app/knowledge/index/battery_knowledge.faiss"
]

for path in excluded_paths:

    assert not Path(path).exists(), f"Unexpected file: {path}"

print("Image exclusion checks: PASSED")
PY

echo "===== DOCKER SMOKE TEST PASSED ====="
