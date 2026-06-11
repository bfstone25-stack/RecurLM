#!/usr/bin/env bash
# One-command local startup for the full Titans++ stack.
# Usage: ./scripts/start_local.sh [--no-gpu]
set -euo pipefail

NO_GPU=false
[[ "${1:-}" == "--no-gpu" ]] && NO_GPU=true

echo "▶ Starting Titans++ local stack..."

# 1. Copy .env if not present
if [[ ! -f .env ]]; then
    cp .env.example .env
    echo "  ✓ .env created from .env.example — edit it to set real keys"
fi

# 2. Start infrastructure services (no GPU needed)
docker compose up -d redis minio prometheus grafana jaeger mlflow airflow jenkins registry chromadb
echo "  ✓ Infrastructure services started"

# 3. Start the gateway
if $NO_GPU; then
    echo "  ⚠ --no-gpu: using mock worker (no Ray actor, no CUDA)"
    python3 scripts/mock_worker.py &
else
    docker compose up -d titans-gateway
fi

echo ""
echo "════════════════════════════════════════"
echo "  Titans++ local stack is running"
echo "════════════════════════════════════════"
echo "  API          http://localhost:8000"
echo "  API docs     http://localhost:8000/docs"
echo "  Metrics      http://localhost:8001"
echo "  Grafana      http://localhost:3000    (admin/admin)"
echo "  Prometheus   http://localhost:9090"
echo "  Jaeger       http://localhost:16686"
echo "  MLflow       http://localhost:5001"
echo "  Airflow      http://localhost:8080"
echo "  Jenkins      http://localhost:8090"
echo "  MinIO        http://localhost:9001    (minioadmin/minioadmin)"
echo "  ChromaDB     http://localhost:8002    (RAG vector store)"
echo "════════════════════════════════════════"
