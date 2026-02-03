#!/bin/bash
set -e

echo "TicketAI Container Starting..."

# Note: Indexes are pre-built and copied to /app/results/
# If they don't exist, the API will fail to load RAG but will still work for ML-only triage

# Start FastAPI in background
echo "Starting FastAPI on port 8001..."
uvicorn src.api.main:app --host 0.0.0.0 --port 8001 &

# Wait for API to be ready (health check with timeout)
echo "Waiting for FastAPI to be ready..."
for i in {1..30}; do
  if curl -s http://localhost:8001/health > /dev/null 2>&1; then
    echo "✓ FastAPI is ready!"
    break
  fi
  echo "  Waiting for API... ($i/30)"
  sleep 2
done

# Start Streamlit (port 7860 for HF Spaces compatibility)
echo "Starting Streamlit on port 7860..."
streamlit run src/ui/app.py --server.port 7860 --server.address 0.0.0.0 --server.headless true
