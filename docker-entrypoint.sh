#!/bin/bash
set -e

# Generate indexes if they don't exist
if [ ! -f "/app/results/indexes/tickets_dense.index" ]; then
    echo "Generating FAISS indexes (first run)..."
    python -c "
from pathlib import Path
from src.retrieval.hybrid_search import HybridSearch, HybridConfig

# Ensure output directory exists
Path('/app/results/indexes').mkdir(parents=True, exist_ok=True)

# Initialize and build indexes
config = HybridConfig()
search = HybridSearch(config)
search.build_index(
    csv_path='/app/examples/demo_data/tickets_demo.csv',
    output_dir='/app/results/indexes'
)
print('✓ Indexes generated successfully')
"
fi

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
