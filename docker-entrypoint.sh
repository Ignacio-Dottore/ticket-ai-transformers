#!/bin/bash
set -e

# Start FastAPI in background
echo "Starting FastAPI on port 8001..."
uvicorn src.api.main:app --host 0.0.0.0 --port 8001 &

# Wait for API to be ready
sleep 5

# Start Streamlit
echo "Starting Streamlit on port 8501..."
streamlit run src/ui/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
