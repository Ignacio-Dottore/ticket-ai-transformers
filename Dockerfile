# TicketAI Docker Image
# Multi-stage build for smaller image size

FROM python:3.10-slim as builder

WORKDIR /app

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for caching
COPY requirements.txt .
RUN pip install --no-cache-dir --user --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt
RUN pip install --no-cache-dir --user fastapi uvicorn streamlit

# Final stage
FROM python:3.10-slim

# Create non-root user
RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --shell /bin/bash --create-home appuser

WORKDIR /app

# Install runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder to user's local directory
COPY --from=builder /root/.local /home/appuser/.local
RUN chown -R appuser:appgroup /home/appuser/.local
ENV PATH=/home/appuser/.local/bin:$PATH

# Copy application code
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup config/ ./config/
COPY --chown=appuser:appgroup examples/ ./examples/
COPY --chown=appuser:appgroup scripts/ ./scripts/
# Note: models/ is not copied - sentence-transformers downloads from HF Hub automatically

# Copy demo results as default /app/results (can be overridden by a volume mount)
COPY --chown=appuser:appgroup examples/demo_results/ /app/results/

# Copy startup script
COPY --chown=appuser:appgroup docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

# Generate FAISS indexes for demo tickets during build (as root, before switching user)
RUN mkdir -p /app/results/indexes && \
    PYTHONPATH=/home/appuser/.local/lib/python3.10/site-packages:/app \
    python3 <<'EOF'
import sys
from pathlib import Path
sys.path.insert(0, '/app')

from src.retrieval.vector_index import VectorIndex, IndexConfig
from src.retrieval.sparse_index import SparseIndex, BM25Config
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer

print("Building FAISS indexes for demo tickets...")
df = pd.read_csv('examples/demo_data/tickets_demo.csv')
df['text'] = df['summary'].fillna('') + ' ' + df['description'].fillna('')

print("Loading BGE-M3 model...")
model = SentenceTransformer('BAAI/bge-m3')
embeddings = model.encode(df['text'].tolist())

print("Building dense index...")
dense_index = VectorIndex(dimension=1024, config=IndexConfig(index_type='flat', metric='ip'))
dense_index.build(np.array(embeddings), df, 'tickets')
dense_index.save('results/indexes/tickets_dense.index', 'results/indexes/tickets_dense_metadata.parquet', 'results/indexes/tickets_dense_config.json')

print("Building sparse index...")
sparse_index = SparseIndex(BM25Config())
sparse_index.build(df['text'].tolist(), df, 'tickets')
sparse_index.save('results/indexes/tickets_sparse.pkl', 'results/indexes/tickets_sparse_metadata.parquet', 'results/indexes/tickets_sparse_config.json')

print("✓ Indexes generated successfully")
EOF

# Set ownership of working directory (including newly generated indexes)
RUN chown -R appuser:appgroup /app

# Environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Switch to non-root user
USER appuser

# Expose ports (7860 for HF Spaces, 8001 for internal API)
EXPOSE 7860 8001

# Default command
ENTRYPOINT ["/docker-entrypoint.sh"]
