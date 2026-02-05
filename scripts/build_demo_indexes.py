"""
Build FAISS indexes for demo tickets only (60 tickets).
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retrieval.vector_index import VectorIndex, IndexConfig
from src.retrieval.sparse_index import SparseIndex, BM25Config
import pandas as pd
from sentence_transformers import SentenceTransformer

# Paths
DEMO_CSV = Path("examples/demo_data/tickets_demo.csv")
OUTPUT_DIR = Path("examples/demo_results/indexes")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading demo tickets...")
df = pd.read_csv(DEMO_CSV)
print(f"Loaded {len(df)} tickets")

# Prepare text
df['text'] = df['summary'].fillna('') + ' ' + df['description'].fillna('')

# Build dense index
print("\nBuilding dense (FAISS) index...")
model = SentenceTransformer("BAAI/bge-m3")
embeddings = model.encode(df['text'].tolist(), show_progress_bar=True)

import numpy as np
# BGE-M3 uses 1024-dim embeddings
dense_index = VectorIndex(dimension=1024, config=IndexConfig(index_type='flat', metric='ip'))
dense_index.build(
    embeddings=np.array(embeddings),
    metadata=df,
    source_type='tickets'
)
dense_index.save(
    index_path=OUTPUT_DIR / "tickets_dense.index",
    metadata_path=OUTPUT_DIR / "tickets_dense_metadata.parquet",
    config_path=OUTPUT_DIR / "tickets_dense_config.json",
)
print("✓ Dense index saved")

# Build sparse index
print("\nBuilding sparse (BM25) index...")
sparse_index = SparseIndex(BM25Config())
sparse_index.build(
    texts=df['text'].tolist(),
    metadata=df,
    source_type='tickets'
)
sparse_index.save(
    index_path=OUTPUT_DIR / "tickets_sparse.pkl",
    metadata_path=OUTPUT_DIR / "tickets_sparse_metadata.parquet",
    config_path=OUTPUT_DIR / "tickets_sparse_config.json",
)
print("✓ Sparse index saved")

print(f"\n✓ All indexes saved to {OUTPUT_DIR}")
