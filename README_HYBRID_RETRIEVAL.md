# TicketAI - Hybrid Retrieval System

A production-ready hybrid search system combining **dense (semantic)** and **sparse (keyword)** retrieval for optimal results.

## Overview

The hybrid retrieval system provides the best of both worlds:

- **Dense Retrieval (bge-m3 embeddings + FAISS)**: Semantic similarity matching
  - Finds conceptually similar content
  - Example: "sensor malfunction" matches "device not working"

- **Sparse Retrieval (BM25)**: Keyword-based matching
  - Exact term matching for technical terms
  - Example: "goaigua.sensor_data" matches exact table names

- **Fusion Strategies**: Combines both methods intelligently
  - RRF (Reciprocal Rank Fusion) - rank-based fusion
  - Weighted - score-based with configurable weights
  - Linear - normalized score combination

## Why Hybrid?

For TicketAI's technical support use case:

1. **Technical Terminology**: Database names, API endpoints, config keys require exact matching (sparse)
2. **Natural Language**: Problem descriptions benefit from semantic understanding (dense)
3. **Better Results**: Hybrid consistently outperforms either method alone

## Architecture

```
Query → Dense Retrieval (top 20) ┐
                                  ├→ Fusion → Final Top-K Results
Query → Sparse Retrieval (top 20)┘
```

### Components

1. **Dense Index** ([src/retrieval/vector_index.py](src/retrieval/vector_index.py:1))
   - FAISS HNSW index for fast semantic search
   - 1024-dim bge-m3 embeddings
   - ~1-10ms search time per query

2. **Sparse Index** ([src/retrieval/sparse_index.py](src/retrieval/sparse_index.py:1))
   - BM25 keyword index
   - Custom tokenizer preserving technical terms
   - <1ms search time per query

3. **Hybrid Engine** ([src/retrieval/hybrid_search.py](src/retrieval/hybrid_search.py:1))
   - Manages both index types
   - Implements fusion strategies
   - Query encoding and result ranking

## Setup

### 1. Install Dependencies

```bash
pip install faiss-cpu pyarrow rank-bm25
pip install "numpy<2"  # FAISS requires NumPy 1.x
```

For GPU support:
```bash
pip install faiss-gpu
```

### 2. Build Indexes

Build both dense and sparse indexes:

```bash
PYTHONPATH=. python scripts/run_build_hybrid_indexes.py --config config/build_indexes.yaml
```

Build only one type:
```bash
# Dense only
PYTHONPATH=. python scripts/run_build_hybrid_indexes.py --dense-only

# Sparse only
PYTHONPATH=. python scripts/run_build_hybrid_indexes.py --sparse-only
```

Build specific sources:
```bash
PYTHONPATH=. python scripts/run_build_hybrid_indexes.py --sources docs tickets
```

### 3. Verify Indexes

Check that all indexes were created:

```bash
ls -lh results/indexes/
```

You should see:
```
docs_dense.index, docs_dense_metadata.parquet, docs_dense_config.json
docs_sparse.pkl, docs_sparse_metadata.parquet, docs_sparse_config.json
tickets_dense.index, tickets_dense_metadata.parquet, tickets_dense_config.json
tickets_sparse.pkl, tickets_sparse_metadata.parquet, tickets_sparse_config.json
comments_dense.index, comments_dense_metadata.parquet, comments_dense_config.json
comments_sparse.pkl, comments_sparse_metadata.parquet, comments_sparse_config.json
```

## Usage

### Interactive Search

```bash
PYTHONPATH=. python scripts/demo_hybrid_search.py --interactive
```

Interactive commands:
```
/top 10                    # Set number of results
/fusion rrf                # Set fusion method (rrf, weighted, linear)
/weights 0.7 0.3          # Set dense/sparse weights
/sources docs tickets      # Select sources to search
/quit                      # Exit
```

### Command-Line Search

```bash
PYTHONPATH=. python scripts/demo_hybrid_search.py "how to configure water sensors"
```

Options:
```bash
--top-k 10                           # Number of results
--fusion rrf                         # Fusion method
--dense-weight 0.7 --sparse-weight 0.3  # Weights (for weighted/linear)
--sources docs tickets comments      # Sources to search
```

### Programmatic Usage

```python
from pathlib import Path
from src.retrieval.hybrid_search import HybridSearchEngine, HybridConfig, FusionMethod

# Configure
config = HybridConfig(
    model_path="models/bge-m3",
    top_k=10,
    sources=["docs", "tickets", "comments"],
    fusion_method=FusionMethod.RRF,
    dense_weight=0.7,
    sparse_weight=0.3,
    rrf_k=60,
    dense_top_k=20,  # Retrieve 20 from each method
    sparse_top_k=20,
)

# Initialize
engine = HybridSearchEngine(config)
engine.load_model()

# Load indexes
index_dir = Path("results/indexes")
for source in ["docs", "tickets", "comments"]:
    engine.load_indexes(
        source_type=source,
        dense_index_path=index_dir / f"{source}_dense.index",
        dense_metadata_path=index_dir / f"{source}_dense_metadata.parquet",
        dense_config_path=index_dir / f"{source}_dense_config.json",
        sparse_index_path=index_dir / f"{source}_sparse.pkl",
        sparse_metadata_path=index_dir / f"{source}_sparse_metadata.parquet",
        sparse_config_path=index_dir / f"{source}_sparse_config.json",
    )

# Search
results = engine.search("sensor calibration error", top_k=5)
print(results[['hybrid_score', 'source', 'dense_score', 'sparse_score']])

# Get context for a ticket
context = engine.get_context_for_ticket(
    ticket_text="Water sensor showing incorrect readings in zone 3",
    top_k_docs=5,
    top_k_comments=3,
)
```

## Configuration

### config/build_indexes.yaml

```yaml
# Dense index (FAISS)
dense_index_config:
  index_type: "hnsw"     # hnsw, ivf, or flat
  metric: "ip"           # inner product for normalized vectors
  ef_search: 64          # HNSW search quality (16-512)
  ef_construction: 40    # HNSW build quality (8-200)
  use_gpu: false

# Sparse index (BM25)
sparse_index_config:
  k1: 1.5               # Term frequency saturation (1.2-2.0)
  b: 0.75               # Length normalization (0.0-1.0)
  tokenizer: "simple"   # "simple" or "whitespace"
```

## Fusion Strategies

### 1. Reciprocal Rank Fusion (RRF) [Recommended]

**How it works**: Combines rankings rather than scores
```
RRF_score(doc) = Σ [ 1 / (k + rank(doc)) ]
```

**Pros:**
- No score normalization needed
- Robust across different score scales
- Works well in practice

**Cons:**
- Ignores actual score magnitudes

**Use when**: You want balanced fusion without tuning weights

```python
config.fusion_method = FusionMethod.RRF
config.rrf_k = 60  # Higher k = less emphasis on exact rank
```

### 2. Weighted Fusion

**How it works**: Normalizes scores and combines with weights
```
score = (dense_weight × dense_score_norm) + (sparse_weight × sparse_score_norm)
```

**Pros:**
- Fine-grained control via weights
- Considers score magnitudes

**Cons:**
- Requires tuning weights
- Sensitive to score distributions

**Use when**: You want to favor one method over the other

```python
config.fusion_method = FusionMethod.WEIGHTED
config.dense_weight = 0.7   # Favor semantic search
config.sparse_weight = 0.3  # Some keyword matching
```

### 3. Linear Fusion

Similar to weighted but with linear score combination.

## Tuning Guide

### For Documentation-Heavy Queries

Increase dense weight (semantic understanding matters more):
```python
config.dense_weight = 0.8
config.sparse_weight = 0.2
```

### For Technical/Code Queries

Increase sparse weight (exact terms matter more):
```python
config.dense_weight = 0.5
config.sparse_weight = 0.5
```

### For Balanced Queries

Use RRF with default settings:
```python
config.fusion_method = FusionMethod.RRF
config.rrf_k = 60
```

## Performance

### Build Times (CPU, HNSW + BM25)

| Source   | Records | Dense Build | Sparse Build | Total  |
|----------|---------|-------------|--------------|--------|
| Docs     | 4.8K    | ~2s         | <1s          | ~3s    |
| Tickets  | 80K     | ~10s        | ~2s          | ~12s   |
| Comments | 707K    | ~2min       | ~15s         | ~2.5min|

### Search Times (per query)

| Method       | Latency |
|--------------|---------|
| Dense only   | 5-10ms  |
| Sparse only  | <1ms    |
| Hybrid (RRF) | 10-15ms |

### Memory Usage

| Source   | Dense Index | Sparse Index | Total   |
|----------|-------------|--------------|---------|
| Docs     | ~20 MB      | ~5 MB        | ~25 MB  |
| Tickets  | ~320 MB     | ~80 MB       | ~400 MB |
| Comments | ~2.8 GB     | ~700 MB      | ~3.5 GB |

## Troubleshooting

### Missing rank_bm25

```bash
pip install rank-bm25
```

### Sparse Index Build Fails

Check that text column exists in source CSV:
```python
import pandas as pd
df = pd.read_csv("results/documentation_clean.csv")
print(df.columns)  # Should include 'clean_text'
```

### Poor Keyword Matching

Try adjusting BM25 parameters:
```yaml
sparse_index_config:
  k1: 2.0    # Increase for more term frequency influence
  b: 0.5     # Decrease for less length normalization
```

### Slow Search

Reduce candidate retrieval:
```python
config.dense_top_k = 10  # Default 20
config.sparse_top_k = 10
```

## Examples

### Technical Query (Favors Sparse)

```python
# Query with exact technical terms
results = engine.search("goaigua.sensor_data table schema")

# Top result likely from sparse (exact table name match)
# Sparse score will be higher than dense
```

### Semantic Query (Favors Dense)

```python
# Natural language problem description
results = engine.search("water flow meter not recording correctly")

# Top results from dense (semantic understanding)
# Dense score will be higher than sparse
```

### Balanced Query (Hybrid Shines)

```python
# Mix of technical and natural language
results = engine.search("how to configure sensor_data readings")

# Both methods contribute
# Hybrid fusion finds best overall matches
```

## Best Practices

1. **Start with RRF**: Default fusion method works well without tuning

2. **Monitor Scores**: Check `dense_score` vs `sparse_score` to understand which method is contributing

3. **Tune Per Use Case**: Adjust weights based on your query patterns

4. **Use Appropriate Sources**: Don't search all sources if you only need docs

5. **Filter Low Scores**: Set `min_score` to filter noise

6. **Batch Queries**: For multiple queries, use batch methods for efficiency

## Next Steps

- Implement query expansion (synonyms, related terms)
- Add reranking with cross-encoder
- Fine-tune BM25 parameters per source
- Implement caching for frequent queries
- Build evaluation set with relevance labels
- A/B test fusion strategies on real queries
