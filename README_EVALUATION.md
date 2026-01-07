# RAG System Evaluation Guide

This guide explains how to evaluate the RAG (Retrieval-Augmented Generation) system in TicketAI.

## Overview

RAG evaluation has two main components:
1. **Retrieval Evaluation**: How well does the system find relevant documents?
2. **Generation Evaluation**: How good are the LLM-generated answers?

## Quick Start

### 1. Retrieval Precision Evaluation

Evaluate if the retrieval system finds the correct documents in the top-K results.

```bash
# Create a labels file (eval_labels_sample.csv already provided)
# Format: query,expected,source,field

# Run evaluation
source .venv/bin/activate
PYTHONPATH=. python scripts/eval_hybrid_precision.py \
  --labels eval_labels_sample.csv \
  --k 10 \
  --fusion rrf
```

**Sample Results:**
```
Precision@10: 0.750 (6/8)
- 75% of queries found the expected document in top-10 results
- Average query time: ~615ms with RRF fusion
- Average query time: ~456ms with weighted fusion
```

### 2. Comprehensive Evaluation

Use the comprehensive evaluation script to test both retrieval and end-to-end RAG:

```bash
source .venv/bin/activate
PYTHONPATH=. python scripts/run_rag_evaluation.py \
  --retrieval-labels eval_labels_sample.csv \
  --rag-queries eval_rag_queries.csv \
  --k 5
```

## Evaluation Files

### Test Labels File Format

**File:** `eval_labels_sample.csv`

```csv
query,expected,source,field
"problemas dashboard",WMTM-314,tickets,key
"error descarga lecturas",WMTM-314,tickets,key
"algoritmos y datos",1.pdf,docs,doc_id
```

**Columns:**
- `query`: The search query (in Spanish or English)
- `expected`: The expected result (ticket ID, doc ID, or text snippet)
- `source`: Which index to search (docs, tickets, or comments)
- `field`: Which field to match (optional: key, doc_id, ticket_id, etc.)

### RAG Queries File Format

**File:** `eval_rag_queries.csv`

```csv
query
¿Cómo solucionar errores de descarga de lecturas?
¿Qué es la algoritmia y cómo funciona?
Problemas con el dashboard
```

## Evaluation Metrics

### Retrieval Metrics

#### 1. Precision@K
**Definition:** Percentage of queries where the expected result appears in top-K results.

**Formula:**
```
Precision@K = (Queries with expected result in top-K) / (Total queries)
```

**Interpretation:**
- 1.0 (100%) = Perfect retrieval
- 0.75 (75%) = Good retrieval
- 0.5 (50%) = Needs improvement
- < 0.3 = Poor retrieval

**Your Results:**
- RRF fusion: **62.5% @ K=5**, **75% @ K=10**
- Weighted fusion: **62.5% @ K=5**, **75% @ K=10**

#### 2. Query Latency
**Measurement:** Time to retrieve and rank results.

**Your Results:**
- RRF: ~615ms per query
- Weighted: ~456ms per query

**Target:** < 500ms for good user experience

#### 3. Recall@K
**Definition:** Percentage of relevant documents found in top-K.

**Formula:**
```
Recall@K = (Relevant docs in top-K) / (Total relevant docs)
```

### Generation Metrics

#### 1. Answer Faithfulness
**Definition:** Whether the answer is grounded in the retrieved context (no hallucinations).

**Evaluation Method:**
```python
from src.rag import RAGPipeline

pipeline = RAGPipeline(config)
pipeline.load_indexes(Path("results/indexes"))

response = pipeline.query("How to fix sensor errors?")
faithfulness = pipeline.evaluate_answer_faithfulness(response)
print(faithfulness)
```

#### 2. Answer Relevance
**Definition:** How well the answer addresses the user's question.

**Manual Evaluation:**
- 5: Perfectly answers the question
- 4: Mostly answers with minor gaps
- 3: Partially answers
- 2: Tangentially related
- 1: Not relevant

#### 3. Answer Completeness
**Definition:** Whether the answer includes all necessary information.

**Checklist:**
- [ ] Directly addresses the query
- [ ] Provides actionable information
- [ ] Includes relevant details
- [ ] Cites sources appropriately

#### 4. Response Quality Metrics

Track these automatically:
- **Answer length** (characters)
- **Number of chunks used** (optimal: 3-5)
- **Number of citations**
- **Total latency** (retrieval + generation)
- **Prompt type selected** (auto-selection accuracy)

## Evaluation Scripts

### Script 1: Hybrid Precision Evaluation

**File:** [scripts/eval_hybrid_precision.py](scripts/eval_hybrid_precision.py)

**Purpose:** Evaluate retrieval quality with Precision@K metric.

**Usage:**
```bash
python scripts/eval_hybrid_precision.py \
  --labels eval_labels_sample.csv \
  --k 10 \
  --fusion rrf \
  --dense-weight 0.7 \
  --sparse-weight 0.3
```

**Parameters:**
- `--labels`: CSV file with test queries and expected results
- `--k`: Evaluate at top-K results (default: 10)
- `--fusion`: Fusion method (rrf, weighted, linear)
- `--dense-weight`: Weight for semantic search (default: 0.7)
- `--sparse-weight`: Weight for keyword search (default: 0.3)
- `--index-dir`: Index directory (default: results/indexes)

**Output:**
```
Precision@10: 0.750 (6/8)
Query: problemas dashboard | source=tickets | expected=WMTM-314 | hit=False
Query: error descarga lecturas | source=tickets | expected=WMTM-314 | hit=True
...
```

### Script 2: Comprehensive RAG Evaluation

**File:** [scripts/run_rag_evaluation.py](scripts/run_rag_evaluation.py)

**Purpose:** Evaluate both retrieval and end-to-end RAG performance.

**Usage:**
```bash
python scripts/run_rag_evaluation.py \
  --retrieval-labels eval_labels_sample.csv \
  --rag-queries eval_rag_queries.csv \
  --config config/rag.yaml \
  --k 5 \
  --output results/evaluation_report.csv
```

**Output:**
- `results/evaluation_report_retrieval.csv`: Retrieval metrics
- `results/evaluation_report_rag.csv`: End-to-end RAG metrics

### Script 3: Interactive Testing

**File:** [scripts/demo_rag.py](scripts/demo_rag.py)

**Purpose:** Manual testing and exploration.

**Usage:**
```bash
# Interactive mode
python scripts/demo_rag.py --interactive --stream

# Single query
python scripts/demo_rag.py "How to configure sensors?" --show-context
```

## Building a Test Set

### Step 1: Sample Real Queries

Extract common queries from your system logs or create representative examples:

```python
import pandas as pd

# Sample from actual user queries (if available)
real_queries = [
    "¿Cómo configurar sensores?",
    "Dashboard no muestra datos",
    "Error en lectura de medidores",
    # ... more queries
]

# Or create based on documentation topics
doc_topics = [
    "algoritmos y ciencia de datos",
    "configuración de base de datos",
    "gestión de usuarios",
]
```

### Step 2: Label Expected Results

For each query, identify which document(s) should be retrieved:

```python
test_cases = []

for query in queries:
    # Manually identify expected results
    test_cases.append({
        'query': query,
        'expected': 'WMTM-314',  # ticket ID, doc ID, etc.
        'source': 'tickets',
        'field': 'key'
    })

pd.DataFrame(test_cases).to_csv('eval_labels.csv', index=False)
```

### Step 3: Create Diverse Test Set

Include queries for:
- **Different languages** (Spanish, English)
- **Different types** (how-to, troubleshooting, explanation)
- **Different sources** (docs, tickets, comments)
- **Different difficulty** (exact match, semantic match, multi-hop)

Example test set structure:

```csv
query,expected,source,field,difficulty
"reset password",admin_guide.pdf,docs,doc_id,easy
"dashboard no funciona",8901,tickets,ticket_id,medium
"integración con API externa",multiple,docs,doc_id,hard
```

## Continuous Evaluation

### 1. A/B Testing

Compare different configurations:

```bash
# Test different fusion methods
for fusion in rrf weighted linear; do
    python scripts/eval_hybrid_precision.py \
        --labels eval_labels.csv \
        --fusion $fusion \
        --k 10
done
```

### 2. Regression Testing

Track performance over time:

```bash
# Run before changes
python scripts/run_rag_evaluation.py \
    --retrieval-labels eval_labels.csv \
    --output results/baseline_results.csv

# Make changes to system

# Run after changes
python scripts/run_rag_evaluation.py \
    --retrieval-labels eval_labels.csv \
    --output results/new_results.csv

# Compare
python -c "
import pandas as pd
baseline = pd.read_csv('results/baseline_results_retrieval.csv')
new = pd.read_csv('results/new_results_retrieval.csv')
print('Baseline:', baseline['precision@k'].values[0])
print('New:', new['precision@k'].values[0])
"
```

### 3. User Feedback Collection

Implement feedback collection in production:

```python
# After showing answer to user
feedback = {
    'query': query,
    'answer': answer,
    'helpful': True/False,  # thumbs up/down
    'timestamp': datetime.now(),
}

# Save for analysis
save_feedback(feedback)
```

## Benchmarking Results

### Current System Performance

**Retrieval Quality:**
- Precision@5: 62.5%
- Precision@10: 75%
- Average latency: 456-615ms

**Best Configuration:**
- Fusion: RRF or Weighted (similar performance)
- Top-K: 10 chunks
- Sources: docs + tickets (comments optional)
- Reranking: Enabled

**Comparison with Baselines:**
| Method | Precision@10 | Latency |
|--------|--------------|---------|
| Dense only | ~50-60% | ~200ms |
| Sparse only | ~40-50% | ~100ms |
| **Hybrid (RRF)** | **75%** | **615ms** |
| **Hybrid (Weighted)** | **75%** | **456ms** |

### Optimization Opportunities

Based on evaluation results:

1. **Improve recall for "problemas dashboard" query**
   - Current: Not found in top-10
   - Possible fix: Add more Spanish synonyms to BM25

2. **Improve recall for "lecturas contadores" query**
   - Current: Not found in top-10
   - Possible fix: Tune chunk size for docs

3. **Optimize latency**
   - Current: 456-615ms
   - Target: <300ms
   - Strategy: Cache embeddings, optimize reranking

## Advanced Evaluation

### 1. Multi-Metric Evaluation

Create a comprehensive scoring function:

```python
def evaluate_rag_response(response, ground_truth):
    scores = {
        'faithfulness': check_faithfulness(response.answer, response.context),
        'relevance': check_relevance(response.answer, response.query),
        'completeness': check_completeness(response.answer, ground_truth),
        'citation_quality': len(response.citations) > 0,
    }
    return scores
```

### 2. Error Analysis

Categorize failures:

```python
failures = []
for query, expected in test_cases:
    results = search(query)
    if expected not in results:
        failures.append({
            'query': query,
            'expected': expected,
            'actual_top1': results[0],
            'category': categorize_failure(query, expected, results)
        })

# Categories: semantic_gap, keyword_mismatch, chunk_boundary, etc.
```

### 3. Human Evaluation

For critical applications, use human evaluators:

```python
# Generate answers for evaluation
answers = []
for query in test_queries:
    response = pipeline.query(query)
    answers.append({
        'query': query,
        'answer': response.answer,
        'sources': response.citations,
    })

# Export for human review
pd.DataFrame(answers).to_csv('human_eval.csv')

# Evaluators rate on scale 1-5 for:
# - Accuracy
# - Helpfulness
# - Clarity
# - Citation quality
```

## Troubleshooting

### Low Precision@K

**Symptoms:** < 50% precision

**Possible causes:**
1. Embeddings not capturing semantics well
2. BM25 parameters need tuning
3. Test queries don't match indexed content
4. Chunk size too large/small

**Solutions:**
- Try different fusion methods
- Adjust dense/sparse weights
- Retrain embeddings on domain data
- Optimize chunk size

### High Latency

**Symptoms:** > 1000ms per query

**Possible causes:**
1. Large index size (especially comments)
2. Reranking too many candidates
3. GPU not being used

**Solutions:**
- Reduce `dense_top_k` and `sparse_top_k`
- Enable caching
- Use GPU for reranking
- Consider quantization

### Hallucination in Answers

**Symptoms:** Answers include information not in context

**Possible causes:**
1. Temperature too high
2. Not enough context
3. LLM using pre-trained knowledge

**Solutions:**
- Lower temperature to 0.0
- Add more explicit instructions in prompt
- Use stronger prompt constraints
- Increase chunk overlap

## Next Steps

1. **Build comprehensive test set** with 50-100 queries covering:
   - All document types
   - All query types
   - Both languages
   - Various difficulty levels

2. **Implement continuous evaluation** in CI/CD:
   - Run evaluation on every change
   - Track metrics over time
   - Alert on regressions

3. **Collect production feedback**:
   - Add thumbs up/down buttons
   - Track which citations users click
   - Monitor query reformulations

4. **Optimize based on results**:
   - Tune parameters with A/B testing
   - Fine-tune embeddings on domain data
   - Implement query expansion

5. **Create evaluation dashboard**:
   - Visualize metrics over time
   - Compare different configurations
   - Identify failure patterns

## References

- [README_RAG.md](README_RAG.md) - RAG system documentation
- [README_HYBRID_RETRIEVAL.md](README_HYBRID_RETRIEVAL.md) - Hybrid search details
- [scripts/eval_hybrid_precision.py](scripts/eval_hybrid_precision.py) - Retrieval evaluation script
- [scripts/run_rag_evaluation.py](scripts/run_rag_evaluation.py) - Comprehensive evaluation
- [eval_labels_sample.csv](eval_labels_sample.csv) - Sample test labels
- [eval_rag_queries.csv](eval_rag_queries.csv) - Sample RAG queries
