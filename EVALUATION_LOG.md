# Evaluation Log — TicketAI (Caps. 5 & 6)

Records the fix chronology for the `final_score` → `hybrid_score` bug and
confirms which evaluation result files were generated before and after the fix.

---

## Bug: `final_score` filter in `QAAgent._search_node()`

### What the bug was

In `src/agents/qa_agent.py`, the `_search_node()` method filtered search
results by minimum score using a hard-coded column name that does not exist:

```python
# BUGGY (committed code, commit 39ae714, 2026-02-03):
if "final_score" in results_df.columns:
    results_df = results_df[results_df["final_score"] >= self.config.min_score_threshold]
```

The column returned by `HybridSearchEngine.search()` is `hybrid_score`, not
`final_score`. Because the `if` condition was never True, the quality filter
was silently skipped in every call through `QAAgent` — all retrieved
candidates passed regardless of score.

**Effect:** The agent's `min_score_threshold` parameter had no effect.
This caused Flow 2 (fallback when no relevant context is found) to malfunction:
instead of falling back, the agent always proceeded to generation because
`context_found` was always True (no filtering → all results kept).

### Fix applied

Fixed in the working tree on **2026-04-30** (before 10:48 AM, as evidenced by
the agent_flow_eval.csv timestamp), replacing the fragile column check with a
priority search across known column names:

```python
# FIXED (current working tree):
score_col = next(
    (c for c in ["hybrid_score", "final_score", "score"] if c in results_df.columns),
    None,
)
if score_col:
    results_df = results_df[results_df[score_col] >= self.config.min_score_threshold]
```

The fix is present in the working tree but has not yet been committed to git.
Last committed state of `qa_agent.py`: commit `39ae714` (2026-02-03).

---

## Evaluation file timestamps vs fix date

| Result file | Timestamp | Uses `QAAgent`? | Affected by bug? |
|---|---|---|---|
| `results/evaluation_report_retrieval.csv` | 2026-04-06 19:38 | No | No |
| `results/rag_quality_eval.csv` | 2026-04-27 18:42 | No | No |
| `results/guardrail_eval.csv` | 2026-04-29 16:59 | No | No |
| `results/agent_flow_eval.csv` | **2026-04-30 10:48** | **Yes** | **See below** |
| `results/latency_report.csv` | 2026-04-30 19:46 | No | No |
| `results/evaluation_ablation.csv` | 2026-04-30 20:56 | No | No |
| `results/evaluation_ablation_full.csv` | 2026-04-30 20:59 | No | No |

---

## Impact analysis per EJE

### EJE 3 — Hybrid retrieval ablation
- **Script**: `evaluation/eval_retrieval_ablation.py`
- **Result**: `results/evaluation_ablation.csv`, `results/evaluation_ablation_full.csv`
- **Code path**: `HybridSearchEngine.search()` → no `QAAgent` involved
- **Verdict**: ✅ Not affected. The bug is isolated to `QAAgent._search_node()`.

### EJE 4 — RAG pipeline quality
- **Script**: `evaluation/eval_rag_quality.py`
- **Result**: `results/rag_quality_eval.csv`
- **Code path**: `RAGPipeline.query()` → no `QAAgent` involved
- **Verdict**: ✅ Not affected. `eval_rag_quality.py` imports and calls
  `RAGPipeline` directly; `QAAgent` is never instantiated.

### EJE 5.1–5.2 — Guardrail evaluation
- **Script**: `evaluation/eval_guardrails.py`
- **Result**: `results/guardrail_eval.csv`
- **Code path**: `check_guardrails()` pure-regex function → no `QAAgent` instantiation
- **Verdict**: ✅ Not affected.

### EJE 5.3 — Agent flow coverage
- **Script**: `evaluation/eval_agent_flows.py`
- **Result**: `results/agent_flow_eval.csv` (2026-04-30 10:48)
- **Code path**: `TimedQAAgent(QAAgent)` → **uses `QAAgent`**
- **Fix applied**: **before** this file was generated (fix applied in the same
  evaluation session that produced this file, specifically to make Flow 2 work).
- **Verification**: `agent_flow_eval.csv` shows 16/16 correct routing, including
  3/3 Flow 2 (fallback) cases — which only pass when the filter works correctly.
  If the bug were still present, Flow 2 would have routed to "answer" instead of
  "fallback", showing 0/3 correct for Flow 2.
- **Verdict**: ✅ Generated post-fix. Results are valid.

### EJE 6.1 — Latency benchmarks
- **Script**: `evaluation/eval_latency.py`
- **Result**: `results/latency_report.csv` (2026-04-30 19:46)
- **Code path**: `bench_priority()`, `bench_escalation()` → `joblib` models
  directly. `bench_search_both()` → `HybridSearchEngine` directly. No `QAAgent`.
- The `rag_pipeline_end_to_end` and `guardrail_only` rows in the report are
  hardcoded from `eval_agent_flows.py` measurements (post-fix).
- **Verdict**: ✅ Not affected.

---

## Summary

**No evaluation results cited in Caps. 5–6 need to be re-run.**

The `final_score` bug exclusively affects `QAAgent._search_node()`. Among all
evaluation scripts:
- Only `eval_agent_flows.py` instantiates `QAAgent`.
- `eval_agent_flows.py` was run **after** the fix was applied in the same
  session, and the correctness of Flow 2 routing (3/3) confirms the fixed code
  was active.
- All other evaluation scripts (`eval_retrieval_ablation.py`,
  `eval_rag_quality.py`, `eval_guardrails.py`, `eval_latency.py`) use
  `HybridSearchEngine` or `RAGPipeline` directly and were never affected.

---

## Pending action

Commit the `QAAgent` fix so the working tree matches the evaluation:

```bash
git add src/agents/qa_agent.py
git commit -m "Fix score filter column name in QAAgent._search_node (final_score → hybrid_score)"
```
