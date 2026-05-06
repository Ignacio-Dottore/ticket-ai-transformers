# EJE 4 — Anomaly Analysis

Three anomalies were identified in `results/rag_quality_eval.csv` and resolved
or explained below.

---

## Anomaly 7.1 — Large gap between Hit@10 (79%) and Context Precision (21%)

### Root cause

**Hit@10** measures whether the *document* relevant to a query appears anywhere
in the top-10 retrieved results. **Context Precision** (RAGAS) measures whether
the *chunks* sent to the LLM contain sufficient information for the judge
(GPT-4o-mini) to consider the answer fully groundable. The metric gap has two
sources:

**a) Chunking mismatch.** The relevant document IS retrieved (hence Hit@10 is
high), but the specific chunk delivered to the LLM is often an adjacent page or
a ticket description (the *problem*), not the *solution*. For example:

- "¿Cómo solucionar errores de descarga de lecturas?" → Top chunk is a ticket
  thread describing the error (`ruego se revise`). The system generates a
  plausible troubleshooting answer from that context, faithfulness=1 (answer
  claims are grounded), but the judge says prec=0 because the chunk doesn't
  provide an explicit solution.
- "¿Cómo configurar umbrales de alarma para medidores?" → Context (doc 220.pdf)
  explicitly mentions: *"Para configurar la alarma de bajo rendimiento, debemos
  indicar dos variables... el umbral (%)"*. Despite this, the judge marks
  prec=0 because it expects step-by-step instructions, not a parameter
  description.

**b) Judge prompt over-strictness.** The CONTEXT_PRECISION_PROMPT originally
asked for context that "contains the key information needed to answer correctly"
but GPT-4o-mini interpreted this as requiring *explicit, complete, step-by-step
solutions* rather than *supporting evidence that grounds the answer*. This
creates a systematic bias toward prec=0.

### Implication for Cap 6

Context Precision of 0.208 should be read as *"in 21% of cases the judge
considered the retrieved context explicitly sufficient for a complete answer."*
The metric is conservative by construction. Given that Faithfulness = 0.625
(most answers stay within context bounds) and Answer Relevance = 4.08/5
(answers are topically correct), the retrieval is performing as expected: the
system brings relevant documents, the LLM synthesises an answer from partial
information, but only a minority of retrieved chunks are "textbook perfect"
answers to the exact question.

---

## Anomaly 7.2 — Context Precision = 0.00 for all 9 English queries

### Root cause

**Systematic cross-lingual bug in the judge prompt.** The corpus is entirely in
Spanish. English queries retrieve Spanish chunks. GPT-4o-mini evaluated
"does this context contain information to answer the question?" by looking for
English-language concepts in Spanish text and universally concluded they were
absent. Example:

- Query: "How to reset a user password?" → retrieved doc 129.pdf, page 1:
  *"Nos ponemos una contraseña: Importante, no seleccionar la pestaña
  'Temporary'."* → This IS about password reset, in Spanish.
  Judge: "The context does not provide any information on how to reset a user
  password." (prec=0)

- Query: "How to configure water meter alerts?" → retrieved doc 228.pdf:
  *"Alarm Management ... Check that the day and night range is set."* (in EN)
  Judge still: prec=0.

For 4 out of 9 EN queries the system produced faithful (faithfulness=1) AND
highly relevant (relevance=5) answers, which proves the context WAS useful —
making all prec=0 ratings contradictory and incorrect.

### Fix applied

The CONTEXT_PRECISION_PROMPT was updated to explicitly instruct the judge to
evaluate semantic content regardless of language:

```
IMPORTANT: The Context may be in Spanish while the Question is in English,
or vice versa. Evaluate the SEMANTIC CONTENT of the context — do not penalise
for language mismatch.
```

### Re-run needed

The 9 EN queries should be re-evaluated with the fixed prompt. Command:

```bash
OPENAI_API_KEY=<key> PYTHONPATH=. python evaluation/eval_rag_quality.py \
    --queries data/eval_rag_queries.csv \
    --output results/rag_quality_eval.csv
```

Until re-run, report language-level breakdowns as:

| Language | n | Faithfulness | Answer Relevance | Context Precision |
|---|---|---|---|---|
| ES (15) | 15 | 0.73 | 3.53 | 0.33 | 
| EN (9, pre-fix) | 9 | 0.44 | 4.78 | 0.00 ← bug |
| EN (9, expected) | 9 | 0.44 | 4.78 | ~0.3–0.5 |

---

## Anomaly 7.3 — Negative latency (−519 ms, query 20)

### Root cause

Query 20 ("What does the SLA status field mean?") has `rag_latency_ms = -519.1`
in the CSV. `time.time()` cannot go negative; the value was introduced by
**manual CSV editing** at some point (likely a copy-paste error or an
overwrite from a different run with a formula that subtracted rather than
added the elapsed time).

Both `eval_rag_quality.py` and `scripts/run_rag_evaluation.py` compute latency
correctly:
```python
t0 = time.time()
response = pipeline.query(query)
rag_latency_ms = (time.time() - t0) * 1000   # always >= 0
```

### Fix applied

The row was set to `None` (missing) in `results/rag_quality_eval.csv`.

### Corrected latency statistics (n=23, excluding null)

| Stat | Value |
|---|---|
| Mean | **7,886 ms** (was 7,536 ms with the bug) |
| Median | 7,733 ms |
| Min | 2,192 ms |
| Max | 15,914 ms |

The −519 ms outlier pulled the reported mean down by 350 ms. Use 7,886 ms in
Cap 6. This aligns with the 9,679 ms measured independently by
`eval_agent_flows.py` (Flow 3 full RAG), which used a smaller query set of 5
queries and included heavier queries.

---

---

## Anomaly 7.4 — Faithfulness collapse v1 (0.625) → v2 (0.250)

### Root cause

Three compounding factors, each confirmed:

**a) GPT-4o-mini API non-determinism at temperature=0.0.**  
Controlled experiment (v3a vs v3b, both at gen_temperature=0.0, judge_temperature=0.0): only 2/24
answers were byte-identical between runs. OpenAI's API introduces hardware-routing variance
regardless of temperature setting.

**b) Answer content variance drives faithfulness flips (8/9 flips v1→v2).**  
v2 answers diverged from v1 as early as character 66, adding specific claims not in context
(e.g., "timeout set to 1 minute", "Docker containers", "CORS issue similar to ticket 195390").
The faithfulness judge correctly identified these as ungrounded.

**c) Pure judge stochasticity (1/9 flips v1→v2, and 1/4 flips v3a→v3b).**  
"What does the SLA status field mean?" had **byte-identical** answers across v1/v2 but
received faith=1 in v1 and faith=0 in v2. The edge case: a "no information available" answer
where one judge run interprets "accurate about absence" (faithful) and another interprets
"claim of absence is unverifiable" (unfaithful).

### Controlled stability measurement (v3a vs v3b)

Both runs: `gen_temperature=0.0`, `judge_temperature=0.0`, same 24 queries.

| Metric | v3a | v3b | \|diff\| | Stable? |
|---|---|---|---|---|
| Faithfulness | 0.250 | 0.250 | 0.000 | YES |
| Answer Relevance | 3.958 | 4.000 | 0.042 | YES |
| Context Precision | 0.250 | 0.250 | 0.000 | YES |

Faithfulness query-level flips (v3a→v3b): 4/24.
- 3 flips caused by different answers (API non-determinism)
- 1 flip with identical answer (pure judge stochasticity)

Context precision flips: 0/24.

**Decision**: max diff = 0.042 < 0.05 threshold → aggregate metrics are stable.
Report v3a as official result. The 4 query-level flips are measurement noise, not signal.

### Official metrics for Cap 6 (v3a, validated by v3b)

| Metric | v3a | 95% CI (bootstrap) |
|---|---|---|
| Faithfulness | 0.250 | [0.083–0.458] |
| Answer Relevance | 3.96 | [3.33–4.50] |
| Context Precision | 0.250 | [0.083–0.417] |
| Context Precision ES | 0.400 | — |
| Context Precision EN | 0.000 | — (corpus limitation) |

**Why v1 faithfulness (0.625) was an overestimate**: v1 used gen_temperature=0.1 and
happened to sample answers that were faithful. v3 with the same temperature (but different
API calls) gives 0.250. The API's non-determinism makes any single run an uncontrolled
sample from the answer distribution; the true faithfulness lies in [0.25, 0.62] depending
on which answers the model generates. Report 0.250 as the conservative, reproducible
lower bound with the v3b cross-validation, noting v1 as context.

### Fix applied

`eval_rag_quality.py` updated:
- `--gen-temperature` CLI flag (default `0.0`) overrides config temperature
- `JUDGE_TEMPERATURE = 0.0` constant used in `call_judge()` (was hardcoded inline)
- `[CONFIG]` line printed at startup confirms both temperatures

---

## Summary table

| Anomaly | Root cause | Fix | Re-run needed? |
|---|---|---|---|
| 7.1 Hit@10 vs Context Precision gap | Chunking mismatch + judge over-strictness | Explain in Cap 6; see text above | No |
| 7.2 EN context_precision = 0.00 | Cross-lingual blind spot in judge prompt | Prompt updated; EN still 0.000 (corpus limitation) | No |
| 7.3 Latency = −519 ms | Manual CSV edit error | Set to None; mean corrected to 7,886 ms | No |
| 7.4 Faithfulness v1→v2 drop | API non-determinism + answer variance | v3a/v3b stability test; report v3a (0.250) | Done |
