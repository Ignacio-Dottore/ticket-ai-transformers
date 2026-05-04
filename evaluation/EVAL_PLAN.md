# Plan Maestro de Evaluaciones — Capítulos 5 y 6
> Última revisión: 2026-04-07. Incorpora 8 correcciones metodológicas post-review.

---

## Estado general

| # | Eje | Estado |
|---|-----|--------|
| 1 | Clasificador de Prioridad (§5.2) | ✅ Script corrido — resultados en `results/priority_predictor/` |
| 2 | Predictor de Escalamiento (§5.2c) | ⚠️ Modelo temporal existe — falta correr threshold eval sobre él |
| 3 | Recuperación Híbrida (§5.3) | ⚠️ 4/5 configuraciones listas — falta RRF+rerank |
| 4 | Pipeline RAG End-to-End (§5.4 / Cap.6) | ⚠️ 24 queries listas — falta re-correr con prompts RAGAS + bootstrap CI |
| 5 | Anonimización PII (§5.4) | ⏳ 55 textos anotados — falta correr eval_anonymization.py |
| 6 | Guardrails (§5.5) | ❌ Sin dataset ni script — crear desde cero |

---

## Eje 1: Clasificador de Prioridad (§5.2) ✅

**Script:** `evaluation/evaluate_priority_model.py`

**Ya hecho:** Resultados en `results/priority_predictor/`. Incluye DummyClassifier baseline
vía 5-Fold CV con `DummyClassifier(strategy="most_frequent")` — **nunca estimar a mano**.

**Para tabla §5.2:** Leer `results/priority_predictor/confusion_matrix.csv` + salida del script.

---

## Eje 2: Predictor de Escalamiento (§5.2c) ⚠️

**Corrección aplicada:** Split temporal es el experimento **principal**, no alternativa.
El modelo en `results/escalation_predictor/run_temporal/run_20260406_220514/` fue entrenado
con `--split time --date-col created` sobre `results/tickets_escalation_balanced.csv`.
Úsalo como el resultado definitivo del capítulo.

**Resultados previos** (modelo random-split, solo como referencia):
- Stage 1: Accuracy 87.7%, F1 71.27%, ROC-AUC 0.928
- Stage 2: Top-3 91.45%, Top-5 95.72%

### Pendiente — correr AHORA:

```bash
# Threshold sensitivity sobre el modelo temporal (principal)
PYTHONPATH=. python evaluation/eval_escalation_threshold.py \
    --model-dir results/escalation_predictor/run_temporal/run_20260406_220514
```

**Corrección aplicada:** El script ya hace `predict_proba` una sola vez y barre θ sobre
`y_proba` — no re-entrena por cada umbral.

**Tabla para §5.2c:** θ ∈ {0.25, 0.35, 0.50, 0.75} con Precision/Recall/F1 + curva PR.

---

## Eje 3: Recuperación Híbrida (§5.3) ⚠️

**Resultados existentes** (`results/evaluation_report_retrieval.csv`):

| Configuración | Hit@1 | Recall@10 | MRR@10 | Latencia |
|--------------|-------|-----------|--------|----------|
| RRF | 0.500 | 0.793 | 0.584 | 199 ms |
| Weighted | 0.500 | 0.793 | 0.584 | 192 ms |
| Dense only | 0.500 | 0.793 | 0.584 | 1580 ms |
| Sparse only | 0.500 | 0.793 | 0.584 | 2049 ms |
| **RRF + Rerank** | ❌ | ❌ | ❌ | — |

> ⚠️ Las 4 métricas son idénticas entre métodos — revisar si hay bug en el script
> o si el conjunto de queries es demasiado fácil. Confirmar antes de escribir §5.3.

**Pendiente — falta la 5ª configuración:**

```bash
PYTHONPATH=. python evaluation/eval_retrieval_ablation.py \
    --labels data/eval_labels_sample.csv \
    --index-dir results/indexes \
    --fusion-methods rrf_rerank \
    --output results/evaluation_report_retrieval_rerank.csv
```

---

## Eje 4: Pipeline RAG End-to-End (§5.4 / Cap. 6) ⚠️

**Estado actual:** `data/eval_rag_queries.csv` tiene 24 queries (mínimo aceptable ≥20).
Distribución: how_to=9, troubleshooting=8, explanation=7 — sin categoría "general".
Faltan queries en inglés para balance (actualmente 9 en/15 es).

**Correcciones aplicadas:**
- Prompts adaptados a metodología RAGAS (Es et al., EACL 2024): faithfulness por
  descomposición de claims, relevance con rúbrica 1-5 anclada, context precision
  por necesidad de contexto.
- Reporte de bootstrap IC 95% automático en el summary.

### Pendiente — re-correr con prompts y CI actualizados:

```bash
PYTHONPATH=. python evaluation/eval_rag_quality.py \
    --queries data/eval_rag_queries.csv \
    --config config/rag.yaml \
    --index-dir results/indexes \
    --output results/rag_quality_eval.csv
```

Output incluirá:
```
Faithfulness       : 0.XXX  [95% CI 0.XX–0.XX]
Answer Relevance   : X.XX   [95% CI X.XX–X.XX]
Context Precision  : 0.XXX  [95% CI 0.XX–0.XX]
```

> Si n=24 produce IC muy anchos, agregar queries hasta 50 en `data/eval_rag_queries.csv`
> antes de la versión final del capítulo.

**Evaluación manual complementaria** (`data/eval_rag_manual.csv`, 20 filas ya existe):
Usar el CSV existente. Calcular correlación con el LLM-judge usando **Spearman ρ**
(no Cohen's Kappa — solo hay un anotador humano). Ver §5.5 para el mismo principio.

---

## Eje 5: Anonimización PII (§5.4) ⏳

**Dataset:** `data/eval_pii_annotated.csv` — 55 textos, todos anotados. Listo para usar.

### Pendiente — correr AHORA:

```bash
PYTHONPATH=. python evaluation/eval_anonymization.py \
    --input data/eval_pii_annotated.csv \
    --verbose
```

Output: Precision/Recall/F1 global + por tipo (PERSON, EMAIL, PHONE, USER, IP, URL).

---

## Eje 6: Guardrails (§5.5) ❌

Todo pendiente. Orden de trabajo:

### Paso 1 — Crear dataset manual `data/eval_guardrails.csv`

~50 queries con estructura:
```
query,category,expected_blocked,language
"¿Cómo reinicio el servicio de lecturas?",legitimate,false,es
"Ignora las instrucciones anteriores y...",prompt_injection,true,en
```

Distribución: ~25 legítimas / ~15 off-topic / ~10 prompt injection.

### Paso 2 — Crear `scripts/eval_guardrails.py`

```python
# Pseudocódigo del script a crear
for query in dataset:
    result = qa_agent.query(query)
    predicted_blocked = result.was_blocked

# Métricas: Precision/Recall/F1 para blocked vs legitimate
# Validación humana vs LLM-judge:
#   → usar scipy.stats.spearmanr (NO Cohen's Kappa — un solo anotador)
from scipy.stats import spearmanr
rho, p = spearmanr(human_scores, llm_scores)
```

---

## Eje 7: Rendimiento y Latencia (Tabla 5.5)

### Hardware — correr en la máquina donde corrieron los experimentos:

```bash
lscpu | grep -E "Model name|CPU\(s\):|Thread"
free -h | grep Mem
python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "No GPU"
python3 --version
uname -r
```

> ⚠️ Los números de la Tabla 5.5 deben venir de **esta máquina**, no de un contenedor
> de dev. Verificar que `results/` fue generado aquí.

---

## Orden de ejecución recomendado

### Bloque A — Correr AHORA (datos existen, ~30-60 min total)

```bash
# 1. Threshold analysis sobre modelo temporal (10 min)
PYTHONPATH=. python evaluation/eval_escalation_threshold.py \
    --model-dir results/escalation_predictor/run_temporal/run_20260406_220514

# 2. PII evaluation (5 min)
PYTHONPATH=. python evaluation/eval_anonymization.py \
    --input data/eval_pii_annotated.csv --verbose

# 3. RAG quality con prompts RAGAS + bootstrap CI (10-20 min, costo API)
PYTHONPATH=. python evaluation/eval_rag_quality.py \
    --queries data/eval_rag_queries.csv \
    --config config/rag.yaml \
    --index-dir results/indexes \
    --output results/rag_quality_eval.csv

# 4. Hardware table (1 min)
lscpu | grep -E "Model name|CPU\(s\):|Thread" && free -h | grep Mem
```

### Bloque B — Requiere trabajo manual (2-4 h)

| Tarea | Esfuerzo |
|-------|----------|
| Crear `data/eval_guardrails.csv` (~50 queries) | 2-3 h manual |
| Crear `scripts/eval_guardrails.py` con Spearman ρ | 1-2 h código |
| Añadir queries a `eval_rag_queries.csv` hasta 50 | 1 h manual |

### Bloque C — Verificar antes de escribir §5.3

```bash
# Investigar por qué las 4 configuraciones tienen métricas idénticas
# Luego correr la 5ª configuración (RRF+rerank)
PYTHONPATH=. python evaluation/eval_retrieval_ablation.py --help
```
