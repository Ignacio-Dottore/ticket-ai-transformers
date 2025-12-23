# 🎫 TicketAI – Transformer-Based Ticket Management Optimization

## 🌍 Overview / Descripción general

**EN:**
TicketAI is an AI Engineering project that automates support-ticket classification, prioritization, and resolution assistance using NLP and Transformer models (e.g., BGE-M3, DistilBERT, Llama).
It reduces resolution time, improves classification accuracy, and increases consistency in digital service organizations.
Developed originally as part of my Master's Thesis at Universidad Austral, it has been expanded into a full real-world AI/RAG system.

**ES:**
TicketAI es un proyecto de Ingeniería en IA que automatiza la clasificación, priorización y asistencia en la resolución de tickets de soporte utilizando modelos de NLP y Transformers (como BGE-M3, DistilBERT, Llama).
Reduce tiempos de resolución, mejora la precisión de clasificación y aumenta la consistencia del soporte.
Se desarrolló inicialmente como mi Tesis de Maestría en Ingeniería en Datos (Universidad Austral) y luego evolucionó a un sistema RAG completo.

---

## 🎯 Goals / Objetivos

**EN**
- Automate ticket classification and escalation
- Retrieve similar historical cases and comments
- Suggest resolutions using Retrieval-Augmented Generation (RAG)
- Reduce resolution time by at least 30%
- Provide consistent, reproducible support workflows

**ES**
- Automatizar la clasificación y escalamiento de tickets
- Recuperar casos históricos y comentarios relevantes
- Sugerir posibles soluciones mediante RAG
- Reducir el tiempo medio de resolución en 30%
- Aumentar la consistencia y reproducibilidad del soporte

---

## 🧠 Tech Stack / Tecnologías utilizadas

| Area / Área      | Tools / Herramientas                                    |
|------------------|---------------------------------------------------------|
| Programming      | Python 3.10, Poetry/pip                                 |
| NLP / ML         | PyTorch, SentenceTransformers (BGE-M3), HuggingFace     |
| Vector Search    | FAISS or pgvector                                       |
| Data             | Pandas, NumPy, Polars                                   |
| Evaluation       | scikit-learn, custom metrics                            |
| Orchestration    | Config-driven pipelines (src/pipeline/*, scripts/run_*) |
| Deployment       | FastAPI / Streamlit (optional UI)                       |
| Anonymization    | Microsoft Presidio + custom Jira rules (GDPR)           |

---

## 🧱 Project Structure / Estructura del proyecto

```
TicketAI
├── config/                      # YAML configs: cleaning, dedup, embeddings, indexes, RAG
├── data/
│   ├── raw/                     # raw tickets/comments (not committed)
│   └── processed/               # cleaned + anonymized datasets
├── docs/                        # extra documentation (e.g., anonymization)
├── scripts/                     # CLI entry points (run_* and demos)
├── src/
│   ├── pipeline/                # cleaning, dedup, narrative builder, embeddings
│   ├── retrieval/               # hybrid search + indexes
│   ├── rag/                     # RAG pipeline (context builder, prompts, LLM client)
│   └── utils/                   # config loader, anonymizer, helpers
├── results/
│   ├── dedup/
│   ├── narratives/
│   ├── embeddings/
│   └── indexes/
└── README.md
```

All pipeline steps are reproducible and config-driven through YAML.

---

## 🧩 Pipeline Architecture / Arquitectura del pipeline

Below is the full architecture, including GDPR anonymization and hybrid RAG retrieval.

```mermaid
flowchart TD
    A[Raw Data<br/>tickets.csv, comments.csv, PDFs] --> B[Cleaning & Normalization]
    B --> C[GDPR Anonymization<br/>Presidio + Regex<br/>Deterministic Mapping]
    C --> D[Semantic Deduplication<br/>Near-Duplicates]
    D --> E[Narrative Builder<br/>Summary + Description + Chronological Comments]
    E --> F[Embeddings<br/>Tickets / Comments / Docs → .npy]
    F --> G[Hybrid Indexes<br/>FAISS + BM25]
    G --> H[RAG Layer<br/>Answer synthesis + citations]
```

**📜 ASCII fallback (if Mermaid can't render)**
```
RAW DATA → Cleaning → GDPR Anonymization → Deduplication
        → Narrative Builder → Embeddings → Hybrid Indexes → RAG
```

---

## 🛡️ GDPR-Safe Data Pipeline / Canalización compatible con GDPR

TicketAI includes a professional-grade anonymization layer, required for real enterprise environments.

**✔ Features**
- **Microsoft Presidio** (English + Spanish models)
- **Jira-specific patterns**
  - Slack mentions (`@user`)
  - Emails, IPs, URLs, phone numbers
- **Deterministic pseudonym tokens:**
  - `PERSON_0001`
  - `EMAIL_0023`
  - `USER_0012`
- **Persistent mapping** across runs
- **Audit logs** with statistics
- **Post-anonymization validation** (PII leakage check)

See `docs/ANONYMIZATION.md` for installation and validation guidance.

---

## 🚀 Quick Start / Inicio rápido

### 1️⃣ Install environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2️⃣ Configure environment (recommended)
Most scripts import from `src/`, so run from the repo root with `PYTHONPATH=.`:

```bash
export PYTHONPATH=.
```

### 3️⃣ Configure API keys (for RAG)
```bash
cp .env.example .env
# edit .env and set your real keys
set -a; source .env; set +a
```

**Security note:** keep secrets in `.env` / environment variables (do not commit). `config/rag.yaml` should not contain real keys.

### 4️⃣ Run the full data pipeline
All paths are controlled by the YAML files in `config/`.

**Step 1 — Clean raw tickets**
```bash
python scripts/run_tickets_cleaning.py --config config/tickets_cleaning.yaml
```

**Step 2 — Clean raw comments**
```bash
python scripts/run_comments_cleaning.py --config config/comments_cleaning.yaml
```

**Step 3 — Deduplicate tickets**
```bash
python scripts/run_tickets_dedup.py --config config/dedup_tickets.yaml
```

**Step 4 — Deduplicate comments**
```bash
python scripts/run_comments_dedup.py --config config/dedup_comments.yaml
```

**Step 5 — Prepare narratives (with GDPR anonymization)**
```bash
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml
```

**Step 6 — Create embeddings**
```bash
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml
python scripts/run_embed_comments.py --config config/embed_comments.yaml
python scripts/run_embed_docs.py --config config/embed_docs.yaml
```

### 5️⃣ Build hybrid retrieval indexes (FAISS + BM25)
```bash
python scripts/run_build_hybrid_indexes.py --config config/build_indexes.yaml --sources docs tickets
```

If you also want `comments`, add it to `--sources` (it can require significant RAM).

### 6️⃣ Run the interactive demos
**Hybrid search (retrieval-only):**
```bash
python scripts/demo_hybrid_search.py --interactive
```

**RAG (retrieval + LLM with citations):**
```bash
python scripts/demo_rag.py --interactive --sources docs tickets
```

---

## 📦 Outputs / Salidas principales

Exact filenames and locations are config-driven (see `config/*.yaml`). Typical outputs:

**Cleaned datasets**
- `data/processed/tickets_clean.csv`
- `data/processed/comments_clean.csv`

**Deduplication**
- `results/dedup/tickets_clean_deduped.csv`
- `results/dedup/comments_clean_deduped.csv`

**Narratives**
- `results/narratives/tickets_narratives.csv`
- `results/narratives/comments_narratives.csv`
- `results/tickets_hybrid_final.csv`

**Embeddings**
- `results/embeddings/ticket_embeddings.npy`, `results/embeddings/comment_embeddings.npy`, `results/embeddings/doc_embeddings.npy`
- `results/embeddings/*_records_metadata.csv`

**Hybrid indexes**
- `results/indexes/*_dense.index` (FAISS)
- `results/indexes/*_sparse.pkl` (BM25)
- `results/indexes/*_metadata.parquet`

---

## 🔍 Example Use Cases / Casos de uso

- Predict classification and priority of new tickets
- Retrieve similar past incidents + resolutions
- Suggest responses via RAG
- Identify duplicates
- Extract insights from support history

---

## 📚 More Docs

- `PIPELINE_USAGE.md` - pipeline step-by-step
- `README_HYBRID_RETRIEVAL.md` - hybrid retrieval details
- `README_RAG.md` - RAG pipeline usage and prompt types
- `docs/ANONYMIZATION.md` - GDPR anonymization system

---

## 📊 Results / Métricas

*(Replace with your metrics once available.)*

Example placeholders:
- 95%+ deduplication precision
- Reduced narrative noise after GDPR cleaning
- Improved classification accuracy
- Faster retrieval using hybrid indexes

---

## 📚 Credits

**Developed by Ignacio Dottore**
Master in Data Science - Universidad Austral
Supervised by Prof. Dr. Hernán Merlino
© 2024-2025. MIT License.
