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
├── config/                      # YAML configs for cleaning, dedup, embeddings, anonymization
├── data/
│   ├── raw/                     # raw tickets, comments, PDFs (not committed)
│   ├── processed/               # cleaned + anonymized datasets
│   └── dedup/                   # semantic deduplication results
├── notebooks/                   # EDA + reporting
├── scripts/                     # run_* CLI entry points
├── src/
│   ├── pipeline/                # cleaning, dedup, narrative builder, embeddings
│   └── utils/                   # config loader, anonymizer, helpers
├── results/
│   ├── narratives/              # ticket narratives + comment datasets
│   ├── embeddings/              # .npy embeddings + metadata
│   └── metrics/                 # evaluation results
└── README.md
```

All pipeline steps are reproducible and config-driven through YAML.

---

## 🧩 Pipeline Architecture / Arquitectura del pipeline

Below is the full architecture, including GDPR anonymization and multi-vector RAG retrieval.

```mermaid
flowchart TD
    A[Raw Data<br/>tickets.csv, comments.csv, PDFs] --> B[Cleaning & Normalization]
    B --> C[GDPR Anonymization<br/>Presidio + Regex<br/>Deterministic Mapping]
    C --> D[Semantic Deduplication<br/>BGE-M3 Near-Duplicates]
    D --> E[Narrative Builder<br/>Summary + Description + Chronological Comments]
    E --> F[Embeddings<br/>Tickets / Comments / Docs<br/>BGE-M3 → .npy]
    F --> G[Vector Database<br/>FAISS or pgvector<br/>Ticket + Comment + Doc Indexes]
    G --> H[RAG Layer<br/>Answer synthesis<br/>Classification, escalation, suggestions]
```

**📜 ASCII fallback (if Mermaid can't render)**
```
RAW DATA → Cleaning → GDPR Anonymization → Deduplication
        → Narrative Builder → Embeddings → Vector DB → RAG Reasoning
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

**Your employers will love this.** It demonstrates:
- Security awareness
- Enterprise readiness
- Awareness of legal constraints

---

## 🚀 Quick Start / Inicio rápido

### 1️⃣ Install environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2️⃣ Run the full pipeline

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

**Step 6 — Embed ticket narratives**
```bash
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml
```

**Step 7 — Embed comments**
```bash
python scripts/run_embed_comments.py --config config/embed_comments.yaml
```

**Step 8 — Embed documentation**
```bash
python scripts/run_embed_docs.py --config config/embed_docs.yaml
```

---

## 📦 Outputs / Salidas principales

**Cleaned datasets**
- `tickets_clean.csv`
- `comments_clean.csv`

**Deduplication**
- `tickets_deduped.csv`
- `comments_deduped.csv`
- similarity reports, removed pairs

**Narrative construction**
- `tickets_narratives.csv`
- `comments_narrative.csv`
- `tickets_hybrid_final.csv`

**Embeddings**
- `ticket_embeddings.npy`
- `comment_embeddings.npy`
- `docs_embeddings.npy`
- `*.json` metadata files (model, dim, run id, timestamp)

---

## 🔍 Example Use Cases / Casos de uso

- Predict classification and priority of new tickets
- Retrieve similar past incidents + resolutions
- Suggest responses via RAG
- Identify duplicates
- Extract insights from support history

---

## 📊 Results / Métricas

*(Replace with your metrics once available.)*

Example placeholders:
- 95%+ deduplication precision
- Reduced narrative noise by 40% after GDPR cleaning
- Improved classification accuracy from 68% → 82%
- 10× faster retrieval using FAISS GPU indexes

---

## 📚 Credits

**Developed by Ignacio Dottore**
Master in Data Science - Universidad Austral
Supervised by Prof. Dr. Hernán Merlino
© 2024-2025. MIT License.
