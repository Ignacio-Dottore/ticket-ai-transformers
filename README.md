# TicketAI – AI-Powered Ticket Triage System

## Overview

TicketAI is an AI Engineering project that automates support-ticket classification, prioritization, and resolution assistance using NLP and Transformer models (BGE-M3, DistilBERT).

**Key Features:**
- **ML Predictions**: Priority classification (high/medium/low) and escalation prediction
- **RAG System**: Retrieves similar historical tickets to suggest solutions
- **REST API**: FastAPI endpoints for integration
- **Web UI**: Streamlit interface for end users
- **GDPR Compliant**: Built-in anonymization for enterprise use

Developed as part of my Master's Thesis at Universidad Austral, expanded into a production-ready AI/RAG system.

---

## Quick Start

### Option 1: Local Development

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# 3. Start the API
export PYTHONPATH=.
uvicorn src.api.main:app --reload --port 8001

# 4. Start the UI (new terminal)
streamlit run src/ui/app.py --server.port 8501
```

### Option 2: Docker

```bash
# Build and run
docker-compose up --build

# Access:
# - API: http://localhost:8001
# - UI:  http://localhost:8501
```

---

## API Endpoints

| Method | Endpoint | Description | Speed |
|--------|----------|-------------|-------|
| `POST` | `/triage` | Full triage (ML + RAG + LLM) | ~1-2s |
| `POST` | `/triage/quick` | ML predictions only | ~50ms |
| `POST` | `/search` | Search similar tickets | ~200ms |
| `GET` | `/health` | Health check | instant |
| `GET` | `/metrics` | Model metrics | instant |

### Example Request

```bash
curl -X POST http://localhost:8001/triage \
  -H "Content-Type: application/json" \
  -d '{"summary": "Cannot login to application", "description": "User gets 500 error"}'
```

### Example Response

```json
{
  "priority": {
    "label": "high",
    "confidence": 0.85
  },
  "escalation": {
    "should_escalate": true,
    "team": "backend-team",
    "confidence": 0.72
  },
  "num_similar_tickets": 5,
  "reasoning": "Based on similar incidents, this appears to be an authentication service issue...",
  "recommended_actions": [
    "Check authentication service logs",
    "Verify database connectivity"
  ]
}
```

---

## Project Structure

```
TicketAI/
├── src/
│   ├── api/                 # FastAPI REST API
│   ├── ui/                  # Streamlit web interface
│   ├── triage/              # ML triage system (priority + escalation)
│   ├── rag/                 # RAG pipeline (retrieval + LLM)
│   ├── retrieval/           # Hybrid search (FAISS + BM25)
│   ├── pipeline/            # Data processing pipeline
│   └── utils/               # Anonymization, config helpers
├── config/                  # YAML configuration files
├── scripts/                 # CLI scripts and demos
├── results/                 # Models, embeddings, indexes
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Tech Stack

| Layer | Technologies |
|-------|--------------|
| **ML/NLP** | PyTorch, SentenceTransformers (BGE-M3), scikit-learn |
| **Vector Search** | FAISS (dense), BM25 (sparse) |
| **LLM** | OpenAI GPT-4o-mini (configurable) |
| **API** | FastAPI, Pydantic |
| **UI** | Streamlit |
| **Data** | Pandas, NumPy, Polars |
| **Anonymization** | Microsoft Presidio |
| **Deployment** | Docker, docker-compose |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        Streamlit UI                         │
│                    (localhost:8501)                         │
└─────────────────────────┬───────────────────────────────────┘
                          │
                          ▼
┌─────────────────────────────────────────────────────────────┐
│                       FastAPI                               │
│                    (localhost:8001)                         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐  │
│  │   /triage   │  │   /search   │  │  /health  /metrics  │  │
│  └──────┬──────┘  └──────┬──────┘  └─────────────────────┘  │
└─────────┼────────────────┼──────────────────────────────────┘
          │                │
          ▼                ▼
┌─────────────────────────────────────────────────────────────┐
│                   Triage System                             │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │   Priority   │  │  Escalation  │  │       RAG        │   │
│  │  Predictor   │  │  Predictor   │  │    Pipeline      │   │
│  │  (TF-IDF +   │  │  (2-stage    │  │  (Hybrid Search  │   │
│  │   LogReg)    │  │   LogReg)    │  │   + LLM)         │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
          │                │                    │
          ▼                ▼                    ▼
┌─────────────────────────────────────────────────────────────┐
│                     Data Layer                              │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐   │
│  │  ML Models   │  │ FAISS Index  │  │   BM25 Index     │   │
│  │  (.joblib)   │  │  (80K+ docs) │  │   (keywords)     │   │
│  └──────────────┘  └──────────────┘  └──────────────────┘   │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Pipeline

Run the full pipeline to process your ticket data:

```bash
# 1. Clean tickets and comments
python scripts/run_tickets_cleaning.py --config config/tickets_cleaning.yaml
python scripts/run_comments_cleaning.py --config config/comments_cleaning.yaml

# 2. Deduplicate
python scripts/run_tickets_dedup.py --config config/dedup_tickets.yaml

# 3. Build narratives with GDPR anonymization
python scripts/run_prepare_narratives.py --config config/prepare_narratives.yaml

# 4. Generate embeddings
python scripts/run_embed_tickets.py --config config/embed_tickets.yaml

# 5. Build hybrid indexes
python scripts/run_build_hybrid_indexes.py --config config/build_indexes.yaml --sources tickets
```

---

## ML Models

### Priority Predictor
- **Task**: Classify priority (high/medium/low)
- **Model**: TF-IDF + Logistic Regression
- **Features**: summary + description + issue_type

### Escalation Predictor (2-stage)
- **Stage 1**: Should escalate? (binary)
- **Stage 2**: Which team? (multi-class)
- **Model**: TF-IDF + Logistic Regression

### Train Models

```bash
# Train priority model
python scripts/priority_predictor.py train \
  --input-csv results/tickets_hybrid_final.csv \
  --text-cols summary description \
  --label-col priority_name

# Train escalation model
python scripts/escalation_predictor.py train \
  --input-csv results/tickets_hybrid_final.csv
```

---

## GDPR Compliance

TicketAI includes enterprise-grade anonymization:

- **Microsoft Presidio** for NER (English + Spanish)
- **Jira-specific patterns**: @mentions, emails, IPs
- **Deterministic tokens**: `PERSON_0001`, `EMAIL_0023`
- **Persistent mapping** across runs
- **Post-anonymization validation**

---

## Environment Variables

Create a `.env` file:

```bash
# Required for RAG/LLM
OPENAI_API_KEY=sk-your-key-here

# Optional: Password protect the UI
STREAMLIT_PASSWORD=your_secret_password
```

---

## Demo Scripts

```bash
# Interactive triage demo
python scripts/demo_triage_integrated.py --interactive

# Hybrid search only
python scripts/demo_hybrid_search.py --interactive

# RAG with citations
python scripts/demo_rag.py --interactive --sources tickets
```

---

## Credits

**Developed by Ignacio Dottore**
Master in Data Science - Universidad Austral
Supervised by Prof. Dr. Hernán Merlino

© 2024-2025. MIT License.
