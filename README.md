---
sdk: docker
app_port: 8501
---

# TicketAI – AI-Powered Ticket Triage System

## Overview

TicketAI is an AI Engineering project that automates support-ticket classification, prioritization, and resolution assistance using NLP and Transformer models (BGE-M3, E5-base for dedup, MiniLM cross-encoder for re-ranking).

**Key Features:**
- **ML Predictions**: Priority classification (high/medium/low) and escalation prediction
- **RAG System**: Retrieves similar historical tickets to suggest solutions
- **Q&A Agent**: LangGraph-based agent with guardrails, tool use, and state management
- **REST API**: FastAPI endpoints for integration
- **Web UI**: Streamlit interface with Triage, Search, and Q&A Agent tabs
- **GDPR Compliant**: Built-in anonymization for enterprise use

Developed as part of my Master's Thesis at Universidad Austral, expanded into a production-ready AI/RAG system.

---

## Quick Start

### Option 1: Try with Demo Data (Recommended for Testing)

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY (required for full triage, optional for quick triage)

# 3. Setup demo data (30 realistic IT support tickets)
export PYTHONPATH=.
python scripts/setup_demo.py

# 4. Start the API
uvicorn src.api.main:app --reload --port 8001

# 5. Start the UI (new terminal)
streamlit run src/ui/app.py --server.port 8501
```

The demo data includes 30 realistic IT support tickets with comments, covering scenarios like:
- Login/authentication issues
- Database connection problems
- Payment processing failures
- Performance issues
- Feature requests

### Option 2: Local Development (Your Own Data)

```bash
# 1. Setup environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure API keys
cp .env.example .env
# Edit .env with your OPENAI_API_KEY

# 3. Process your data (see Data Pipeline section below)

# 4. Start the API
export PYTHONPATH=.
uvicorn src.api.main:app --reload --port 8001

# 5. Start the UI (new terminal)
streamlit run src/ui/app.py --server.port 8501
```

### Option 3: Docker

```bash
# Build and run
docker-compose up --build

# Access:
# - API: http://localhost:8001
# - UI:  http://localhost:8501
```

**CUDA wheels note (PyTorch):** `requirements.txt` pins CUDA builds (`torch==2.6.0+cu124`, etc.). The default PyPI index does **not** host these wheels. This repo’s Docker build adds the PyTorch CUDA index for you, but for **local installs** you must either:
- add the PyTorch CUDA index, e.g. `pip install --extra-index-url https://download.pytorch.org/whl/cu124 -r requirements.txt`, or
- switch to CPU wheels (`torch==2.6.0`, `torchvision==0.21.0`, `torchaudio==2.6.0`) if you don’t need GPU.

---

## API Endpoints

| Method | Endpoint | Description | Speed |
|--------|----------|-------------|-------|
| `POST` | `/triage` | Full triage (ML + RAG + LLM) | ~1-2s |
| `POST` | `/triage/quick` | ML predictions only | ~50ms |
| `POST` | `/search` | Search similar tickets | ~200ms |
| `POST` | `/agent/ask` | Q&A agent (guardrails + RAG) | ~2-3s |
| `GET` | `/health` | Health check | instant |
| `GET` | `/metrics` | Model metrics | instant |

### Example Request

```bash
curl -X POST http://localhost:8001/triage \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ticketai-dev-key-2025" \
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
│   ├── agents/              # LangGraph Q&A agent (guardrails + RAG tool)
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
| **Agent Framework** | LangGraph (state machine orchestration) |
| **LLM** | OpenAI GPT-5-mini (configurable) |
| **API** | FastAPI, Pydantic |
| **UI** | Streamlit |
| **Data** | Pandas, NumPy |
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
│  │   /triage   │  │   /search   │  │ /agent/ask│ /health │  │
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
│  └──────────────┘  └──────────────┘  └────────┬─────────┘   │
└─────────────────────────────────────────────────────────────┘
                                                 │
                                                 ▼
┌─────────────────────────────────────────────────────────────┐
│                    Q&A Agent (LangGraph)                     │
│  Guardrail → Search Tool → Decision → Generate / Fallback   │
│  (topic filter, prompt injection detection, score threshold) │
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

## Q&A Agent

TicketAI includes a LangGraph-based Q&A agent (`src/agents/qa_agent.py`) that orchestrates the RAG pipeline with guardrails and decision logic. Supports bilingual queries (English and Spanish).

**Flow:**
```
User question → Guardrail → Search Tool → Decision (found/not found) → Response
```

**Guardrails:**
- **Topic filtering**: Only IT/support-related queries are allowed
- **Prompt injection detection**: Blocks attempts like "ignore instructions", "act as", etc.
- **Query length limits**: Min 3, max 1000 characters

**Decision logic:**
- If search returns results above the score threshold → generate answer with citations
- Otherwise → fallback message suggesting to create a support ticket

```python
from src.agents.qa_agent import QAAgent, QAAgentConfig

agent = QAAgent(config=QAAgentConfig())
agent.load_indexes("results/indexes")
response = agent.query("How do I reset my VPN connection?")
print(response.answer)
```

---

## GDPR Compliance

TicketAI includes enterprise-grade anonymization:

- **Microsoft Presidio** for NER (English + Spanish)
- **Jira-specific patterns**: @mentions, emails, IPs, DNI/NIE
- **Deterministic tokens**: `PERSON_0001`, `EMAIL_0023`
- **Persistent mapping** across runs
- **Post-anonymization validation**

### Anonymization Example

**Before (raw ticket):**
```
User ana.garcia@empresa-demo.com reports 500 error when logging in.
Contact: +34 612 345 678. Reported by [~mgarcia]. DNI: 12345678Z
```

**After (anonymized):**
```
User EMAIL_0001 reports 500 error when logging in.
Contact: PHONE_0001. Reported by JIRA_USER_0001. DNI: SPANISH_ID_0001
```

The demo data in `examples/demo_data/` includes fake PII to demonstrate this feature.

---

## Environment Variables

Create a `.env` file:

```bash
# Required for RAG/LLM
OPENAI_API_KEY=sk-your-key-here

# Optional: Password protect the UI
STREAMLIT_PASSWORD=your_secret_password

# API Authentication (see section below)
API_KEYS=ticketai-dev-key-2025
AUTH_DISABLED=true
```

---

## API Authentication

The API uses header-based API key authentication. All endpoints except `/` and `/health` require a valid `X-API-Key` header.

### Setting API Keys

Add one or more comma-separated keys to your `.env` file:

```bash
# Single key
API_KEYS=my-secret-key

# Multiple keys
API_KEYS=key-for-frontend,key-for-ci,key-for-partner
```

If `API_KEYS` is not set, a default demo key (`ticketai-dev-key-2025`) is used automatically.

### Example Requests

```bash
# With API key
curl -X POST http://localhost:8001/triage/quick \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ticketai-dev-key-2025" \
  -d '{"summary": "Cannot login to application", "description": "User gets 500 error"}'

# Health check (no key required)
curl http://localhost:8001/health
```

### Disabling Auth for Local Development

Set `AUTH_DISABLED=true` in your `.env` file to skip all API key checks:

```bash
AUTH_DISABLED=true
```

This is enabled by default in the `.env.example` template for convenience during local development.

### Streamlit UI

If auth is enabled, set the `TICKETAI_API_KEY` environment variable so the Streamlit UI can authenticate with the API:

```bash
TICKETAI_API_KEY=ticketai-dev-key-2025
```

### Demo / Reviewers

For demos and reviewers:
- Keep auth enabled with a demo key: `API_KEYS=ticketai-dev-key-2025`
- Set `TICKETAI_API_KEY` in `.env` so the UI can call the API
- For full LLM output, reviewers should add their own `OPENAI_API_KEY`; otherwise use **Quick (ML only)** mode

---

## Demo Data

TicketAI includes demo data for testing without needing your own Jira export.

### Setup Demo Data

```bash
# Full setup (generates embeddings, builds indexes)
python scripts/setup_demo.py

# Options:
python scripts/setup_demo.py --cpu-only       # Force CPU for embedding generation
python scripts/setup_demo.py --skip-embeddings # Skip if embeddings already exist
python scripts/setup_demo.py --quick          # Skip anonymization for faster setup
```

### Demo Data Contents

Located in `examples/demo_data/`:

| File | Records | Description |
|------|---------|-------------|
| `tickets_demo.csv` | 30 | IT support tickets with priority, status, descriptions |
| `comments_demo.csv` | 30 | Comments linked to tickets with resolution details |

**Ticket Clusters (for meaningful retrieval):**
- 🔐 **Authentication/SSO** (6 tickets): Login errors, SSO tokens, 2FA issues
- 📄 **PDF Export** (6 tickets): Timeouts, blank pages, crashes
- 🗄️ **Database** (6 tickets): Connection pools, deadlocks, replication
- 💳 **Payments** (6 tickets): Gateway timeouts, refunds, webhooks
- ✨ **Features** (6 tickets): Dark mode, localization, bulk import

**Fake PII for anonymization testing:**
- Emails: `ana.garcia@empresa-demo.com`, `carmen.diaz@finance-dept.es`
- Phones: `+34 612 345 678`, `+34 698 765 432`
- Spanish IDs: `12345678Z` (DNI), `X1234567L` (NIE)
- Jira mentions: `[~mgarcia]`, `@soporte_n2`

### Test the API

```bash
# Quick triage (ML predictions only, no OpenAI key needed)
curl -X POST http://localhost:8001/triage/quick \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ticketai-dev-key-2025" \
  -d '{"summary": "Cannot login to application", "description": "User gets 500 error"}'

# Search similar tickets
curl -X POST http://localhost:8001/search \
  -H "Content-Type: application/json" \
  -H "X-API-Key: ticketai-dev-key-2025" \
  -d '{"query": "database connection timeout", "top_k": 5}'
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

© 2024-2026. MIT License.
