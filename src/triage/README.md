# Integrated Ticket Triage System

Complete ticket triage system combining ML predictions, RAG retrieval, and LLM analysis for intelligent support ticket routing and prioritization.

## Overview

The **TicketTriageSystem** integrates three complementary approaches:

1. **Priority Prediction (ML)**: Fast TF-IDF + Logistic Regression classifier predicting ticket priority (high/medium/low)
2. **Escalation Prediction (ML)**: 2-stage classifier determining if ticket should escalate and to which team
3. **RAG Analysis**: Retrieves similar historical tickets and generates LLM-powered reasoning and validation

## Architecture

```
TicketTriageSystem
├── PriorityPredictor (ML)      → Priority: HIGH/MEDIUM/LOW
├── EscalationPredictor (ML)    → Team: Backend/Frontend/DB/etc.
└── RAGPipeline                 → Similar tickets + LLM reasoning
    ├── HybridSearch            → Retrieve similar tickets
    └── LLM Client              → Generate analysis & validate predictions
```

## Quick Start

```python
from src.triage import TicketTriageSystem, TriageConfig
from src.rag import RAGConfig

# Configure
config = TriageConfig(
    rag_config=RAGConfig(...),
    retrieve_similar_tickets=True,
    num_similar_tickets=5,
)

# Initialize
system = TicketTriageSystem(config)
system.load_models(auto_find_latest=True)  # Auto-finds latest trained models
system.load_rag(index_dir="results/indexes")

# Analyze a ticket
result = system.analyze_ticket(
    summary="Dashboard not loading data",
    description="After login, dashboard shows blank screen..."
)

# Use results
print(result.priority)           # PriorityPrediction
print(result.escalation)         # EscalationPrediction
print(result.similar_tickets)    # DataFrame of similar tickets
print(result.reasoning)          # LLM analysis
print(result.recommended_actions)  # Extracted action items

# Format for display
print(result.format_output())
```

## Command Line Demo

### Single Ticket Analysis
```bash
PYTHONPATH=. python scripts/demo_triage_integrated.py \
  "Dashboard not loading data" \
  --description "After login, blank screen appears"
```

### Interactive Mode
```bash
PYTHONPATH=. python scripts/demo_triage_integrated.py --interactive
```

### Quick Mode (ML predictions only, no LLM)
```bash
PYTHONPATH=. python scripts/demo_triage_integrated.py \
  "Server timeout error" --quick
```

### Specify Model Directories
```bash
PYTHONPATH=. python scripts/demo_triage_integrated.py \
  "API not responding" \
  --priority-model results/priority_predictor/run_20260113_134716 \
  --escalation-model results/escalation_predictor/run_20260113_140930
```

## Module Structure

```
src/triage/
├── __init__.py       # Public API exports
├── pipeline.py       # TicketTriageSystem main class
├── models.py         # PriorityPredictor & EscalationPredictor wrappers
├── response.py       # TriageResult, PriorityPrediction, EscalationPrediction
├── prompts.py        # LLM prompt templates for triage
└── README.md         # This file
```

## Key Features

### 1. Fast ML Predictions
- Priority and escalation predictions in ~50ms
- No LLM required for basic triage
- Confidence scores for each prediction

### 2. Context from Similar Tickets
- Retrieves top-N most similar historical tickets
- Uses hybrid search (dense + sparse)
- Provides evidence for predictions

### 3. LLM Analysis & Validation
- Validates ML predictions against historical patterns
- Generates human-readable reasoning
- Extracts actionable next steps
- Optional (can disable for batch processing)

### 4. Flexible Configuration
- Toggle similar ticket retrieval
- Enable/disable LLM analysis
- Configure number of similar tickets
- Auto-find latest models or specify explicitly

### 5. Rich Output Format
```
TICKET TRIAGE ANALYSIS
================================================================================

SUMMARY: Dashboard not loading data
DESCRIPTION: After login, blank screen appears...

PREDICTIONS
  Priority:   🔴 HIGH (87.3%)
  Escalation: ⬆️ ESCALATE to Team-Backend (92.1%)

  Priority breakdown:
    high     ████████████████ 87.3%
    medium   ███ 11.2%
    low      ▌ 1.5%

  Team recommendations:
    Team-Backend    ██████████████████ 92.1%
    Team-Frontend   ██ 5.4%
    Team-DB         ▌ 2.5%

SIMILAR TICKETS (Found 5)
  [1] Ticket #12345 (score: 0.892)
      Dashboard timeout after deployment...
  [2] Ticket #12890 (score: 0.856)
      Data sync failed for dashboard module...

ANALYSIS
This appears to be a backend service issue affecting data synchronization.
Similar tickets were typically high priority and required backend team
intervention. Average resolution time: 2.3 hours.

RECOMMENDED ACTIONS
  1. Escalate immediately to Team-Backend
  2. Check backend service logs for errors
  3. Verify database connectivity and query performance
  4. Reference ticket #12345 for solution pattern

Processing time: 1247ms
================================================================================
```

## API Reference

### TicketTriageSystem

Main class for ticket triage.

**Methods:**
- `load_models(priority_model_dir, escalation_model_dir, auto_find_latest)` - Load ML models
- `load_rag(rag_config, index_dir, sources)` - Load RAG pipeline and indexes
- `analyze_ticket(summary, description, issue_type, project_key, include_reasoning)` - Analyze ticket
- `get_model_metrics()` - Get training metrics from loaded models

### TriageResult

Result object containing all triage information.

**Attributes:**
- `summary: str` - Ticket summary
- `description: str` - Ticket description
- `priority: PriorityPrediction` - Priority prediction
- `escalation: EscalationPrediction` - Escalation prediction
- `similar_tickets: DataFrame` - Similar historical tickets
- `num_similar_tickets: int` - Count of similar tickets
- `reasoning: str` - LLM analysis (optional)
- `recommended_actions: List[str]` - Extracted actions (optional)
- `processing_time_ms: float` - Total processing time

**Methods:**
- `to_dict()` - Convert to dictionary for JSON serialization
- `format_output(include_similar, include_reasoning)` - Format as human-readable text

### PriorityPrediction

Priority prediction result.

**Attributes:**
- `label: str` - Predicted priority (high/medium/low)
- `confidence: float` - Confidence score (0-1)
- `top_k: List[Dict]` - Top-k predictions with probabilities

### EscalationPrediction

Escalation prediction result.

**Attributes:**
- `should_escalate: bool` - Whether to escalate
- `escalate_to_team: str` - Team to escalate to
- `confidence: float` - Confidence score (0-1)
- `p_escalate: float` - Probability of escalation
- `top_k_teams: List[Dict]` - Top-k team predictions

## Performance

Typical processing times on standard hardware:

- **Quick mode (ML only)**: ~50ms
- **With similar tickets**: ~250ms
- **Full analysis (with LLM)**: ~1-2s

For batch processing, use quick mode or disable LLM analysis.

## Integration Examples

### Streamlit App
```python
import streamlit as st
from src.triage import TicketTriageSystem

system = TicketTriageSystem(config)
system.load_models()
system.load_rag()

summary = st.text_input("Ticket Summary")
description = st.text_area("Description")

if st.button("Analyze"):
    result = system.analyze_ticket(summary, description)
    st.write(f"Priority: {result.priority}")
    st.write(f"Escalate to: {result.escalation.escalate_to_team}")
    st.write(result.reasoning)
```

### REST API
```python
from fastapi import FastAPI
from src.triage import TicketTriageSystem

app = FastAPI()
system = TicketTriageSystem(config)
system.load_models()
system.load_rag()

@app.post("/triage")
def triage_ticket(summary: str, description: str):
    result = system.analyze_ticket(summary, description)
    return result.to_dict()
```

### Batch Processing
```python
import pandas as pd
from src.triage import TicketTriageSystem

system = TicketTriageSystem(config)
system.load_models()
# Don't load RAG for speed

tickets = pd.read_csv("new_tickets.csv")
results = []

for _, ticket in tickets.iterrows():
    result = system.analyze_ticket(
        summary=ticket['summary'],
        description=ticket['description'],
        include_reasoning=False  # Skip LLM for speed
    )
    results.append({
        'ticket_id': ticket['id'],
        'priority': result.priority.label,
        'team': result.escalation.escalate_to_team,
    })

pd.DataFrame(results).to_csv("triage_results.csv")
```

## Requirements

- Python 3.10+
- Trained priority and escalation models
- RAG indexes (for similar ticket retrieval)
- LLM API key (for reasoning, optional)

## Training Models

See the standalone predictor scripts:
- [scripts/priority_predictor.py](../../scripts/priority_predictor.py)
- [scripts/escalation_predictor.py](../../scripts/escalation_predictor.py)

## Design Philosophy

This implementation follows **Option 4** from the design discussion:

1. **Library-level integration** - Reusable from anywhere (apps, APIs, scripts)
2. **Clean separation** - ML predictions + RAG are combined, not mixed
3. **Progressive enhancement** - Can use ML only, ML + retrieval, or full analysis
4. **Single entry point** - `analyze_ticket()` does everything
5. **Rich output** - Structured data that can be displayed or processed

Compared to script-level integration (like `demo_triage_rag.py`), this provides:
- Better code reuse
- Cleaner API
- Easier testing
- Professional architecture
