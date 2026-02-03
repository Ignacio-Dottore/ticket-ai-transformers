"""
FastAPI REST API for TicketAI Triage System

Endpoints:
- POST /triage         - Full triage (ML + RAG + LLM analysis)
- POST /triage/quick   - Quick triage (ML only, ~50ms)
- POST /search         - Search similar tickets/docs
- GET  /health         - Health check
- GET  /metrics        - Model metrics
"""

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from src.api.auth import verify_api_key
from src.agents import QAAgent, QAAgentConfig
from src.triage.pipeline import TicketTriageSystem, TriageConfig
from src.rag.pipeline import RAGConfig
from src.rag.llm_client import LLMConfig, LLMProvider
from src.retrieval.hybrid_search import HybridConfig

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Rate limiter
limiter = Limiter(key_func=get_remote_address)

# Global triage system (loaded on startup)
triage_system: Optional[TicketTriageSystem] = None
qa_agent: Optional[QAAgent] = None


# ============== Pydantic Models ==============

class TicketRequest(BaseModel):
    """Request model for ticket triage."""
    summary: str = Field(..., description="Ticket summary", min_length=3, max_length=500)
    description: str = Field("", description="Ticket description", max_length=10000)
    issue_type: Optional[str] = Field(None, description="Issue type (Bug, Task, etc.)", max_length=50)
    project_key: Optional[str] = Field(None, description="Project key", max_length=20)
    include_reasoning: bool = Field(True, description="Include LLM analysis")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "summary": "Cannot login to application",
                    "description": "User reports 500 error when trying to login",
                    "issue_type": "Bug",
                    "include_reasoning": True
                }
            ]
        }
    }


class PriorityResponse(BaseModel):
    """Priority prediction response."""
    label: str
    confidence: float
    top_k: list[dict]


class EscalationResponse(BaseModel):
    """Escalation prediction response."""
    should_escalate: bool
    team: str
    confidence: float
    p_escalate: float
    top_k_teams: list[dict]


class PhaseInfo(BaseModel):
    """Timing info for a single triage phase."""
    name: str
    label: str
    time_ms: float


class SimilarTicketInfo(BaseModel):
    """A similar ticket returned by RAG retrieval."""
    id: str
    score: float
    text_preview: str
    priority: Optional[str] = None
    status: Optional[str] = None


class TriageResponse(BaseModel):
    """Full triage response."""
    summary: str
    description: str
    priority: PriorityResponse
    escalation: EscalationResponse
    num_similar_tickets: int
    similar_tickets: list[SimilarTicketInfo] = []
    reasoning: Optional[str]
    recommended_actions: Optional[list[str]]
    processing_time_ms: float
    phases: list[PhaseInfo] = []


class QuickTriageResponse(BaseModel):
    """Quick triage response (ML only)."""
    priority: str
    priority_confidence: float
    should_escalate: bool
    escalate_to: str
    escalate_confidence: float
    processing_time_ms: float


class SearchRequest(BaseModel):
    """Search request model."""
    query: str = Field(..., min_length=3, max_length=1000)
    top_k: int = Field(5, ge=1, le=20)
    sources: Optional[list[str]] = Field(None, description="Sources to search: tickets, docs, comments", max_length=10)


class SearchResult(BaseModel):
    """Individual search result."""
    source: str
    score: float
    text_preview: str
    metadata: dict


class SearchResponse(BaseModel):
    """Search response."""
    query: str
    count: int
    results: list[dict]


class AgentRequest(BaseModel):
    """Request for the Q&A agent."""
    question: str = Field(..., description="Question to ask the agent", min_length=3, max_length=1000)

    model_config = {
        "json_schema_extra": {
            "examples": [
                {"question": "¿Cómo reseteo mi contraseña de SAP?"},
                {"question": "How do I fix a VPN connection error?"},
            ]
        }
    }


class AgentCitation(BaseModel):
    """Citation from agent response."""
    source: str
    id: str
    text_preview: str


class AgentResponse(BaseModel):
    """Response from the Q&A agent."""
    question: str
    answer: str
    context_found: bool
    citations: Optional[list[AgentCitation]] = None
    search_results_count: int


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: dict
    rag_loaded: bool


# ============== Lifespan (Startup/Shutdown) ==============

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    global triage_system

    logger.info("=" * 50)
    logger.info("Starting TicketAI API...")
    logger.info("=" * 50)

    # Configure RAG (supports OLLAMA via env vars)
    llm_provider_str = os.getenv("LLM_PROVIDER", "openai")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_provider = LLMProvider(llm_provider_str)

    rag_config = RAGConfig(
        llm_config=LLMConfig(
            provider=llm_provider,
            model=llm_model,
            temperature=0.1,  # Low for factual answers
            max_tokens=1000,
        ),
        hybrid_config=HybridConfig(
            top_k=10,
            sources=["tickets", "docs"],
        ),
    )

    # Initialize triage system
    config = TriageConfig(
        rag_config=rag_config,
        num_similar_tickets=5,
        include_llm_analysis=True,
        extract_actions=True,
    )

    triage_system = TicketTriageSystem(config)

    # Load ML models
    logger.info("Loading ML models...")
    try:
        triage_system.load_models(auto_find_latest=True)
        logger.info("ML models loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load ML models: {e}")

    # Load RAG indexes
    logger.info("Loading RAG indexes...")
    try:
        triage_system.load_rag(sources=["tickets", "docs"])
        logger.info("RAG indexes loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load RAG indexes: {e}")

    # Initialize Q&A Agent (shares RAG pipeline with triage system)
    global qa_agent
    logger.info("Initializing Q&A Agent...")
    try:
        agent_config = QAAgentConfig(rag_config=rag_config)
        qa_agent = QAAgent(
            config=agent_config,
            rag_pipeline=triage_system.rag_pipeline,  # Share the loaded pipeline
        )
        logger.info("Q&A Agent initialized successfully")
    except Exception as e:
        logger.warning(f"Could not initialize Q&A Agent: {e}")

    logger.info("=" * 50)
    logger.info("TicketAI API ready!")
    logger.info("=" * 50)

    yield

    logger.info("Shutting down TicketAI API...")


# ============== FastAPI App ==============

app = FastAPI(
    title="TicketAI API",
    description="""
AI-powered ticket triage system combining:
- **ML Predictions**: Priority and escalation classification
- **RAG**: Similar ticket retrieval using hybrid search
- **LLM Analysis**: AI-generated reasoning and recommendations

## Quick Start

1. **Full Triage** (`POST /triage`): Get complete analysis with ML predictions, similar tickets, and AI reasoning (~1-2s)
2. **Quick Triage** (`POST /triage/quick`): Get ML predictions only (~50ms)
3. **Search** (`POST /search`): Find similar tickets/documents
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Rate limiter setup
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# CORS middleware for frontend integration
CORS_ORIGINS = [
    origin.strip()
    for origin in os.getenv("CORS_ORIGINS", "http://localhost:8501").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key"],
)


# ============== Endpoints ==============

@app.get("/", tags=["Info"])
@limiter.limit("60/minute")
async def root(request: Request):
    """API root - basic info."""
    return {
        "name": "TicketAI API",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse, tags=["Info"])
@limiter.limit("60/minute")
async def health_check(request: Request):
    """
    Check API health and model status.

    Returns status of ML models and RAG pipeline.
    """
    if triage_system is None:
        return HealthResponse(
            status="initializing",
            models_loaded={"priority": False, "escalation": False},
            rag_loaded=False,
        )

    return HealthResponse(
        status="ok",
        models_loaded={
            "priority": triage_system.priority_predictor is not None,
            "escalation": triage_system.escalation_predictor is not None,
        },
        rag_loaded=triage_system.rag_pipeline is not None,
    )


@app.post("/triage", response_model=TriageResponse, tags=["Triage"], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def triage_ticket(request: Request, ticket: TicketRequest):
    """
    Full ticket triage analysis.

    Combines:
    - ML predictions (priority + escalation)
    - RAG retrieval (similar tickets)
    - LLM analysis (reasoning + recommended actions)

    Response time: ~1-2 seconds
    """
    if triage_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        result = await asyncio.to_thread(
            triage_system.analyze_ticket,
            summary=ticket.summary,
            description=ticket.description,
            issue_type=ticket.issue_type,
            project_key=ticket.project_key,
            include_reasoning=ticket.include_reasoning,
        )

        return TriageResponse(
            summary=result.summary,
            description=result.description,
            priority=PriorityResponse(
                label=result.priority.label,
                confidence=result.priority.confidence,
                top_k=result.priority.top_k,
            ),
            escalation=EscalationResponse(
                should_escalate=result.escalation.should_escalate,
                team=result.escalation.escalate_to_team,
                confidence=result.escalation.confidence,
                p_escalate=result.escalation.p_escalate,
                top_k_teams=result.escalation.top_k_teams,
            ),
            num_similar_tickets=result.num_similar_tickets,
            similar_tickets=[
                SimilarTicketInfo(
                    id=str(t["id"]),
                    score=t["score"],
                    text_preview=t["text_preview"],
                    priority=t.get("priority"),
                    status=t.get("status"),
                )
                for t in result.similar_tickets_data
            ],
            reasoning=result.reasoning,
            recommended_actions=result.recommended_actions,
            processing_time_ms=result.processing_time_ms,
            phases=[
                PhaseInfo(name=p["name"], label=p["label"], time_ms=p["time_ms"])
                for p in result.phases
            ],
        )

    except Exception as e:
        logger.error(f"Triage error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred while processing the triage request")


@app.post("/triage/quick", response_model=QuickTriageResponse, tags=["Triage"], dependencies=[Depends(verify_api_key)])
@limiter.limit("60/minute")
async def triage_quick(request: Request, ticket: TicketRequest):
    """
    Quick ticket triage (ML predictions only).

    Skips RAG retrieval and LLM analysis for faster response.

    Response time: ~50ms
    """
    if triage_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    try:
        result = await asyncio.to_thread(
            triage_system.analyze_ticket,
            summary=ticket.summary,
            description=ticket.description,
            issue_type=ticket.issue_type,
            project_key=ticket.project_key,
            include_reasoning=False,
        )

        return QuickTriageResponse(
            priority=result.priority.label,
            priority_confidence=result.priority.confidence,
            should_escalate=result.escalation.should_escalate,
            escalate_to=result.escalation.escalate_to_team,
            escalate_confidence=result.escalation.confidence,
            processing_time_ms=result.processing_time_ms,
        )

    except Exception as e:
        logger.error(f"Quick triage error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred while processing the quick triage request")


@app.post("/search", response_model=SearchResponse, tags=["Search"], dependencies=[Depends(verify_api_key)])
@limiter.limit("60/minute")
async def search_similar(request: Request, search: SearchRequest):
    """
    Search for similar tickets/documents.

    Uses hybrid search (semantic + keyword) to find relevant content.
    """
    if triage_system is None or triage_system.rag_pipeline is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    try:
        results = await asyncio.to_thread(
            triage_system.rag_pipeline.get_retrieval_only,
            query=search.query,
            top_k=search.top_k,
            sources=search.sources,
        )

        # Convert DataFrame to list of dicts
        results_list = []
        for _, row in results.iterrows():
            results_list.append({
                "source": row.get("source", "unknown"),
                "score": float(row.get("score", 0)),
                "id": row.get("id", row.get("ticket_id", row.get("doc_id", "N/A"))),
                "text_preview": str(row.get("full_narrative",
                                   row.get("clean_text",
                                   row.get("body_clean", ""))))[:200],
                "metadata": {
                    k: v for k, v in row.to_dict().items()
                    if k not in ["full_narrative", "clean_text", "body_clean", "score", "source"]
                    and not (isinstance(v, float) and v != v)  # Exclude NaN
                }
            })

        return SearchResponse(
            query=search.query,
            count=len(results_list),
            results=results_list,
        )

    except Exception as e:
        logger.error(f"Search error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred while processing the search request")


@app.get("/metrics", tags=["Info"], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def get_metrics(request: Request):
    """
    Get model training metrics.

    Returns accuracy, F1 scores, and other metrics from model training.
    """
    if triage_system is None:
        raise HTTPException(status_code=503, detail="System not initialized")

    return triage_system.get_model_metrics()


@app.post("/agent/ask", response_model=AgentResponse, tags=["Agent"], dependencies=[Depends(verify_api_key)])
@limiter.limit("30/minute")
async def agent_ask(request: Request, agent_request: AgentRequest):
    """
    Ask a question to the Q&A Agent.

    The agent uses RAG to search for relevant information and generates
    an answer based on the retrieved context. If no relevant context is
    found, it will offer to create a support ticket.

    This endpoint demonstrates the LangGraph agent pattern:
    - Tool usage (hybrid search)
    - Decision making (found context vs. not found)
    - State management across steps
    """
    if qa_agent is None:
        raise HTTPException(status_code=503, detail="Q&A Agent not initialized")

    try:
        result = await asyncio.to_thread(
            qa_agent.query,
            question=agent_request.question,
        )

        # Format citations if present
        citations = None
        if result.citations:
            citations = [
                AgentCitation(
                    source=c.get("source", "unknown"),
                    id=str(c.get("id", c.get("ticket_id", c.get("doc_id", "N/A")))),
                    text_preview=str(c.get("text", c.get("full_narrative", "")))[:200],
                )
                for c in result.citations
            ]

        return AgentResponse(
            question=result.query,
            answer=result.answer,
            context_found=result.context_found,
            citations=citations,
            search_results_count=result.search_results_count,
        )

    except Exception as e:
        logger.error(f"Agent error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="An error occurred while processing the agent request")


# ============== Run with: uvicorn src.api.main:app --reload ==============

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
