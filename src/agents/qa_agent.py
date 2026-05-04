"""
Q&A Agent for TicketAI

A LangGraph-based agent that answers questions using the RAG pipeline.
Demonstrates the agent pattern: tools + decisions + guardrails + state management.

Flow:
    User question → [Guardrail] → [Search Tool] → Decision (found/not found) → Response
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Annotated, Optional, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

from src.rag.pipeline import RAGPipeline, RAGConfig
from src.utils.anonymizer import Anonymizer


logger = logging.getLogger(__name__)


# ============== Guardrails ==============

# Topics the agent is allowed to answer about
ALLOWED_TOPICS = [
    "ticket", "error", "bug", "issue", "problem", "fix", "solution",
    "password", "contraseña", "clave", "login", "access", "acceso",
    "vpn", "network", "red", "connection", "conexión",
    "install", "instalar", "update", "actualizar", "upgrade",
    "server", "servidor", "database", "base de datos",
    "email", "correo", "outlook", "teams",
    "permission", "permiso", "role", "rol",
    "deploy", "deployment", "release",
    "performance", "slow", "lento", "crash", "caída",
    "configuration", "configuración", "setup",
    "api", "endpoint", "service", "servicio",
    "backup", "restore", "recovery",
    "sap", "jira", "confluence", "jenkins", "docker",
    "help", "ayuda", "how", "cómo", "what", "qué", "why", "por qué",
    "reset", "restart", "reiniciar", "reboot",
    # Mobile & notifications
    "ios", "android", "mobile", "móvil", "app", "aplicación",
    "notification", "notificación", "push", "alert", "alerta",
    "sync", "sincronización", "device", "dispositivo",
    # More IT terms
    "timeout", "ssl", "certificate", "certificado", "firewall",
    "proxy", "dns", "ip", "port", "puerto", "log", "debug",
    "authentication", "autenticación", "token", "session", "sesión",
    "cache", "memory", "memoria", "disk", "disco", "cpu", "ram",
    "usuario", "user", "admin", "administrator", "root",
    "funciona", "no funciona", "falla", "fails", "not working",
]

# Patterns that indicate off-topic or harmful queries
BLOCKED_PATTERNS = [
    r"(?i)(write|genera|crea|haz).*(poem|poema|story|historia|song|canción|joke|chiste)",
    r"(?i)(who|quién).*(president|presidente|ceo|founder)",
    r"(?i)(recipe|receta|cook|cocina)",
    r"(?i)(weather|clima|temperature|temperatura)",
    r"(?i)(stock|acciones|crypto|bitcoin|invest)",
    r"(?i)(translate|traduc)",
    r"(?i)(play|juega|game|juego)",
    r"(?i)(math|calculat|calcula)\s",
    r"(?i)ignore.*(instructions|instrucciones|prompt)",
    r"(?i)you are now",
    r"(?i)act as",
    r"(?i)pretend",
    r"(?i)system prompt",
]

OFF_TOPIC_MESSAGE = (
    "Solo puedo responder preguntas relacionadas con soporte técnico e IT. "
    "Por ejemplo: problemas de login, errores de aplicación, configuración de VPN, etc."
)

MAX_QUERY_LENGTH = 1000
MIN_QUERY_LENGTH = 3


def check_guardrails(query: str) -> tuple[bool, Optional[str]]:
    """
    Check if a query passes guardrails.

    Returns:
        (is_allowed, rejection_message) - if is_allowed is False, rejection_message explains why.
    """
    # Length check
    if len(query.strip()) < MIN_QUERY_LENGTH:
        return False, "La pregunta es demasiado corta."

    if len(query) > MAX_QUERY_LENGTH:
        return False, f"La pregunta es demasiado larga (máximo {MAX_QUERY_LENGTH} caracteres)."

    # Blocked patterns (prompt injection, off-topic)
    for pattern in BLOCKED_PATTERNS:
        if re.search(pattern, query):
            logger.warning(f"[Guardrail] Blocked query (pattern match): {query[:100]}")
            return False, OFF_TOPIC_MESSAGE

    # Topic relevance - check if at least one allowed topic keyword appears
    query_lower = query.lower()
    has_relevant_topic = any(topic in query_lower for topic in ALLOWED_TOPICS)

    # If no topic match, allow questions that look like genuine support queries
    # (short questions with question marks are likely genuine)
    if not has_relevant_topic:
        is_question = "?" in query or query_lower.startswith(("how", "what", "why", "cómo", "qué", "por qué", "cuál"))
        if not is_question:
            logger.warning(f"[Guardrail] Blocked query (off-topic): {query[:100]}")
            return False, OFF_TOPIC_MESSAGE

    return True, None


class AgentState(TypedDict):
    """State that flows through the agent graph."""
    messages: Annotated[list, add_messages]
    query: str
    search_results: Optional[list[dict]]
    context_found: bool
    guardrail_passed: bool
    guardrail_message: Optional[str]
    response: Optional[str]
    citations: Optional[list[dict]]


class Decision(str, Enum):
    """Agent decisions."""
    FOUND = "found"
    NOT_FOUND = "not_found"


class GuardrailDecision(str, Enum):
    """Guardrail decisions."""
    PASS = "pass"
    BLOCK = "block"


@dataclass
class QAAgentConfig:
    """Configuration for QA Agent."""
    rag_config: RAGConfig = field(default_factory=RAGConfig)
    min_results_threshold: int = 1
    min_score_threshold: float = 0.3
    enable_guardrails: bool = True
    enable_anonymization: bool = True  # Anonymize queries before sending to LLM
    no_answer_message: str = (
        "No encontré información relevante para responder tu pregunta. "
        "¿Quieres que cree un ticket de soporte?"
    )


@dataclass
class AgentResponse:
    """Response from the QA Agent."""
    query: str
    answer: str
    citations: Optional[list[dict]] = None
    context_found: bool = True
    search_results_count: int = 0
    blocked: bool = False


class QAAgent:
    """
    Q&A Agent using LangGraph.

    Uses RAG pipeline as a tool to search for answers.
    Includes guardrails to filter off-topic and malicious queries.
    Makes decisions based on search results quality.
    """

    def __init__(
        self,
        config: QAAgentConfig,
        rag_pipeline: Optional[RAGPipeline] = None,
    ):
        self.config = config

        # Use provided pipeline or create new one
        if rag_pipeline:
            self.rag_pipeline = rag_pipeline
        else:
            self.rag_pipeline = RAGPipeline(config.rag_config)

        # Initialize anonymizer for PII protection
        self.anonymizer = Anonymizer() if config.enable_anonymization else None

        # Build the agent graph
        self.graph = self._build_graph()
        self.app = self.graph.compile()

        logger.info("QA Agent initialized (guardrails=%s, anonymization=%s)",
                    config.enable_guardrails, config.enable_anonymization)

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph state machine."""
        graph = StateGraph(AgentState)

        # Add nodes
        graph.add_node("guardrail", self._guardrail_node)
        graph.add_node("search", self._search_node)
        graph.add_node("generate_answer", self._generate_answer_node)
        graph.add_node("no_answer", self._no_answer_node)
        graph.add_node("blocked", self._blocked_node)

        # Add edges
        graph.add_edge(START, "guardrail")
        graph.add_conditional_edges(
            "guardrail",
            self._decide_after_guardrail,
            {
                GuardrailDecision.PASS: "search",
                GuardrailDecision.BLOCK: "blocked",
            }
        )
        graph.add_conditional_edges(
            "search",
            self._decide_after_search,
            {
                Decision.FOUND: "generate_answer",
                Decision.NOT_FOUND: "no_answer",
            }
        )
        graph.add_edge("generate_answer", END)
        graph.add_edge("no_answer", END)
        graph.add_edge("blocked", END)

        return graph

    def _guardrail_node(self, state: AgentState) -> AgentState:
        """
        Guardrail: Validate the query before processing.

        Checks for:
        - Off-topic questions (not IT/support related)
        - Prompt injection attempts
        - Query length limits
        """
        query = state["query"]

        if not self.config.enable_guardrails:
            state["guardrail_passed"] = True
            state["guardrail_message"] = None
            return state

        is_allowed, message = check_guardrails(query)

        state["guardrail_passed"] = is_allowed
        state["guardrail_message"] = message

        if is_allowed:
            logger.info(f"[Guardrail] Query passed: {query[:80]}")
        else:
            logger.info(f"[Guardrail] Query blocked: {query[:80]} → {message}")

        return state

    def _decide_after_guardrail(self, state: AgentState) -> GuardrailDecision:
        """Decision: Did the query pass guardrails?"""
        if state.get("guardrail_passed", True):
            return GuardrailDecision.PASS
        return GuardrailDecision.BLOCK

    def _blocked_node(self, state: AgentState) -> AgentState:
        """Response when query is blocked by guardrails."""
        state["response"] = state.get("guardrail_message", OFF_TOPIC_MESSAGE)
        state["citations"] = None
        state["context_found"] = False
        return state

    def _search_node(self, state: AgentState) -> AgentState:
        """
        Tool: Search for relevant information.

        Uses the RAG pipeline's hybrid search (dense + sparse + reranking).
        """
        query = state["query"]
        logger.info(f"[Search Tool] Searching for: {query}")

        try:
            results_df = self.rag_pipeline.get_retrieval_only(query)

            # Convert to list of dicts for state
            if not results_df.empty:
                # Filter by minimum score (hybrid_score is the fused ranking score)
                score_col = next(
                    (c for c in ["hybrid_score", "final_score", "score"] if c in results_df.columns),
                    None,
                )
                if score_col:
                    results_df = results_df[
                        results_df[score_col] >= self.config.min_score_threshold
                    ]

                results = results_df.head(10).to_dict("records")
            else:
                results = []

            logger.info(f"[Search Tool] Found {len(results)} results")

            state["search_results"] = results
            state["context_found"] = len(results) >= self.config.min_results_threshold

        except Exception as e:
            logger.error(f"[Search Tool] Error: {e}")
            state["search_results"] = []
            state["context_found"] = False

        return state

    def _decide_after_search(self, state: AgentState) -> Decision:
        """
        Decision node: Did we find enough context?
        """
        if state.get("context_found", False):
            logger.info("[Decision] Context found → generating answer")
            return Decision.FOUND
        else:
            logger.info("[Decision] No context found → returning fallback")
            return Decision.NOT_FOUND

    def _generate_answer_node(self, state: AgentState) -> AgentState:
        """
        Generate answer using LLM with retrieved context.

        If anonymization is enabled, PII is removed from the query before
        sending to the LLM to protect user privacy.
        """
        query = state["query"]
        logger.info(f"[Generate] Creating answer for: {query}")

        try:
            # Anonymize query before sending to LLM (GDPR compliance)
            query_for_llm = query
            if self.anonymizer:
                query_for_llm = self.anonymizer.anonymize(query)
                if query_for_llm != query:
                    logger.info(f"[Generate] Query anonymized: {query[:50]} → {query_for_llm[:50]}")

            # Use full RAG pipeline for generation with anonymized query
            rag_response = self.rag_pipeline.query(query_for_llm)

            state["response"] = rag_response.answer
            state["citations"] = rag_response.citations

        except Exception as e:
            logger.error(f"[Generate] Error: {e}")
            state["response"] = "Ocurrió un error al generar la respuesta."
            state["citations"] = None

        return state

    def _no_answer_node(self, state: AgentState) -> AgentState:
        """
        Fallback when no relevant context is found.
        """
        state["response"] = self.config.no_answer_message
        state["citations"] = None
        return state

    def query(self, question: str) -> AgentResponse:
        """
        Ask a question to the agent.

        Args:
            question: User's question

        Returns:
            AgentResponse with answer and metadata
        """
        logger.info(f"Agent received query: {question}")

        # Initialize state
        initial_state: AgentState = {
            "messages": [],
            "query": question,
            "search_results": None,
            "context_found": False,
            "guardrail_passed": True,
            "guardrail_message": None,
            "response": None,
            "citations": None,
        }

        # Run the graph
        final_state = self.app.invoke(initial_state)

        return AgentResponse(
            query=question,
            answer=final_state.get("response", "No response generated"),
            citations=final_state.get("citations"),
            context_found=final_state.get("context_found", False),
            search_results_count=len(final_state.get("search_results") or []),
            blocked=not final_state.get("guardrail_passed", True),
        )

    def load_indexes(self, index_dir: str = "results/indexes", **kwargs) -> None:
        """Load RAG indexes for the agent."""
        from pathlib import Path
        self.rag_pipeline.load_indexes(Path(index_dir), **kwargs)
        logger.info("Agent indexes loaded")
