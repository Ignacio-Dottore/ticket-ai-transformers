"""
TicketAI Streamlit UI

Interactive interface for ticket triage using the FastAPI backend.
"""

import streamlit as st
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import json
import os
from pathlib import Path

import pandas as pd

# Configuration
API_URL = os.getenv("TICKETAI_API_URL", "http://localhost:8001")
API_KEY = os.getenv("TICKETAI_API_KEY", "ticketai-dev-key-2025")  # Default to demo key

# Shared session with retry logic for transient failures
_session = requests.Session()
_retry = Retry(total=2, backoff_factor=0.5, status_forcelist=[502, 503, 504])
_session.mount("http://", HTTPAdapter(max_retries=_retry))
_session.mount("https://", HTTPAdapter(max_retries=_retry))

# Password protection (set in .env file: STREAMLIT_PASSWORD=your_secret_password)
APP_PASSWORD = os.getenv("STREAMLIT_PASSWORD", "")


def _api_headers() -> dict:
    """Build request headers, including API key if configured."""
    headers = {}
    if API_KEY:
        headers["X-API-Key"] = API_KEY
    return headers


DEMO_CSV = Path(__file__).resolve().parent.parent.parent / "examples" / "demo_data" / "tickets_demo.csv"


@st.cache_data
def load_demo_tickets() -> pd.DataFrame:
    """Load demo tickets from CSV (cached)."""
    return pd.read_csv(DEMO_CSV)


st.set_page_config(
    page_title="TicketAI - Ticket Triage",
    page_icon="🎫",
    layout="wide",
)


# ============== Password Protection ==============
def check_password():
    """Simple password protection."""
    if not APP_PASSWORD:
        return True  # No password set, allow access

    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False

    if st.session_state.authenticated:
        return True

    st.title("🔐 Login Required")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if password == APP_PASSWORD:
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect password")

    return False


# Check password before showing app
if not check_password():
    st.stop()


@st.cache_data(ttl=30)
def check_api_health():
    """Check if the API is running (cached for 30s)."""
    try:
        response = _session.get(f"{API_URL}/health", headers=_api_headers(), timeout=5)
        return response.json()
    except Exception:
        return None


def triage_ticket(summary: str, description: str, quick: bool = False):
    """Call the triage API."""
    endpoint = "/triage/quick" if quick else "/triage"
    try:
        response = _session.post(
            f"{API_URL}{endpoint}",
            headers=_api_headers(),
            json={
                "summary": summary,
                "description": description,
                "include_reasoning": not quick,
            },
            timeout=30,
        )
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            return {"error": f"API {response.status_code}: {detail}"}
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def search_similar(query: str, top_k: int = 5):
    """Search for similar tickets."""
    try:
        response = _session.post(
            f"{API_URL}/search",
            headers=_api_headers(),
            json={"query": query, "top_k": top_k},
            timeout=30,
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def ask_agent(question: str):
    """Ask a question to the Q&A Agent."""
    try:
        response = _session.post(
            f"{API_URL}/agent/ask",
            headers=_api_headers(),
            json={"question": question},
            timeout=60,
        )
        if response.status_code != 200:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            return {"error": f"API {response.status_code}: {detail}"}
        return response.json()
    except Exception as e:
        return {"error": str(e)}


# Header
st.title("🎫 TicketAI - Intelligent Ticket Triage")

# Check API status
health = check_api_health()
if health and health.get("status") == "ok":
    st.success("API Connected", icon="✅")
else:
    st.error("API not available. Make sure the FastAPI server is running on port 8001.")
    st.code("uvicorn src.api.main:app --reload --port 8001")
    st.stop()

# Sidebar
with st.sidebar:
    st.header("Settings")

    mode = st.radio(
        "Triage Mode",
        ["Full Analysis", "Quick (ML only)"],
        help="Full: ML + RAG + LLM (~2s) | Quick: ML only (~50ms)"
    )

    st.divider()

    # Load example tickets
    if DEMO_CSV.exists():
        demo_df = load_demo_tickets()
        example_options = ["Custom"] + [
            f"{row['key']}: {row['summary'][:50]}"
            for _, row in demo_df.iterrows()
        ]
        selected_example = st.selectbox("Load example", example_options, key="example_select")

        if selected_example != "Custom":
            idx = example_options.index(selected_example) - 1
            st.session_state["example_summary"] = demo_df.iloc[idx]["summary"]
            st.session_state["example_description"] = demo_df.iloc[idx]["description"]
        else:
            st.session_state.pop("example_summary", None)
            st.session_state.pop("example_description", None)

    st.divider()

    st.header("API Status")
    if health:
        models = health.get("models_loaded", {})
        st.write(f"Priority Model: {'✅' if models.get('priority') else '❌'}")
        st.write(f"Escalation Model: {'✅' if models.get('escalation') else '❌'}")
        st.write(f"RAG Pipeline: {'✅' if health.get('rag_loaded') else '❌'}")
        st.caption("🛡️ GDPR: PII anonymization active")

# Main content - Tabs
tab1, tab2, tab3 = st.tabs(["🎫 Triage Ticket", "🔍 Search Similar", "🤖 Q&A Agent"])

# Tab 1: Triage
with tab1:
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("Enter Ticket Details")

        summary = st.text_input(
            "Summary",
            value=st.session_state.get("example_summary", ""),
            placeholder="e.g., Cannot login to application",
        )

        description = st.text_area(
            "Description",
            value=st.session_state.get("example_description", ""),
            placeholder="Detailed description of the issue...",
            height=150,
        )

        if st.button("🚀 Analyze Ticket", type="primary", disabled=not summary):
            if len(summary.strip()) < 3:
                st.warning("Summary must be at least 3 characters.")
                st.stop()
            quick = mode == "Quick (ML only)"

            # Define the phases the user will see while waiting
            if quick:
                phase_labels = ["Running ML predictions..."]
            else:
                phase_labels = [
                    "Running ML predictions...",
                    "Searching similar tickets...",
                    "Generating AI analysis...",
                ]

            with st.status("Analyzing ticket...", expanded=True) as status:
                # Show phases progressively while the request runs
                phase_placeholders = []
                for label in phase_labels:
                    ph = st.empty()
                    ph.write(f"⏳ {label}")
                    phase_placeholders.append(ph)

                result = triage_ticket(
                    summary=summary,
                    description=description,
                    quick=quick,
                )

                # Update phase indicators with actual timings from response
                phases = result.get("phases", [])
                for i, ph in enumerate(phase_placeholders):
                    if i < len(phases):
                        t = phases[i].get("time_ms", 0)
                        ph.write(f"✅ {phases[i]['label']} ({t:.0f} ms)")
                    else:
                        ph.write(f"✅ {phase_labels[i].rstrip('.')}")

                if "error" in result:
                    status.update(label="Analysis failed", state="error", expanded=True)
                else:
                    total = result.get("processing_time_ms", 0)
                    status.update(label=f"Analysis complete ({total:.0f} ms)", state="complete", expanded=False)

                st.session_state.triage_result = result

    with col2:
        st.subheader("Triage Results")

        if "triage_result" in st.session_state:
            result = st.session_state.triage_result

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                # Priority
                priority = result.get("priority", "N/A")
                if isinstance(priority, dict):
                    priority_label = priority.get("label", "N/A")
                    priority_conf = priority.get("confidence", 0)
                else:
                    priority_label = priority
                    priority_conf = result.get("priority_confidence", 0)

                priority_colors = {"high": "🔴", "medium": "🟡", "low": "🟢"}
                priority_emoji = priority_colors.get(priority_label.lower(), "⚪")

                # Escalation
                if "escalation" in result:
                    escalation = result["escalation"]
                    should_escalate = escalation.get("should_escalate", False)
                    escalate_team = escalation.get("team", "N/A")
                    escalate_conf = escalation.get("confidence", 0)
                else:
                    should_escalate = result.get("should_escalate", False)
                    escalate_team = result.get("escalate_to", "N/A")
                    escalate_conf = result.get("escalate_confidence", 0)

                # Display metrics
                m1, m2 = st.columns(2)
                with m1:
                    st.metric(
                        "Priority",
                        f"{priority_emoji} {priority_label.upper()}",
                        f"{priority_conf:.1%} confidence"
                    )
                with m2:
                    if should_escalate:
                        st.metric(
                            "Escalation",
                            f"⬆️ {escalate_team}",
                            f"{escalate_conf:.1%} confidence"
                        )
                    else:
                        st.metric(
                            "Escalation",
                            "✅ No escalation",
                            f"{escalate_conf:.1%} confidence"
                        )

                # Processing time
                proc_time = result.get("processing_time_ms", 0)
                st.caption(f"⏱️ Processed in {proc_time:.0f}ms")

                # Full analysis results
                if mode == "Full Analysis":
                    # Similar tickets
                    similar = result.get("similar_tickets", [])
                    if similar:
                        st.divider()
                        st.subheader(f"📎 Similar Tickets ({len(similar)})")
                        for i, ticket in enumerate(similar, 1):
                            tid = ticket.get("id", "N/A")
                            score = ticket.get("score", 0)
                            priority = ticket.get("priority") or ""
                            status = ticket.get("status") or ""
                            meta_parts = [p for p in [priority, status] if p]
                            meta_str = f" | {' / '.join(meta_parts)}" if meta_parts else ""
                            with st.expander(f"#{i} {tid} (score: {score:.3f}{meta_str})"):
                                st.write(ticket.get("text_preview", ""))

                    # AI Reasoning
                    reasoning = result.get("reasoning")
                    if reasoning:
                        st.divider()
                        st.subheader("🤖 AI Analysis")
                        st.markdown(reasoning)

                    # Recommended Actions
                    actions = result.get("recommended_actions")
                    if actions:
                        st.divider()
                        st.subheader("📋 Recommended Actions")
                        for i, action in enumerate(actions, 1):
                            st.write(f"{i}. {action}")

# Tab 2: Search
with tab2:
    st.subheader("Search Similar Tickets")

    search_col1, search_col2 = st.columns([2, 1])

    with search_col1:
        search_query = st.text_input(
            "Search Query",
            placeholder="e.g., login error 500",
        )

    with search_col2:
        top_k = st.slider("Results", 1, 20, 5)

    if st.button("🔍 Search", disabled=not search_query):
        with st.spinner("Searching..."):
            results = search_similar(search_query, top_k)
            st.session_state.search_results = results

    if "search_results" in st.session_state:
        results = st.session_state.search_results

        if "error" in results:
            st.error(f"Error: {results['error']}")
        else:
            st.write(f"Found **{results.get('count', 0)}** results")

            for i, item in enumerate(results.get("results", []), 1):
                score = item.get('score') or 0
                with st.expander(f"#{i} - {item.get('source', 'unknown')} (score: {score:.3f})"):
                    st.write(f"**ID:** {item.get('id', 'N/A')}")
                    st.write(f"**Preview:** {item.get('text_preview', 'N/A')}")

                    # Show metadata
                    meta = item.get("metadata", {})
                    if meta:
                        st.json(meta)

# Tab 3: Q&A Agent
with tab3:
    st.subheader("🤖 Q&A Agent")
    st.caption(
        "Ask questions about common issues. The agent searches the knowledge base "
        "and generates answers based on similar resolved tickets."
    )

    # Chat-like interface
    if "agent_messages" not in st.session_state:
        st.session_state.agent_messages = []

    # Display chat history
    for msg in st.session_state.agent_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("citations"):
                with st.expander("📎 Sources"):
                    for c in msg["citations"]:
                        st.write(f"- **{c.get('source', 'unknown')}** ({c.get('id', 'N/A')}): {c.get('text_preview', '')[:100]}...")

    # Input
    if question := st.chat_input("Ask a question (e.g., ¿Cómo reseteo mi contraseña?)"):
        # Add user message
        st.session_state.agent_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get agent response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = ask_agent(question)

            if "error" in result:
                response_text = f"❌ Error: {result['error']}"
                citations = None
            else:
                response_text = result.get("answer", "No response")
                citations = result.get("citations")
                context_found = result.get("context_found", False)

                if not context_found:
                    response_text = f"⚠️ {response_text}"

            st.markdown(response_text)

            if citations:
                with st.expander("📎 Sources"):
                    for c in citations:
                        st.write(f"- **{c.get('source', 'unknown')}** ({c.get('id', 'N/A')}): {c.get('text_preview', '')[:100]}...")

            # Save to history
            st.session_state.agent_messages.append({
                "role": "assistant",
                "content": response_text,
                "citations": citations,
            })

    # Clear chat button
    if st.session_state.agent_messages:
        if st.button("🗑️ Clear chat"):
            st.session_state.agent_messages = []
            st.rerun()
