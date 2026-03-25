"""
Day 8: Customer Support Router — Streamlit UI
Visualizes the graph execution with real-time node highlighting.
"""

import streamlit as st
import time
from datetime import datetime
from src.agent import build_support_graph
from src.llm_provider import (
    GEMINI_MODEL,
    OLLAMA_MODEL,
    get_llm,
)
from src.models import SupportState

st.set_page_config(
    page_title="Day 8 | Support Router Agent",
    page_icon="🎯",
    layout="wide",
)

# ── Styling ──
st.markdown("""
<style>
.node-active { background: #1D9E75; color: white; padding: 8px 16px;
    border-radius: 8px; font-weight: 600; display: inline-block; margin: 2px; }
.node-done { background: #085041; color: #9FE1CB; padding: 8px 16px;
    border-radius: 8px; display: inline-block; margin: 2px; }
.node-waiting { background: #2C2C2A; color: #888780; padding: 8px 16px;
    border-radius: 8px; display: inline-block; margin: 2px; }
.metric-card { background: #F1EFE8; padding: 16px; border-radius: 12px;
    text-align: center; }
.metric-card h3 { margin: 0; font-size: 28px; }
.metric-card p { margin: 4px 0 0; color: #5F5E5A; font-size: 13px; }
</style>
""", unsafe_allow_html=True)


# ── Session State ──
if "history" not in st.session_state:
    st.session_state.history = []
if "graph" not in st.session_state:
    st.session_state.graph = build_support_graph()


# ── Header ──
st.title("🎯 Customer Support Router Agent")
st.caption("Day 8 / 84 — LangGraph StateGraph • Conditional Branching • Quality Loop")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Submit a support ticket")
    provider = st.selectbox(
        "Model provider",
        options=["ollama", "gemini"],
        format_func=lambda value: (
            f"Ollama ({OLLAMA_MODEL})" if value == "ollama" else f"Gemini ({GEMINI_MODEL})"
        ),
    )
    query = st.text_area(
        "Customer query",
        placeholder="e.g., I was charged twice for my subscription...",
        height=100,
    )

    # Preset examples
    example_col1, example_col2, example_col3 = st.columns(3)
    with example_col1:
        if st.button("💰 Billing issue", use_container_width=True):
            query = "I was double-charged $49.99 on my last invoice. Please refund the duplicate charge."
    with example_col2:
        if st.button("🔧 Technical bug", use_container_width=True):
            query = "The export button returns a 500 error every time I try to download my monthly report as CSV."
    with example_col3:
        if st.button("❓ General inquiry", use_container_width=True):
            query = "What integrations do you support? Can I connect to Salesforce and HubSpot?"

    run_button = st.button("🚀 Route & Resolve", type="primary", use_container_width=True)

with col2:
    st.subheader("Graph architecture")
    st.code("""
    START
      │
  classify_intent (LLM)
      │
   ┌──┼──────┐
billing tech general
   └──┼──────┘
      │
  quality_check (LLM)
      │
  score >= 7? ─── YES → END
      │
     NO (max 3) → retry
    """, language="text")


# ── Process Query ──
if run_button and query:
    st.divider()
    st.subheader("Execution trace")

    progress = st.progress(0)
    status = st.empty()

    llm = get_llm(provider)
    initial_state: SupportState = {
        "customer_query": query,
        "intent": "",
        "response": "",
        "quality_score": 0,
        "retry_count": 0,
        "conversation_history": [],
        "metadata": {
            "ticket_id": f"TKT-{len(st.session_state.history)+1:04d}",
            "provider": provider,
            "llm": llm,
        },
    }

    # Execute with streaming status updates
    status.info("🔍 **classify_intent** — Analyzing query intent...")
    progress.progress(20)
    time.sleep(0.5)

    result = st.session_state.graph.invoke(initial_state)

    progress.progress(100)
    status.success(f"✅ Resolved in {result['retry_count']} attempt(s)")

    # ── Results ──
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        intent_emoji = {"billing": "💰", "technical": "🔧", "general": "❓"}
        st.metric("Intent", f"{intent_emoji.get(result['intent'], '📋')} {result['intent'].title()}")
    with m2:
        st.metric("Quality score", f"{result['quality_score']}/10")
    with m3:
        st.metric("Retries", result["retry_count"])
    with m4:
        st.metric("Ticket", result["metadata"].get("ticket_id", "—"))

    st.caption(
        f"Provider: {result['metadata'].get('provider', provider).title()} | "
        f"Model: {OLLAMA_MODEL if provider == 'ollama' else GEMINI_MODEL}"
    )

    st.subheader("Agent response")
    st.markdown(result["response"])

    # Save to history
    st.session_state.history.append({
        "timestamp": datetime.now().isoformat(),
        "query": query,
        "intent": result["intent"],
        "provider": result["metadata"].get("provider", provider),
        "score": result["quality_score"],
        "retries": result["retry_count"],
        "response": result["response"][:200],
    })


# ── Ticket History ──
if st.session_state.history:
    st.divider()
    st.subheader("Ticket history")
    for i, ticket in enumerate(reversed(st.session_state.history)):
        with st.expander(
            f"TKT-{len(st.session_state.history)-i:04d} | "
            f"{ticket['intent'].title()} | "
            f"{ticket['provider'].title()} | "
            f"Score: {ticket['score']}/10"
        ):
            st.write(f"**Query:** {ticket['query']}")
            st.write(f"**Response:** {ticket['response']}...")
            st.caption(f"Retries: {ticket['retries']} | {ticket['timestamp']}")


# ── Sidebar: LangGraph concepts ──
with st.sidebar:
    st.header("📚 LangGraph concepts")
    st.markdown("""
    **StateGraph** — A graph where every node reads from
    and writes to a shared typed dictionary (state).

    **Nodes** — Python functions that take state as input
    and return a partial state update (dict).

    **Edges** — Connections between nodes. Can be:
    - **Fixed**: A → B always
    - **Conditional**: A → B or C based on state

    **Conditional routing** — A function inspects state
    and returns a string key that maps to the next node.

    **Quality loop** — The graph can loop back to retry
    if the quality score is below threshold.
    """)

    st.divider()
    st.caption("Day 8/84 • Agentic AI Roadmap")
    st.caption("Yashwin Vasanth Srinivasan")
