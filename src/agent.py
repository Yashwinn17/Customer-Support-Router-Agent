"""
Day 8: Customer Support Router Agent
Architecture: LangGraph StateGraph with conditional branching + quality loop
Stack: Ollama (llama3.1:8b) or Gemini (gemini-3.1-flash-lite-preview)
"""

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src.llm_provider import get_llm, llm_text
from src.models import SupportState
from src.prompts import (
    billing_prompt,
    classify_intent_prompt,
    general_prompt,
    quality_check_prompt,
    technical_prompt,
)


def classify_intent(state: SupportState) -> dict:
    """Node 1: Classify customer query into billing/technical/general."""
    llm = state["metadata"]["llm"]
    messages = [
        SystemMessage(content="You classify customer support queries. Respond with one word only."),
        HumanMessage(content=classify_intent_prompt(state["customer_query"])),
    ]
    result = llm.invoke(messages)
    intent = llm_text(result).strip().lower()

    if "billing" in intent or "payment" in intent or "refund" in intent:
        intent = "billing"
    elif "technical" in intent or "tech" in intent or "bug" in intent:
        intent = "technical"
    else:
        intent = "general"

    print(f"[classify_intent] Query classified as: {intent}")
    return {"intent": intent}


def handle_billing(state: SupportState) -> dict:
    """Node 2a: Handle billing-related queries."""
    llm = state["metadata"]["llm"]
    messages = [
        SystemMessage(content="You are a billing support specialist. Be concise and helpful."),
        HumanMessage(
            content=billing_prompt(
                state["customer_query"], state.get("conversation_history", [])
            )
        ),
    ]
    result = llm.invoke(messages)
    response = llm_text(result)
    print(f"[handle_billing] Generated response ({len(response)} chars)")
    return {"response": response}


def handle_technical(state: SupportState) -> dict:
    """Node 2b: Handle technical support queries."""
    llm = state["metadata"]["llm"]
    messages = [
        SystemMessage(content="You are a technical support engineer. Be precise and methodical."),
        HumanMessage(
            content=technical_prompt(
                state["customer_query"], state.get("conversation_history", [])
            )
        ),
    ]
    result = llm.invoke(messages)
    response = llm_text(result)
    print(f"[handle_technical] Generated response ({len(response)} chars)")
    return {"response": response}


def handle_general(state: SupportState) -> dict:
    """Node 2c: Handle general inquiries."""
    llm = state["metadata"]["llm"]
    messages = [
        SystemMessage(content="You are a friendly customer support representative."),
        HumanMessage(content=general_prompt(state["customer_query"])),
    ]
    result = llm.invoke(messages)
    response = llm_text(result)
    print(f"[handle_general] Generated response ({len(response)} chars)")
    return {"response": response}


def quality_check(state: SupportState) -> dict:
    """Node 3: LLM-as-judge scores the response quality (1-10)."""
    llm = state["metadata"]["llm"]
    messages = [
        SystemMessage(content="You are a quality assurance reviewer. Respond with only a number."),
        HumanMessage(
            content=quality_check_prompt(state["customer_query"], state["response"])
        ),
    ]
    result = llm.invoke(messages)
    score_text = llm_text(result)

    try:
        score = int("".join(c for c in score_text if c.isdigit())[:2])
        score = max(1, min(10, score))
    except (ValueError, IndexError):
        score = 7

    retry_count = state.get("retry_count", 0) + 1
    print(f"[quality_check] Score: {score}/10 (attempt {retry_count})")
    return {"quality_score": score, "retry_count": retry_count}


def route_by_intent(state: SupportState) -> str:
    intent = state.get("intent", "general")
    print(f"[router] Routing to: {intent}")
    return intent


def route_by_quality(state: SupportState) -> str:
    score = state.get("quality_score", 0)
    retries = state.get("retry_count", 0)

    if score >= 7:
        print(f"[quality_router] PASS - score {score}/10")
        return "pass"
    if retries >= 3:
        print(f"[quality_router] MAX RETRIES - accepting score {score}/10")
        return "pass"

    print(f"[quality_router] RETRY - score {score}/10, attempt {retries}")
    return "retry"


def build_support_graph():
    """Construct the LangGraph StateGraph."""
    graph = StateGraph(SupportState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("handle_billing", handle_billing)
    graph.add_node("handle_technical", handle_technical)
    graph.add_node("handle_general", handle_general)
    graph.add_node("quality_check", quality_check)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "billing": "handle_billing",
            "technical": "handle_technical",
            "general": "handle_general",
        },
    )

    graph.add_edge("handle_billing", "quality_check")
    graph.add_edge("handle_technical", "quality_check")
    graph.add_edge("handle_general", "quality_check")

    graph.add_conditional_edges(
        "quality_check",
        route_by_quality,
        {
            "pass": END,
            "retry": "classify_intent",
        },
    )

    return graph.compile()


def run_cli_demo() -> None:
    app = build_support_graph()
    llm = get_llm("auto")

    test_queries = [
        "I was charged twice for my subscription last month. Can I get a refund?",
        "My dashboard keeps showing a 500 error when I try to export reports.",
        "What are your business hours and do you offer phone support?",
    ]

    for query in test_queries:
        print(f"\n{'=' * 60}")
        print(f"QUERY: {query}")
        print("=" * 60)

        initial_state: SupportState = {
            "customer_query": query,
            "intent": "",
            "response": "",
            "quality_score": 0,
            "retry_count": 0,
            "conversation_history": [],
            "metadata": {"llm": llm, "provider": "auto"},
        }

        result = app.invoke(initial_state)
        print(f"\nINTENT: {result['intent']}")
        print(f"QUALITY: {result['quality_score']}/10")
        print(f"RETRIES: {result['retry_count']}")
        print(f"RESPONSE: {result['response'][:300]}...")


if __name__ == "__main__":
    run_cli_demo()

