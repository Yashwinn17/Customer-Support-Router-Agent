from src.agent import build_support_graph
from src.models import SupportState


def test_graph_builds():
    graph = build_support_graph()
    assert graph is not None


def test_support_state_shape():
    sample_state: SupportState = {
        "customer_query": "test",
        "intent": "",
        "response": "",
        "quality_score": 0,
        "retry_count": 0,
        "conversation_history": [],
        "metadata": {},
    }
    assert sample_state["customer_query"] == "test"

