from src.agent import (
    build_support_graph,
    classify_intent,
    handle_billing,
    handle_general,
    handle_technical,
    quality_check,
    route_by_intent,
    route_by_quality,
    run_cli_demo,
)
from src.llm_provider import GEMINI_MODEL, OLLAMA_MODEL, get_llm
from src.models import SupportState


if __name__ == "__main__":
    run_cli_demo()
