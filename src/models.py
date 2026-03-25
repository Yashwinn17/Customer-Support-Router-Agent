from typing import TypedDict


class SupportState(TypedDict):
    customer_query: str
    intent: str
    response: str
    quality_score: int
    retry_count: int
    conversation_history: list[dict]
    metadata: dict

