def classify_intent_prompt(customer_query: str) -> str:
    return f"""You are a customer support intent classifier.
Classify this query into exactly ONE category: billing, technical, or general.

Query: {customer_query}

Respond with ONLY the category name, nothing else."""


def billing_prompt(customer_query: str, conversation_history: list[dict]) -> str:
    return f"""You are a billing support specialist. Help the customer with their billing issue.
Be professional, empathetic, and provide specific actionable steps.

Customer query: {customer_query}
Previous context: {conversation_history}

Provide a helpful response."""


def technical_prompt(customer_query: str, conversation_history: list[dict]) -> str:
    return f"""You are a technical support engineer. Help the customer troubleshoot their issue.
Provide step-by-step troubleshooting instructions. Ask clarifying questions if needed.

Customer query: {customer_query}
Previous context: {conversation_history}

Provide a helpful technical response."""


def general_prompt(customer_query: str) -> str:
    return f"""You are a customer support representative. Answer the customer's general inquiry.
Be friendly, informative, and offer to help with anything else.

Customer query: {customer_query}

Provide a helpful response."""


def quality_check_prompt(customer_query: str, response: str) -> str:
    return f"""Rate the quality of this customer support response on a scale of 1-10.
Consider: accuracy, helpfulness, professionalism, completeness.

Customer query: {customer_query}
Support response: {response}

Respond with ONLY a number from 1-10, nothing else."""

