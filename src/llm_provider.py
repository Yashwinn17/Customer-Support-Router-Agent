import os
from typing import Literal

from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama


def load_local_env(env_path: str = ".env") -> None:
    """Load simple KEY=VALUE pairs from a local .env file if present."""
    if not os.path.exists(env_path):
        return

    with open(env_path, "r", encoding="utf-8") as env_file:
        for raw_line in env_file:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


load_local_env()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")


def get_llm(provider: Literal["auto", "ollama", "gemini"] = "auto"):
    """Provider factory with explicit provider selection from the UI."""
    if provider in ("auto", "ollama"):
        try:
            llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.1)
            llm.invoke([HumanMessage(content="ping")])
            print(f"[LLM] Using Ollama {OLLAMA_MODEL}")
            return llm
        except Exception as e:
            if provider == "ollama":
                raise RuntimeError(f"Ollama failed: {e}") from e
            print(f"[LLM] Ollama failed: {e}")

    if provider in ("auto", "gemini"):
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI

            api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "Missing Gemini API key. Set GOOGLE_API_KEY or GEMINI_API_KEY in your environment or .env file."
                )

            llm = ChatGoogleGenerativeAI(
                model=GEMINI_MODEL,
                google_api_key=api_key,
                temperature=0.1,
            )
            llm.invoke([HumanMessage(content="ping")])
            print(f"[LLM] Using Gemini {GEMINI_MODEL}")
            return llm
        except Exception as e:
            if provider == "gemini":
                raise RuntimeError(f"Gemini failed: {e}") from e
            print(f"[LLM] Gemini failed: {e}")

    raise RuntimeError("All LLM providers failed.")


def llm_text(result) -> str:
    """Normalize model output into plain text across Ollama and Gemini responses."""
    content = getattr(result, "content", "")

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(text)
        return "\n".join(parts).strip()

    return str(content).strip()

