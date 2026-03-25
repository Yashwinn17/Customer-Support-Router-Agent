# Customer Support Router Agent

A LangGraph-based customer support router that classifies a customer query, routes it to the right handler, evaluates the response quality, and retries when needed.

## Project Structure

```text
customer-support-router-agent/
├── src/
│   ├── __init__.py
│   ├── agent.py
│   ├── llm_provider.py
│   ├── models.py
│   └── prompts.py
├── tests/
│   └── test_imports.py
├── app.py
├── agent.py
├── .env
├── NOTES.md
├── README.md
└── requirements.txt
```

## What It Does

- Classifies support queries into `billing`, `technical`, or `general`
- Routes the query to a specialized response node
- Scores the generated response with an LLM quality check
- Retries up to 3 times if the score is too low
- Lets you choose `Ollama` or `Gemini` in the Streamlit UI

## Run It

Create and activate a virtual environment, then install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Run the Streamlit UI:

```powershell
streamlit run app.py
```

Run the CLI demo:

```powershell
python agent.py
```

## Environment

Use a local `.env` file for secrets and model configuration:

```env
GOOGLE_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.1-flash-lite-preview
OLLAMA_MODEL=llama3.1:8b
```

## Notes

- `app.py` remains the Streamlit entrypoint.
- `agent.py` at the project root is a compatibility wrapper so the old run command still works.
- Core logic now lives under `src/` for a cleaner, reusable structure.
