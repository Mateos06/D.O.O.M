# D.O.O.M.

**Data Orchestration & Optimization Machine.** Upload a CSV, ask a question in plain English, and get an analysis that is checked, reproducible and explained: statistics, classification, regression or clustering, compared against a baseline, with a downloadable report.

Holberton School Albania — Machine Learning final project (Track C).
Team: Reina Qose · Mateos Sharka · Blevis Allushi.

> Status: in development. The MVP is due on 5 January 2027.

## Documents

- [`AGENTS.md`](AGENTS.md): rules for AI coding agents (any model or tool)
- The project knowledge base and roadmap are internal to the team and are not stored in this repository.

## Quick start (once code lands)

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m streamlit run app.py
```

No LLM API key is needed: the app runs fully with `DOOM_LLM_PROVIDER=none`.
To let the assistant use Claude, install `requirements-llm.txt`, copy `.env.example` to `.env`, set `DOOM_LLM_PROVIDER=anthropic`, and sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`).
