# D.O.O.M.

**Data Orchestration & Optimization Machine.** Upload a CSV, ask a question in plain English, and get an analysis that is checked, reproducible and explained: statistics, classification, regression or clustering, compared against a baseline, with a downloadable report.

Holberton School Albania — Machine Learning final project (Track C).
Team: Reina Qose · Mateos Sharka · Blevis Allushi.

> Status: in development. The MVP is due on 5 January 2027.

## Progress

| Area | Owner | State |
|---|---|---|
| Assistant (question → plan → confirm), orchestrator, what-if simulator, explanations, HTML report, app shell, CI | Blevis Allushi | Built, with offline tests |
| Shared contracts (`doom/contracts.py`) | All three | Draft, under team review |
| Data: loading, profiling, statistics, preprocessing, data pages | Reina Qose | Not started |
| Models: experiments, clustering, model pages | Mateos Sharka | Not started |

Until the data and model engines land, the app opens and every page renders, but you can't load a CSV yet; the Assistant explains which engine it's waiting for.

## Documents

- [`AGENTS.md`](AGENTS.md): rules for AI coding agents (any model or tool)
- The project knowledge base, roadmap and walkthrough are internal to the team and are not stored in this repository.

## How to run

Needs Python 3.12. From the repository folder:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

| To… | Run |
|---|---|
| Run the tests | `python -m pytest -q` |
| Lint and format-check | `ruff check .` and `ruff format --check .` |
| Start the app | `python -m streamlit run app.py` |

Streamlit opens the app in your browser (usually http://localhost:8501). Stop it with Ctrl+C.

No LLM API key is needed: the app runs fully with `DOOM_LLM_PROVIDER=none`.
To let the assistant use Claude, install `requirements-llm.txt`, copy `.env.example` to `.env`, set `DOOM_LLM_PROVIDER=anthropic`, and sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`).

## Layout

| Path | What it is |
|---|---|
| `app.py`, `ui/`, `pages/` | Streamlit app: navigation, session state, one file per page |
| `doom/contracts.py` | Shared data models passed between parts |
| `doom/agent/` | LLM layer, intent rules, planner, orchestrator, explanations |
| `doom/decision/` | What-if simulator |
| `doom/reporting/` | HTML report |
| `doom/data/`, `doom/ml/` | Data and model engines (coming) |
| `tests/` | Offline test suite |
