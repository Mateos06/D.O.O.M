# D.O.O.M.

**Data Orchestration & Optimization Machine.** Upload a CSV, ask a question in plain English, and get an analysis that is checked, reproducible and explained: statistics, classification, regression or clustering, compared against a baseline, with a downloadable report.

Holberton School Albania — Machine Learning final project (Track C).
Team: Reina Qose · Mateos Sharka · Blevis Allushi.

> Status: in development. The MVP is due on 5 January 2027.

## Progress

| Area | Owner | State |
|---|---|---|
| Shared contracts (`doom/contracts.py`) | All three | Agreed |
| Data: loading, profiling, statistics, preprocessing | Reina Qose | Built, with tests |
| Data pages (Dataset, Data analysis, Preprocessing) and EDA charts | Reina Qose | In progress |
| Models: experiments with baselines, clustering, model charts, Model Arena and Cluster Explorer | Mateos Sharka | Built, with tests; [benchmarks](docs/benchmarks.md) reproduced |
| Assistant (question → plan → confirm), orchestrator, what-if simulator, explanations, HTML report, app shell, CI | Blevis Allushi | Built, with tests |

The full flow (CSV → plan → run → results → report) works end to end in the test suite on
both benchmarks, without an LLM. In the app, the Dataset page is still being finished, so
you can't upload a CSV there yet.

## Documents

| Document | For |
|---|---|
| [User guide](docs/user_guide.md) | Using the app, step by step |
| [Architecture](docs/architecture.md) | How the parts fit together, and the safety rules built in |
| [Methodology](docs/methodology.md) | How models are trained, compared and evaluated |
| [Benchmarks](docs/benchmarks.md) | Reproduced results on the two UCI benchmarks |
| [Benchmark datasets](datasets/benchmarks/README.md) | Sources, licence and download |
| [`AGENTS.md`](AGENTS.md) | Rules for AI coding agents (any model or tool) |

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

To try it on the benchmarks, download them first (UCI Wine and White Wine Quality, CC BY 4.0):

```bash
python datasets/benchmarks/download.py
```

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
| `doom/data/` | Data engine: loading, profiling, statistics, preprocessing |
| `doom/ml/`, `doom/visualization/` | Model engine and charts |
| `datasets/benchmarks/` | Benchmark download script and sources |
| `notebooks/` | Benchmark notebook |
| `docs/` | User guide, architecture, methodology, benchmarks |
| `tests/` | Offline test suite |
