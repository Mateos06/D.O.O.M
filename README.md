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
| Data pages (Dataset, Data analysis, Preprocessing) and EDA charts | Reina Qose | Built |
| Models: experiments with baselines, clustering, model charts, Model Arena and Cluster Explorer | Mateos Sharka | Built, with tests; [benchmarks](docs/benchmarks.md) reproduced |
| Assistant (question → plan → confirm), orchestrator, what-if simulator, explanations, HTML and PDF reports, saved experiments, app shell, CI | Blevis Allushi | Built, with tests |

All three engines and every page are built. The full flow (CSV → plan → run → results →
report) works end to end on both benchmarks, without an LLM. Random Forest, tree
tuning, permutation importance and hierarchical clustering are available
[from Python](docs/methodology.md#optional-python-api-features), not yet in the app. Still
open: edge-case test files (odd CSVs), a bug bash across the team, and the release.

A [sample report](docs/sample_report.html), generated from the Wine benchmark, shows what
the app produces.

## Documents

| Document | For |
|---|---|
| [User guide](docs/user_guide.md) | Using the app, step by step |
| [Architecture](docs/architecture.md) | How the parts fit together, and the safety rules built in |
| [Methodology](docs/methodology.md) | How models are trained, compared and evaluated |
| [Benchmarks](docs/benchmarks.md) | Reproduced results on the two UCI benchmarks |
| [Sample report](docs/sample_report.html) | A real report from the Wine benchmark (download it and open it in a browser) |
| [Benchmark datasets](datasets/benchmarks/README.md) | Sources, licence and download |
| [`AGENTS.md`](AGENTS.md) | Rules for AI coding agents (any model or tool) |

## How to run

Needs Python 3.12 or 3.13. Check with `python --version`; if your default Python is a
different version, create the environment with that version explicitly (on Windows:
`py -3.12 -m venv .venv`). From the repository folder:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1   ·   Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The install takes a few minutes. Run every command below with the environment active.

| To… | Run |
|---|---|
| Run the tests | `python -m pytest -q` |
| Lint and format-check | `ruff check .` and `ruff format --check .` |
| Download the benchmark datasets | `python datasets/benchmarks/download.py` |
| Start the app | `python -m streamlit run app.py` |
| Rebuild the sample report | `python docs/make_sample_report.py` (after the download) |

Streamlit opens the app in your browser (usually http://localhost:8501). Stop it with Ctrl+C.

No LLM API key is needed: the app runs fully with `DOOM_LLM_PROVIDER=none`.
To let the assistant use Claude, install `requirements-llm.txt`, copy `.env.example` to `.env`, set `DOOM_LLM_PROVIDER=anthropic`, and sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`).

### Demo

The download script saves the UCI Wine and White Wine Quality data (CC BY 4.0) to
`datasets/benchmarks/wine.csv` and `datasets/benchmarks/winequality-white.csv`. Then, in
the app:

1. **Dataset**: upload `datasets/benchmarks/wine.csv` and click **Load dataset**.
2. **Assistant**: type *Predict the wine class based on its chemical properties.*, click
   **Draft a plan**, then **Confirm and run**.
3. **Model arena**: the selected model's scores next to the Dummy baseline, plus charts.
4. **What-if**: change an input and watch the prediction.
5. **Reports**: click **Download HTML report**.

Other questions to try: *Are there natural groups of wines?* (clustering) and, on
`winequality-white.csv`, *Predict the quality of a wine.* (the assistant asks whether
`quality` is a number or a category). The [user guide](docs/user_guide.md) covers every
page.

## Layout

| Path | What it is |
|---|---|
| `app.py`, `ui/`, `app_pages/` | Streamlit app: navigation, session state, one file per page |
| `doom/contracts.py` | Shared data models passed between parts |
| `doom/agent/` | LLM layer, intent rules, planner, orchestrator, explanations, saved experiments |
| `doom/decision/` | What-if simulator |
| `doom/reporting/` | HTML and PDF reports |
| `doom/data/` | Data engine: loading, profiling, statistics, preprocessing |
| `doom/ml/` | Model engine |
| `doom/visualization/` | Charts: `eda_charts.py` (data) and `model_charts.py` (models) |
| `datasets/benchmarks/` | Benchmark download script and sources |
| `notebooks/` | Benchmark notebook |
| `docs/` | User guide, architecture, methodology, benchmarks, sample report and its generator |
| `tests/` | Offline test suite |
