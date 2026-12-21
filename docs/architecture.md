# Architecture

D.O.O.M. is three Python engines behind one Streamlit app. The engines do the analysis.
The app collects input, shows results and never computes anything itself. An optional
language model helps read the question and word the summary; it never runs code and
never produces a number.

## Flow

```mermaid
flowchart LR
    CSV[CSV file] --> L[load_csv] --> P[profile_dataset]
    Q[Question] --> I[interpret_question]
    P --> I
    I --> D[Draft plan + open questions]
    D --> C{User confirms<br/>or edits the plan}
    C --> X[execute_plan]
    X -->|statistics| S[run_statistics]
    X -->|classification / regression| E[run_experiment]
    X -->|unsupervised| K[run_clustering]
    S --> A[AnalysisResult]
    E --> A
    K --> A
    A --> W[simulate<br/>what-if]
    A --> R[generate_report<br/>HTML or PDF]
```

1. **Load and profile.** The data engine reads the CSV (delimiter and encoding detection,
   size limits) and builds a `DatasetProfile`: column types, missing values, duplicates,
   ID-like and constant columns, warnings.
2. **Plan.** `interpret_question` turns the question into a draft `TaskPlan`. Fixed rules
   run first (keywords, target type, number of distinct values). The LLM, if one is
   configured, only fills gaps, and its answer is checked against the profile like any
   other plan. Anything unclear becomes a question for the user, never a guess.
3. **Confirm.** The user checks or edits the plan in a form, which doubles as the manual
   task picker when there is no question or no LLM. Only a plan with `confirmed=True`
   can run.
4. **Run.** `execute_plan` validates the plan against the data and calls exactly one
   engine, picked by task type from a fixed allow-list.
5. **Use the result.** Pages show the `AnalysisResult`. The what-if simulator calls the
   fitted pipeline from that result, and the report is built from the same object.

## Layers

| Layer | Path | Owner | Depends on |
|---|---|---|---|
| Contracts | `doom/contracts.py` | All three | Pydantic only |
| Data engine | `doom/data/`, `doom/visualization/eda_charts.py` | Reina Qose | contracts |
| Model engine | `doom/ml/`, `doom/visualization/model_charts.py` | Mateos Sharka | contracts, data (preprocessing, leakage check), explanations (chart labels) |
| Agent | `doom/agent/` (LLM layer, intent rules, planner, orchestrator, explanations, saved experiments) | Blevis Allushi | contracts, engines through the allow-list |
| Decision | `doom/decision/simulator.py` | Blevis Allushi | contracts |
| Reporting | `doom/reporting/` (HTML through Jinja2, PDF through ReportLab) | Blevis Allushi | contracts, explanations, chart modules |
| App | `app.py`, `ui/`, `app_pages/` | Each page's owner; shell by Blevis | everything above |

Nothing under `doom/` imports Streamlit, so the engines can be tested and reused without
the app, and the planned move to a custom web front end only replaces the top layer.

## Contracts

Everything that crosses a module boundary is a Pydantic model from `doom/contracts.py`,
so it can be validated, compared in tests and serialised to JSON.

| Model | Produced by | Used by |
|---|---|---|
| `DatasetProfile`, `FeatureSchema` | `profile_dataset` | planner, orchestrator, pages |
| `TaskPlan` | planner or the confirmation form | orchestrator, engines |
| `StatisticsResult` | `run_statistics` | Data analysis, report |
| `ExperimentResult` | `run_experiment` | Model Arena, What-if, report |
| `ClusteringResult` | `run_clustering` | Cluster Explorer, report |
| `AnalysisResult` | `execute_plan` | every result page, report |
| `PredictionResult` | `simulate` | What-if page |
| `RunMetadata` | engines | report (reproducibility section) |
| `DoomValidationError` | anything, for user-fixable problems | pages show its message and hint |

Changing a contract needs all three team members to agree.

## Safety rules built into the design

- **Allow-list.** `doom/agent/orchestrator.py` maps each task type to one engine function.
  No plan, from the user, the rules or the LLM, can name a function, and no generated
  code is ever run.
- **No leakage.** Supervised runs split train and test first, fit all preprocessing
  inside a scikit-learn `Pipeline` within each CV fold, pick the model on training CV
  only and touch the test set once. A run warns when an input seems to give the target
  away. Clustering leaves out the target, ID-like and
  label-like columns. Details: [`methodology.md`](methodology.md).
- **Always a baseline.** The model engine adds a Dummy model to every supervised run;
  the plan can't remove it.
- **The LLM is optional.** `DOOM_LLM_PROVIDER=none` is the default and the whole app works
  with it. Provider SDKs are imported only inside the adapter in `doom/agent/llm.py`.
  The LLM sees column names, types and summary numbers, never raw rows. Its rewording of
  the summary is used only if every number in it is unchanged.
- **Errors.** Engines raise `DoomValidationError(message, hint)` for problems the user can
  fix. `execute_plan` turns engine failures into an `AnalysisResult` with status `error`.
  `app.py` catches anything a page missed and shows a short message; tracebacks go to
  the terminal log only.
- **Reproducibility.** Every random step takes `random_state` from the plan (default 42),
  and `RunMetadata` records the dataset hash, seed, split, parameters and library
  versions. The report prints them.

## App state

The app keeps one chain of state per browser session in `ui/state.py`:
dataset → profile → proposal → plan → analysis → charts → what-if row. Changing an earlier stage
clears every later one, so a page never shows results from older data or an older plan.

Pages are thin: each one shows widgets, calls one `doom/` function per user action and
displays what comes back. Pages link to each other through the registry in `ui/nav.py`.

## Extending

| To add… | Change |
|---|---|
| A model | The model engine and `MODELS` in `doom/contracts.py` (a contract change) |
| A metric | The model engine and `METRICS` in `doom/contracts.py` (a contract change) |
| An LLM provider | One adapter class in `doom/agent/llm.py`, registered in its provider table; document its key variable in `.env.example` |
| A chart | The owner's chart module; return `(title, plotly figure)` pairs from the result object |
| A page | A file in `app_pages/` and one line in `ui/nav.py` |
