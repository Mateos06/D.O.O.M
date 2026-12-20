# AGENTS.md — Rules for AI coding agents on D.O.O.M.

This file tells **any** AI coding agent how to work in this repository: Claude Code, Codex, Cursor, Copilot, Gemini CLI, Aider, a local model or anything else. Each team member uses their own model, so these rules are deliberately tool-agnostic. If a rule here conflicts with a tool's default behaviour, **this file wins**. If it conflicts with a direct instruction from the human you are working for, follow the human and point out the conflict.

> **How each tool picks this file up**
> - Codex, Cursor, GitHub Copilot coding agent, Aider (`--read AGENTS.md`), Zed and most others read `AGENTS.md` natively or through a flag.
> - Claude Code reads `CLAUDE.md`, which imports this file (`@AGENTS.md`).
> - Gemini CLI reads it through `.gemini/settings.json` (`"context": {"fileName": ["AGENTS.md"]}`).
> - Anything else: paste this file and the knowledge base into the context at the start of the session.
>
> **The knowledge base and roadmap are internal and are not in Git.** Each member keeps local copies at `internal/PROJECT_KNOWLEDGE_BASE.md` and `internal/ROADMAP.md`; `internal/` is git-ignored. Get the current version from the team's private Claude artifact. If the file is missing, ask the human for it, and never recreate or guess its contents.

---

## 1. Read before you write

1. Read `internal/PROJECT_KNOWLEDGE_BASE.md` ("the KB": scope, architecture, contracts, method) and `internal/ROADMAP.md` (what is being worked on now; also internal, so ask the human if it's missing).
2. Run `git status` and `git log --oneline -10`, and read the files you are about to change. Do not assume that the structure in the knowledge base already exists; much of it is still a plan.
3. Find the **issue ID** (e.g. `D-03`, `M-05`, `A-02`) that your task belongs to. If there is none, ask the human before you start any sizeable work.

## 2. Ownership

| Area | Owner | Paths |
|---|---|---|
| Data Intelligence (Part 1) | Reina Qose | `doom/data/`, `doom/visualization/eda_charts.py`, `app_pages/01–03_*`, `notebooks/01_eda.ipynb`, `tests/test_data.py`, `tests/test_preprocessing.py` |
| Model Intelligence (Part 2) | Mateos Sharka | `doom/ml/`, `doom/visualization/model_charts.py`, `app_pages/04–05_*`, `notebooks/02–03_*`, `tests/test_models.py`, `docs/benchmarks.md`, `docs/methodology.md` |
| AI & Decision Intelligence (Part 3) | Blevis Allushi | `app.py`, `ui/`, `doom/agent/`, `doom/decision/`, `doom/reporting/`, `app_pages/00_*`, `app_pages/06–08_*`, `tests/test_agent.py`, `tests/test_integration.py`, `docs/user_guide.md` |
| Shared | All three | `doom/contracts.py`, `doom/config.py`, `requirements*.txt`, `pyproject.toml`, `.github/`, `tests/conftest.py`, `AGENTS.md`, the KB and roadmap (internal) |

- Change only the area of the person you are working for.
- If another owner's code has to change (a bug, a missing hook), **do not** edit it silently. Describe the change needed, or open an issue or draft PR and tag that owner.
- **Never change `doom/contracts.py` on your own initiative.** A contract change needs all three members to agree. Propose it in the PR description, with the reason and a list of affected callers.

## 3. Hard rules (non-negotiable)

1. **No fake results.** Never hard-code metrics, write placeholder outputs that look real, or write "TODO: return real value" code that returns plausible numbers. If something isn't built, raise `NotImplementedError` with a clear message.
2. **No leakage.** For supervised tasks: split first, put all preprocessing inside an sklearn `Pipeline`, run CV on train only, and touch the test set once. Clustering excludes the target and ID columns.
3. **Always a baseline.** Every supervised experiment includes a Dummy model on the same splits. No code path may skip it.
4. **No arbitrary code execution.** No `eval`, no `exec`, no `pickle.load` of user-supplied files, and no running of LLM-generated code. The orchestrator calls only allow-listed functions.
5. **The LLM is optional.** Every feature must work with `DOOM_LLM_PROVIDER=none`. Never import a provider SDK at module top level outside `doom/agent/llm.py`. Import it lazily inside the adapter.
6. **Internal docs stay internal.** Never copy KB content into committed files, PRs, issues, public docs or outside services beyond what the task needs. Never stage or commit anything under `internal/`.
7. **Raw data stays local.** Send the LLM metadata and aggregated results only, never raw rows, unless the user has explicitly opted in.
8. **No secrets in Git.** Keys go only in `.env` (git-ignored) or the environment. Do not print keys in logs or error messages.
9. **No UI logic in engines, no engine logic in UI. Keep pages thin.** `doom/*` never imports `streamlit`. A page only shows widgets, collects input, calls **one** `doom/*` function per user action and displays what it returns. Calculations, checks, validation, model calls and decisions go in `doom/*`, never in a page.
   - Test: if a line would still be needed with a different front end, it belongs in `doom/*`. Display formatting, layout and chart styling can stay in the page.
   - Results that cross into a page are Pydantic models from `doom/contracts.py`, so they serialise to JSON. Build charts from those result objects, not from data the page computes.
   - Don't use Streamlit-only components or workarounds for anything a user relies on.
10. **Determinism.** Every random operation takes `random_state` from the `TaskPlan` (default `42`).
11. **Stay in scope.** Deep learning, time series, RAG, vector DBs, auth and multi-agent systems are out of MVP scope (see KB §2). Don't add them, or their dependencies.

## 4. Code conventions

- Python **3.12**. Use type hints on all public functions, and Pydantic v2 models for anything crossing a module boundary.
- Formatting and linting: `ruff format` and `ruff check` (line length 100). Run both before every commit.
- Names: `snake_case` for functions and modules, `PascalCase` for Pydantic models, and model IDs as strings like `"logistic_regression"`.
- User-facing errors: raise `DoomValidationError(message, hint)` (defined in `doom/contracts.py`). Pages catch it and show `message` + `hint`. Never show a raw traceback to the user.
- Keep functions small and pure where you can: DataFrame in, result model out.
- Before adding a dependency, check it isn't already covered by the stack in KB §5. Pin it in `requirements.txt`, and say why in the PR.
- Create files only where KB §5.2 puts them. Don't create empty modules just to match the tree.

## 5. Tests

- Every new function gets at least one test, and every bug fix gets a regression test.
- Use the small in-memory fixtures in `tests/conftest.py`. Unit tests must not download data or call an LLM. Mark anything that does with `@pytest.mark.network` or `@pytest.mark.llm`; those are skipped by default.
- Check metrics against values computed by hand on tiny inputs, not against the function under test.
- `python -m pytest -q` must pass before you say the work is done. Report the real output.

## 6. Git and pull requests

- **Never commit to `main` directly.** Work on `feature/data-*`, `feature/ml-*`, `feature/agent-*` or `docs/*` branches. PRs go into `main`, after one review from another member and green CI.
- **Don't add AI co-author trailers** (`Co-Authored-By: <AI tool>` or similar) to commits or PRs. The human is the author.
- Commit messages are imperative and start with the issue ID: `D-03: detect semicolon delimiter in load_csv`.
- Commit, push or open a PR only when the human asks.
- Every PR description includes: the issue ID, what changed, **how it was verified** (commands and their real output), what was not tested, and any contract impact.
- Never force-push to shared branches. Never rewrite another member's history.

## 7. Honest reporting

At the end of every task, tell the human:

1. What you changed (files).
2. What you ran to check it, and the real result.
3. What you **didn't** check, or couldn't.
4. Open questions or follow-ups, including any change needed in another owner's area.

Never claim a feature, benchmark, deployment or test run is finished without having verified it in this session. If a benchmark number differs from the KB, report the new number and the setup that produced it; don't adjust code until the number matches.

## 8. Useful commands

```bash
python -m pip install -r requirements.txt
python -m pytest -q                       # unit + integration (offline)
python -m pytest -q -m "network or llm"   # opt-in slow tests
ruff format . && ruff check .
python -m streamlit run app.py            # with DOOM_LLM_PROVIDER=none by default
```

## 9. Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `DOOM_LLM_PROVIDER` | `none` | `none` or `anthropic` today; add adapters in `doom/agent/llm.py` |
| `DOOM_LLM_MODEL` | — | Model ID for the chosen provider (`anthropic` defaults to `claude-opus-5-5`) |
| `<PROVIDER>_API_KEY` | — | The provider's usual key variable, e.g. `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GEMINI_API_KEY` |
| `DOOM_MAX_UPLOAD_MB` | `50` | Upload size limit |
| `DOOM_SEED` | `42` | Default `random_state` |

Keep `.env.example` in sync whenever you add a variable.
