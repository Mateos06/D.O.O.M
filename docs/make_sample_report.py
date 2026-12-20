"""Regenerate docs/sample_report.html from the UCI Wine benchmark (A-11).

The sample report is produced by the real pipeline, with no LLM and no hand edits:
load the CSV, profile it, read the question with the deterministic rules, confirm the
proposed plan unchanged, run it and write the report.

    python datasets/benchmarks/download.py
    python docs/make_sample_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from doom.agent.orchestrator import execute_plan  # noqa: E402
from doom.agent.planner import interpret_question  # noqa: E402
from doom.data import load_csv, profile_dataset  # noqa: E402
from doom.reporting.generator import generate_report  # noqa: E402

DATA = ROOT / "datasets" / "benchmarks" / "wine.csv"
OUT = ROOT / "docs" / "sample_report.html"
QUESTION = "Predict the wine class based on its chemical properties."


def main() -> int:
    if not DATA.exists():
        print(f"Missing {DATA}. Run: python datasets/benchmarks/download.py", file=sys.stderr)
        return 1
    with DATA.open("rb") as fh:
        df = load_csv(fh, max_bytes=50 * 1024 * 1024)
    profile = profile_dataset(df)
    proposal = interpret_question(QUESTION, profile, llm=None)
    if proposal.plan is None or proposal.questions:
        print(f"The planner did not produce a ready plan: {proposal.questions}", file=sys.stderr)
        return 1
    plan = proposal.plan.model_copy(update={"confirmed": True})
    analysis = execute_plan(df, plan, profile)
    if analysis.status == "error":
        print(f"The analysis failed: {analysis.error}", file=sys.stderr)
        return 1
    OUT.write_bytes(generate_report(analysis, data=df))
    result = analysis.results
    print(f"Wrote {OUT.relative_to(ROOT)}: {analysis.task} on {plan.target!r}")
    print(f"selected {result.selected_model}, holdout {result.metric} {result.holdout_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
