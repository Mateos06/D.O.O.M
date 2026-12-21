"""Reports page: summary, HTML and PDF reports, saved experiment (owner: Blevis).

Issues A-07, A-08, S-05 and S-06.
"""

from datetime import date

import streamlit as st

from doom.agent.experiments import save_experiment
from doom.agent.explanations import explain, polish
from doom.contracts import DoomValidationError
from doom.reporting.generator import generate_report
from ui import nav, state
from ui.common import need_dataset, show_error

st.title("Reports")
if not need_dataset():
    st.stop()

analysis = state.get("analysis")
if analysis is None:
    st.info("Run an analysis first.")
    nav.link("assistant", "Go to Assistant")
    st.stop()

if analysis.status == "error":
    # Nothing to report: say why the analysis failed and how to fix it instead.
    show_error(
        DoomValidationError(analysis.error or "The analysis failed.", analysis.error_hint or "")
    )
    st.info("Fix the problem and run the analysis again to get a report.")
    nav.link("assistant", "Go to Assistant")
    st.stop()

# Each file and the LLM rewording are made once per analysis, not on every rerun.
llm, _ = state.llm()
paragraphs = explain(analysis)
if llm is not None and st.toggle(
    "Reword the summary with the language model",
    help="The new wording is used only if every number is unchanged.",
):
    with st.spinner("Rewording…"):
        paragraphs = state.cached("polished", analysis, lambda: polish(paragraphs, llm))

st.subheader("Summary")
for para in paragraphs:
    st.write(para)
if analysis.limitations:
    st.subheader("Limitations")
    for item in analysis.limitations:
        st.write(f"- {item}")

try:
    with st.spinner("Preparing the reports…"):
        report = state.cached(
            "report_html",
            analysis,
            lambda: generate_report(
                analysis, "html", explanations=paragraphs, data=state.get("df")
            ),
            tuple(paragraphs),
        )
except DoomValidationError as exc:
    show_error(exc)
else:
    st.download_button(
        "Download HTML report",
        data=report,
        mime="text/html",
        type="primary",
        file_name=f"doom-report-{analysis.task}-{date.today().isoformat()}.html",
    )

try:
    pdf = state.cached(
        "report_pdf",
        analysis,
        lambda: generate_report(analysis, "pdf", explanations=paragraphs),
        tuple(paragraphs),
    )
except DoomValidationError as exc:
    show_error(exc)
else:
    st.download_button(
        "Download PDF report",
        data=pdf,
        mime="application/pdf",
        file_name=f"doom-report-{analysis.task}-{date.today().isoformat()}.pdf",
    )
    st.caption("The PDF has the same numbers; the interactive charts are in the HTML report.")

# --- Save the experiment (S-05) -----------------------------------------------------------
try:
    experiment = state.cached("experiment_json", analysis, lambda: save_experiment(analysis))
except DoomValidationError as exc:
    st.caption(f"Experiment can't be saved: {exc.message}")
else:
    st.download_button(
        "Download experiment (JSON)",
        data=experiment,
        mime="application/json",
        file_name=f"doom-experiment-{analysis.task}-{date.today().isoformat()}.json",
        key="download_experiment",
    )
    st.caption(
        "Saves the plan and results, not the model or your data. Load it on the Assistant "
        "page with the same CSV to re-run it and check the numbers reproduce."
    )
