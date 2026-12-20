"""Reports page: explanations and the downloadable HTML report (owner: Blevis, A-07/A-08)."""

from datetime import date

import streamlit as st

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

llm, _ = state.llm()
paragraphs = explain(analysis)
if llm is not None and st.toggle(
    "Reword the summary with the language model",
    help="The new wording is used only if every number is unchanged.",
):
    with st.spinner("Rewording…"):
        paragraphs = polish(paragraphs, llm)

st.subheader("Summary")
for para in paragraphs:
    st.write(para)
if analysis.limitations:
    st.subheader("Limitations")
    for item in analysis.limitations:
        st.write(f"- {item}")

try:
    report = generate_report(analysis, "html", explanations=paragraphs, data=state.get("df"))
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
    pdf = generate_report(analysis, "pdf", explanations=paragraphs)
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
