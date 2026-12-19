"""Overview page: where you are in the workflow (owner: Blevis, A-01)."""

import streamlit as st

from ui import state

st.title("D.O.O.M.")
st.write(
    "Upload a CSV, ask a question in plain English, and get an analysis that is "
    "checked against a baseline, reproducible and explained."
)

profile = state.get("profile")
plan = state.get("plan")
analysis = state.get("analysis")

steps = [
    (
        "Load a dataset",
        profile is not None,
        "pages/01_dataset.py",
        f"{profile.n_rows:,} rows × {profile.n_cols} columns" if profile else None,
    ),
    (
        "Ask a question and confirm the plan",
        plan is not None and plan.confirmed,
        "pages/06_assistant.py",
        f"{plan.task}" + (f" on {plan.target}" if plan and plan.target else "") if plan else None,
    ),
    (
        "Review the results",
        analysis is not None and analysis.status != "error",
        "pages/04_model_arena.py",
        analysis.status if analysis else None,
    ),
    ("Try what-if scenarios (prediction tasks)", None, "pages/07_simulator.py", None),
    ("Download the report", None, "pages/08_reports.py", None),
]

for label, done, page, detail in steps:
    with st.container(border=True):
        cols = st.columns([0.08, 0.62, 0.3], vertical_alignment="center")
        cols[0].markdown(":material/check_circle:" if done else ":material/radio_button_unchecked:")
        cols[1].markdown(f"**{label}**" + (f"  \n{detail}" if detail else ""))
        cols[2].page_link(page, label="Open")

st.caption(state.llm_status())
st.caption("Predictions describe associations in your data, not cause and effect.")
