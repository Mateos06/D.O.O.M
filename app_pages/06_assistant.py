"""Assistant page: question -> draft plan -> user confirmation -> run (owner: Blevis, A-04).

The confirmation form doubles as the manual task selector, so the page works with no LLM.
"""

import streamlit as st
from pydantic import ValidationError

from doom.agent.experiments import restore_experiment
from doom.agent.explanations import explain, metric_name, model_name
from doom.agent.orchestrator import execute_plan
from doom.agent.planner import PlanProposal, interpret_question, proposed_features
from doom.config import get_settings
from doom.contracts import METRICS, MODELS, DoomValidationError, TaskPlan
from ui import nav, state
from ui.common import invalid_plan_message, need_dataset, show_error

st.title("Assistant")
if not need_dataset():
    st.stop()

df = state.get("df")
profile = state.get("profile")
settings = get_settings()
llm, _ = state.llm()

TASK_LABELS = {
    "statistics": "Describe the data (statistics)",
    "classification": "Predict a category (classification)",
    "regression": "Predict a number (regression)",
    "unsupervised": "Find groups (clustering)",
}

# --- 0. Saved experiment (S-05) -----------------------------------------------------------
with st.expander("Load a saved experiment"):
    saved_file = st.file_uploader(
        "Experiment file (.json from the Reports page)", type=["json"], key="experiment_file"
    )
    if st.button("Load and re-run", disabled=saved_file is None, key="experiment_load"):
        try:
            with st.spinner("Re-running the saved experiment…"):
                restored = restore_experiment(saved_file.getvalue(), df, profile)
        except DoomValidationError as exc:
            show_error(exc)
        else:
            # Show the saved plan in the form below, exactly like a freshly drafted one.
            state.clear_from("proposal")
            state.new_plan_form()
            st.session_state["proposal"] = restored.proposal
            state.set_plan(restored.analysis.plan)
            state.set_analysis(restored.analysis)
            check = restored.check
            (st.success if check.reproduced else st.warning)(check.message)
            for note in check.notes:
                st.caption(note)

# --- 1. Question ------------------------------------------------------------------------
with st.form("ask"):
    question = st.text_area(
        "What do you want to know?",
        placeholder="e.g. Predict the wine class based on its chemical properties.",
        key="question",
    )
    asked = st.form_submit_button("Draft a plan", type="primary")
if asked:
    with st.spinner("Reading your question…"):
        state.clear_from("proposal")
        state.new_plan_form()
        st.session_state["proposal"] = interpret_question(question, profile, llm)

proposal: PlanProposal | None = state.get("proposal")
draft = proposal.plan if proposal else None
defaults = draft if draft else TaskPlan(task="statistics", random_state=settings.seed)
if proposal:
    for note in proposal.notes:
        st.caption(note)
    for q in proposal.questions:
        st.warning(q)
    if proposal.ready_to_confirm:
        st.success("Here's the plan. Check it below and confirm to run it.")
else:
    st.caption("Or skip the question and set up the analysis yourself below.")

# --- 2. Confirm (or build manually) -------------------------------------------------------
st.subheader("Plan")
tasks = list(TASK_LABELS)
task = st.selectbox(
    "Analysis",
    tasks,
    format_func=TASK_LABELS.get,
    index=tasks.index(draft.task) if draft else 0,
    key=state.plan_key("task"),
)

target = None
if task in ("classification", "regression"):
    candidates = (proposal.target_candidates if proposal else []) or []
    default_target = (
        draft.target if draft and draft.target else candidates[0] if candidates else None
    )
    options = profile.columns
    target = st.selectbox(
        "Column to predict",
        options,
        index=options.index(default_target) if default_target in options else None,
        placeholder="Choose a column",
        key=state.plan_key("target"),
    )

features = None
if task != "statistics":
    proposed = (
        draft.features
        if draft and draft.task == task and draft.features
        else proposed_features(profile, target, task)
    )
    features = st.multiselect(
        "Input columns",
        [c for c in profile.columns if c != target],
        default=proposed,
        key=state.plan_key(f"features_{target}"),
        help="ID-like, text, date and constant columns are left out by default.",
    )

models, metric = [], None
c1, c2 = st.columns(2)
if task in MODELS:
    models = c1.multiselect(
        "Candidate models",
        MODELS[task],
        default=draft.models if draft and draft.task == task and draft.models else MODELS[task],
        format_func=model_name,
        key=state.plan_key(f"models_{task}"),
        help="The baseline is always added automatically.",
    )
if task in METRICS:
    default_metric = draft.metric if draft and draft.task == task and draft.metric else None
    opts = list(METRICS[task])
    metric = c2.selectbox(
        "Primary metric (fixed before running)",
        opts,
        index=opts.index(default_metric) if default_metric in opts else 0,
        format_func=metric_name,
        key=state.plan_key(f"metric_{task}"),
    )

with st.expander("Validation settings"):
    s1, s2, s3 = st.columns(3)
    test_size = s1.slider(
        "Test set share", 0.1, 0.5, defaults.test_size, 0.05, key=state.plan_key("test_size")
    )
    cv_folds = s2.number_input(
        "CV folds",
        2,
        settings.max_cv_folds,
        min(defaults.cv_folds, settings.max_cv_folds),
        key=state.plan_key("cv"),
    )
    seed = s3.number_input(
        "Random seed", 0, 2**31 - 1, defaults.random_state, key=state.plan_key("seed")
    )
    k_range = (2, 8)
    if task == "unsupervised":
        lo, hi = defaults.k_range
        k_range = st.slider(
            "Numbers of clusters to try",
            2,
            settings.max_k,
            (min(lo, settings.max_k), min(hi, settings.max_k)),
            key=state.plan_key("k"),
        )

if st.button("Confirm and run", type="primary"):
    try:
        plan = TaskPlan(
            task=task,
            target=target,
            features=features,
            models=models,
            metric=metric,
            test_size=test_size,
            cv_folds=int(cv_folds),
            random_state=int(seed),
            k_range=tuple(k_range),
            confirmed=True,
            question=question or None,
            source=proposal.source if proposal and draft and draft.task == task else "manual",
        )
    except ValidationError as exc:
        st.error("This plan isn't valid: " + invalid_plan_message(exc))
        st.caption("Fix the plan settings above and press Confirm and run again.")
    else:
        state.set_plan(plan)
        with st.spinner("Running the analysis…"):
            state.set_analysis(execute_plan(df, plan, profile))

# --- 3. Outcome ---------------------------------------------------------------------------
analysis = state.get("analysis")
if analysis:
    st.subheader("Result")
    if analysis.status == "error":
        st.error(analysis.error)
        if analysis.error_hint:
            st.caption(analysis.error_hint)
    else:
        for para in explain(analysis):
            st.write(para)
        if analysis.task != "statistics":  # those are listed on the Data analysis page
            for warning in analysis.results.warnings:
                st.warning(warning)
        if analysis.limitations:
            with st.expander("Limitations"):
                for item in analysis.limitations:
                    st.write(f"- {item}")
        cols = st.columns(3)
        if analysis.task in ("classification", "regression"):
            nav.link("model_arena", container=cols[0])
            nav.link("simulator", "Try what-if", container=cols[1])
        elif analysis.task == "unsupervised":
            nav.link("clusters", container=cols[0])
        else:
            nav.link("analysis", container=cols[0])
        nav.link("reports", "Download report", container=cols[2])
