"""Compare a confirmed supervised analysis against its Dummy baseline."""

import streamlit as st

from doom.agent.explanations import fmt, metric_name, model_name
from doom.contracts import ExperimentResult
from doom.visualization.model_charts import experiment_figures
from ui import nav, state
from ui.common import need_dataset

st.title("Model arena")
if not need_dataset():
    st.stop()

analysis = state.get("analysis")
if (
    analysis is None
    or not analysis.plan.confirmed
    or not isinstance(analysis.results, ExperimentResult)
):
    st.info("Confirm and run a classification or regression analysis in the Assistant.")
    nav.link("assistant", "Go to Assistant")
    st.stop()

result = analysis.results
st.caption(f"{result.task.title()} for {analysis.plan.target}")
st.metric("Selected model", model_name(result.selected_model))
st.subheader("Holdout scores")
scores = []
for metric, score in result.holdout_metrics.items():
    baseline = result.baseline_holdout_metrics.get(metric)
    scores.append(
        {
            "Metric": metric_name(metric),
            "Selected model": fmt(score, metric),
            "Dummy baseline": fmt(baseline, metric) if baseline is not None else "Unavailable",
        }
    )
st.dataframe(scores, hide_index=True)
st.caption(f"Primary metric is {metric_name(result.metric)}.")

for warning in result.warnings:
    st.warning(warning)
if analysis.limitations:
    with st.expander("Limitations"):
        for limitation in analysis.limitations:
            st.write(limitation)

registered = {title for title, _ in state.get("figures", [])}
for title, figure in experiment_figures(result):
    st.subheader(title)
    st.plotly_chart(figure, theme=None)
    if title not in registered:
        state.add_figure(title, figure)

links = st.columns(2)
nav.link("simulator", "Try what-if", container=links[0])
nav.link("reports", "Download report", container=links[1])
