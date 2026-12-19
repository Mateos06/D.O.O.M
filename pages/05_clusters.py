"""Explore the clusters from a confirmed unsupervised analysis."""

import pandas as pd
import streamlit as st

from doom.contracts import ClusteringResult
from doom.visualization.model_charts import clustering_figures
from ui import nav, state
from ui.common import need_dataset

st.title("Cluster explorer")
if not need_dataset():
    st.stop()

analysis = state.get("analysis")
if (
    analysis is None
    or not analysis.plan.confirmed
    or not isinstance(analysis.results, ClusteringResult)
):
    st.info("Confirm and run a clustering analysis in the Assistant.")
    nav.link("assistant", "Go to Assistant")
    st.stop()

result = analysis.results
summary = st.columns(2)
summary[0].metric("Selected k", result.k)
silhouette = result.silhouette_by_k.get(result.k)
summary[1].metric("Silhouette", f"{silhouette:.3f}" if silhouette is not None else "Unavailable")
with st.expander("Features used"):
    st.write(", ".join(result.features_used))

for warning in result.warnings:
    st.warning(warning)
if analysis.limitations:
    with st.expander("Limitations"):
        for limitation in analysis.limitations:
            st.write(limitation)

registered = {title for title, _ in state.get("figures", [])}
for title, figure in clustering_figures(result):
    st.subheader(title)
    st.plotly_chart(figure, theme=None)
    if title not in registered:
        state.add_figure(title, figure)

st.subheader("Cluster profiles")
st.caption("Feature means in their original units.")
st.dataframe(pd.DataFrame.from_dict(result.cluster_profiles, orient="index").rename_axis("Cluster"))
nav.link("reports", "Download report")
