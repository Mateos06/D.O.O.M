"""Data analysis page: statistics and exploratory data visualization."""

import pandas as pd
import streamlit as st

from doom.agent.orchestrator import execute_plan
from doom.contracts import StatisticsResult, TaskPlan
from doom.visualization.eda_charts import eda_figures
from ui import nav, state
from ui.common import need_dataset

st.html(
    """
    <style>
    [data-testid="stMain"] {
        background: radial-gradient(
            ellipse at 65% 0%,
            #152D20 0%,
            #0D140F 55%
        );
    }

    [data-testid="stMain"] .block-container {
        max-width: 1450px;
        padding-top: 5rem;
    }

    .doom-brand {
        font-size: 30px;
        font-weight: 700;
        letter-spacing: 12px;
        color: #E0EBE3;
    }

    .doom-subtitle {
        font-size: 11px;
        letter-spacing: 5px;
        color: #4DDA85;
        margin-top: 8px;
    }

    .doom-divider {
        height: 1px;
        background: #294536;
        margin-top: 20px;
        margin-bottom: 30px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #1B3023,
            #121D16
        );
        border: 1px solid #315942;
        border-radius: 10px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #E0EBE3;
        font-weight: 600;
    }

    [data-testid="stMetricLabel"] {
        color: #8AB49A;
    }



    [data-testid="stTabs"] button[aria-selected="true"] {
        color: #4DDA85;
    }

    [data-testid="stPlotlyChart"] {
        border: 1px solid #294536;
        border-radius: 10px;
        overflow: hidden;
    }
    </style>

    <div class="doom-brand">D O O M</div>
    <div class="doom-subtitle">DATA INTELLIGENCE</div>
    <div class="doom-divider"></div>
    """
)

st.title("Data analysis")

st.caption("Explore distributions, relationships and data quality.")

if not need_dataset():
    st.stop()

df = state.get("df")
profile = state.get("profile")

# Dataset overview
col1, col2, col3 = st.columns(3)

col1.metric("Rows", f"{profile.n_rows:,}")
col2.metric("Columns", profile.n_cols)
col3.metric("Duplicate rows", f"{profile.duplicates:,}")

st.divider()

# Run descriptive statistics
if st.button(
    "Run statistical analysis",
    width="stretch",
    key="doom_run_statistics",
):
    plan = TaskPlan(
        task="statistics",
        confirmed=True,
        source="manual",
    )

    with st.spinner("Analysing dataset..."):
        analysis = execute_plan(df, plan, profile)
        st.session_state["doom_eda_analysis"] = analysis
        st.session_state["doom_eda_source"] = "Data analysis"
        st.session_state.pop("doom_eda_figures", None)
        st.session_state.pop("doom_eda_chart_analysis", None)

# Keep local EDA independent of the Assistant's experiment.
local_analysis = state.get("doom_eda_analysis")
assistant_analysis = state.get("analysis")
available_analyses = {}

if local_analysis is not None and local_analysis.profile.dataset_hash == profile.dataset_hash:
    available_analyses["Data analysis"] = local_analysis

if (
    assistant_analysis is not None
    and assistant_analysis.task == "statistics"
    and assistant_analysis.profile.dataset_hash == profile.dataset_hash
):
    available_analyses["Assistant"] = assistant_analysis

analysis = None
if len(available_analyses) > 1:
    source = st.radio(
        "Analysis source",
        list(available_analyses),
        horizontal=True,
        key="doom_eda_source",
    )
    analysis = available_analyses[source]
elif available_analyses:
    analysis = next(iter(available_analyses.values()))

if (
    analysis is None
    or analysis.task != "statistics"
    or analysis.profile.dataset_hash != profile.dataset_hash
):
    st.info("Run statistical analysis to explore your dataset.")
    st.stop()

if analysis.status == "error":
    st.error(analysis.error)

    if analysis.error_hint:
        st.caption(analysis.error_hint)

    st.stop()

result = analysis.results

if not isinstance(result, StatisticsResult):
    st.error("Statistical results are not available.")
    st.stop()

# Generate EDA charts
if st.button(
    "Generate visualizations",
    width="stretch",
    key="doom_generate_charts",
):
    with st.spinner("Generating visualizations..."):
        st.session_state["doom_eda_figures"] = eda_figures(df, profile, result)
        st.session_state["doom_eda_chart_analysis"] = analysis

if state.get("doom_eda_chart_analysis") is analysis:
    figures = dict(state.get("doom_eda_figures", []))
else:
    figures = {}

# Analysis workspace
distributions, statistics, correlations, quality = st.tabs(
    [
        "Distributions",
        "Statistics",
        "Correlations",
        "Data quality",
    ]
)

with distributions:
    if not result.summary:
        st.info("No numeric features are available.")

    elif not figures:
        st.info("Generate visualizations to display charts.")

    else:
        column = st.selectbox(
            "Select a numerical feature",
            list(result.summary),
            key="doom_analysis_feature",
        )

        histogram = figures.get(f"Histogram: {column}")
        box_plot = figures.get(f"Box plot: {column}")

        if histogram is not None:
            st.plotly_chart(
                histogram,
                width="stretch",
                theme=None,
                key="doom_histogram",
            )

        if box_plot is not None:
            st.plotly_chart(
                box_plot,
                width="stretch",
                theme=None,
                key="doom_boxplot",
            )

        with st.expander("View all distributions"):
            for index, (title, figure) in enumerate(figures.items()):
                if title.startswith(("Histogram:", "Box plot:")):
                    st.plotly_chart(
                        figure,
                        width="stretch",
                        theme=None,
                        key=f"doom_all_{index}",
                    )

with statistics:
    st.subheader("Descriptive statistics")

    if result.summary:
        summary = pd.DataFrame.from_dict(
            result.summary,
            orient="index",
        )

        st.dataframe(
            summary,
            width="stretch",
        )
    else:
        st.info("No numerical statistics are available.")

with correlations:
    st.subheader("Feature relationships")

    heatmap = figures.get("Correlation heatmap")

    if heatmap is not None:
        st.plotly_chart(
            heatmap,
            width="stretch",
            theme=None,
            key="doom_heatmap",
        )
    elif not figures:
        st.info("Generate visualizations to display the heatmap.")
    else:
        st.info("No numerical correlations are available.")

    st.caption("Correlation measures association, not causation.")

with quality:
    st.subheader("Data-quality assessment")

    warnings = list(dict.fromkeys([*profile.warnings, *result.warnings]))

    if warnings:
        for warning in warnings:
            st.warning(warning)
    else:
        st.success("No data-quality warnings detected.")

    missingness = figures.get("Missing values")

    if missingness is not None:
        st.plotly_chart(
            missingness,
            width="stretch",
            theme=None,
            key="doom_missingness",
        )

    st.caption("Potential outliers are flagged, never removed automatically.")

st.divider()

nav.link("preprocessing", "Continue to preprocessing")
nav.link("reports", "Go to Assistant reports")
st.caption("Reports use the analysis from the Assistant, not the independent EDA result.")
