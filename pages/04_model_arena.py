"""Model arena page: leaderboard vs baseline, metrics, importance (owner: Mateos, M-07/M-08)."""

import streamlit as st

from ui.common import placeholder

st.title("Model arena")
placeholder(
    "Mateos",
    "M-07, M-08",
    "Compare models against the baseline: leaderboard, "
    "confusion matrix or residuals, feature importance.",
)
