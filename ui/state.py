"""Session-state helpers shared by all pages (Streamlit-only; ``doom/`` never imports this).

State flows in one direction: dataset -> profile -> plan -> analysis. Changing an
earlier stage clears every later stage, so stale results are never shown.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from doom.agent.llm import LLMClient, get_llm
from doom.config import get_settings
from doom.contracts import AnalysisResult, DatasetProfile, TaskPlan

# Order matters: clearing a stage clears everything after it.
STAGES = ("df", "profile", "proposal", "plan", "analysis", "figures", "sim_base")


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def clear_from(stage: str) -> None:
    for key in STAGES[STAGES.index(stage) :]:
        st.session_state.pop(key, None)


def set_dataset(df: pd.DataFrame, profile: DatasetProfile) -> None:
    """Store a new dataset; clears plans and results if the data changed."""
    current: DatasetProfile | None = get("profile")
    if current is None or current.dataset_hash != profile.dataset_hash:
        clear_from("df")
    st.session_state["df"] = df
    st.session_state["profile"] = profile


def set_plan(plan: TaskPlan) -> None:
    clear_from("plan")
    st.session_state["plan"] = plan


def set_analysis(analysis: AnalysisResult) -> None:
    clear_from("analysis")
    st.session_state["analysis"] = analysis


def add_figure(title: str, figure: Any) -> None:
    """Chart modules call this so the report can include the figure."""
    st.session_state.setdefault("figures", []).append((title, figure))


@st.cache_resource(show_spinner=False)
def llm() -> tuple[LLMClient | None, str | None]:
    return get_llm(get_settings())


def llm_status() -> str:
    client, problem = llm()
    if client is not None:
        return f"Assistant: {client.name} · {getattr(client, 'model', '')}".strip(" ·")
    if problem:
        return f"Assistant: rules only. {problem}"
    return "Assistant: rules only (no LLM configured)"
