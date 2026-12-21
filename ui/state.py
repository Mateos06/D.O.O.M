"""Session-state helpers shared by all pages (Streamlit-only; ``doom/`` never imports this).

State flows in one direction: dataset -> profile -> plan -> analysis. Changing an
earlier stage clears every later stage, so stale results are never shown.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pandas as pd
import streamlit as st

from doom.agent.llm import LLMClient, get_llm
from doom.config import get_settings
from doom.contracts import AnalysisResult, DatasetProfile, TaskPlan

# Order matters: clearing a stage clears everything after it.
STAGES = ("df", "profile", "proposal", "plan", "analysis", "figures", "sim_base")
_CACHE = "derived_cache"


def get(key: str, default: Any = None) -> Any:
    return st.session_state.get(key, default)


def clear_from(stage: str) -> None:
    for key in STAGES[STAGES.index(stage) :]:
        st.session_state.pop(key, None)
    st.session_state.pop(_CACHE, None)  # everything in it was derived from these stages


def cached[T](name: str, owner: Any, build: Callable[[], T], *inputs: Any) -> T:
    """``build()``, computed once for this ``owner`` object (e.g. the current analysis).

    A page reruns on every click; this keeps slow or costly work (report files, an LLM
    call) from running again while ``owner`` and ``inputs`` stay the same. Identity, not
    equality, is checked, and the owner is kept alive with the value, so a new object can
    never pick up an old value. An exception is not cached.
    """
    store = st.session_state.setdefault(_CACHE, {})
    hit = store.get(name)
    if hit is not None and hit[0] is owner and hit[1] == inputs:
        return hit[2]
    value = build()
    store[name] = (owner, inputs, value)
    return value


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


def plan_key(name: str) -> str:
    """Key for a plan-form widget, e.g. ``plan_task@2``.

    The number changes with :func:`new_plan_form`. A Streamlit widget with a key keeps its
    identity when its default changes, so the browser would keep showing (and send back)
    the old choice; a new key makes the browser build a fresh widget with the new default.
    """
    return f"plan_{name}@{get('plan_form', 0)}"


def new_plan_form() -> None:
    """Show a freshly drafted or loaded plan: drop the old form's values, use new keys."""
    for key in [k for k in st.session_state if str(k).startswith("plan_") and "@" in str(k)]:
        del st.session_state[key]
    st.session_state["plan_form"] = get("plan_form", 0) + 1


def sim_key(feature: str) -> str:
    """Key for a what-if input. It changes with :func:`new_sim_form`, like a plan key."""
    return f"sim_{feature}@{get('sim_form', 0)}"


def new_sim_form() -> None:
    """Show the what-if inputs with their starting values again.

    Dropping the old values isn't enough: the browser would keep showing them while the
    prediction used the starting ones.
    """
    st.session_state["sim_form"] = get("sim_form", 0) + 1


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
