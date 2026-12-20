"""The app's pages in one place, so any entry script can run the app and pages link by key.

Paths are absolute, so linking works no matter which script started Streamlit
(``app.py`` or a local dev launcher).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

# Not "pages/": Streamlit treats a folder of that name next to app.py as an old-style
# multipage app. Then a server whose first request is a sub-page (e.g. a refreshed
# /dataset tab) runs page files directly, skipping app.py and its navigation and error
# handling, until someone opens the home page.
PAGES_DIR = Path(__file__).resolve().parent.parent / "app_pages"

# key: (section, file, title, icon)
SPEC: dict[str, tuple[str, str, str, str]] = {
    "overview": ("Start", "00_overview.py", "Overview", ":material/home:"),
    "assistant": ("Start", "06_assistant.py", "Assistant", ":material/chat:"),
    "dataset": ("Data", "01_dataset.py", "Dataset", ":material/upload:"),
    "analysis": ("Data", "02_analysis.py", "Data analysis", ":material/query_stats:"),
    "preprocessing": ("Data", "03_preprocessing.py", "Preprocessing", ":material/tune:"),
    "model_arena": ("Models", "04_model_arena.py", "Model arena", ":material/leaderboard:"),
    "clusters": ("Models", "05_clusters.py", "Cluster explorer", ":material/scatter_plot:"),
    "simulator": ("Decide", "07_simulator.py", "What-if", ":material/science:"),
    "reports": ("Decide", "08_reports.py", "Reports", ":material/description:"),
}

# Where each kind of analysis shows its results.
RESULT_PAGES: dict[str, str] = {
    "classification": "model_arena",
    "regression": "model_arena",
    "unsupervised": "clusters",
    "statistics": "analysis",
}

_pages: dict[str, Any] = {}


def results_page(task: str | None) -> str:
    """The page key that shows results for ``task`` (Model arena when there is none yet)."""
    return RESULT_PAGES.get(task or "", "model_arena")


def build() -> dict[str, list[Any]]:
    """Create the st.Page objects, grouped by section, for ``st.navigation``."""
    sections: dict[str, list[Any]] = {}
    for key, (section, file, title, icon) in SPEC.items():
        page = st.Page(str(PAGES_DIR / file), title=title, icon=icon, default=key == "overview")
        _pages[key] = page
        sections.setdefault(section, []).append(page)
    return sections


def page(key: str) -> Any:
    """The page for ``key``: the registered st.Page, or its absolute path."""
    return _pages.get(key) or str(PAGES_DIR / SPEC[key][1])


def link(key: str, label: str | None = None, container: Any = None) -> None:
    """A link to another page of the app."""
    _, _, title, icon = SPEC[key]
    (container or st).page_link(page(key), label=label or title, icon=icon)
