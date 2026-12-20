"""Smoke tests: every page renders without exceptions (Streamlit AppTest, headless)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from doom.contracts import TaskPlan
from tests.conftest import make_experiment

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = [
    "pages/00_overview.py",
    "pages/01_dataset.py",
    "pages/02_analysis.py",
    "pages/03_preprocessing.py",
    "pages/04_model_arena.py",
    "pages/05_clusters.py",
    "pages/06_assistant.py",
    "pages/07_simulator.py",
    "pages/08_reports.py",
]


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_empty(page):
    at = _app()
    at.run()
    at.switch_page(page).run()
    assert not at.exception, at.exception


def test_assistant_flow(wine_df, wine_profile):
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("pages/06_assistant.py").run()
    at.text_area(key="question").input("Predict the wine class based on its chemistry")
    at.button[0].click().run()  # "Draft a plan" (form submit)
    assert not at.exception, at.exception
    assert at.selectbox(key="plan_task").value == "classification"
    assert at.selectbox(key="plan_target").value == "class"
    # Confirm and run: Mateos's engine isn't built yet, so we expect a clear message.
    next(b for b in at.button if b.label == "Confirm and run").click().run()
    assert not at.exception, at.exception
    analysis = at.session_state["analysis"]
    assert analysis.plan.confirmed and analysis.plan.target == "class"
    if analysis.status == "error":
        assert any("isn't available yet" in e.value for e in at.error)


def test_simulator_and_report_with_trained_model(wine_df, wine_profile, wine_classifier):
    pipe, X = wine_classifier
    feats = list(X.columns)
    result = make_experiment(
        fitted_pipeline=pipe,
        feature_names=feats,
        feature_ranges={c: (float(X[c].min()), float(X[c].max())) for c in feats},
    )
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    analysis = execute_plan(
        wine_df, plan, wine_profile, engines={"classification": lambda df, p: result}
    )
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.run()
    at.switch_page("pages/07_simulator.py").run()
    assert not at.exception, at.exception
    at.number_input(key="sim_proline").set_value(2500.0).run()
    assert not at.exception, at.exception
    assert any("outside the training range" in w.value for w in at.warning)

    at.switch_page("pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert any("0.950" in m.value for m in at.markdown)


def test_assistant_clustering_form_leaves_out_label(wine_df, wine_profile):
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("pages/06_assistant.py").run()
    at.text_area(key="question").input("Are there natural groups of wines?")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key="plan_task").value == "unsupervised"
    features = next(m for m in at.multiselect if m.label == "Input columns").value
    assert "class" not in features and len(features) == 13


# AppTest's switch_page runs a page file directly, without app.py, so the safety-net
# tests below use the default page (Overview), which does go through app.py.


def test_page_bug_shows_message_not_traceback(wine_df, wine_profile):
    """A-09: an unexpected error on a page is caught by app.py and shown as a message."""
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["analysis"] = "not an analysis"  # makes the Overview page fail
    at.run()
    assert not at.exception, at.exception
    assert any("Something went wrong" in e.value for e in at.error)
    assert not any("Traceback" in str(e.value) for e in at.error)


def test_validation_error_escaping_a_page_is_shown(monkeypatch):
    """A-09: a DoomValidationError a page forgot to catch shows its message and hint."""
    from doom.contracts import DoomValidationError
    from ui import nav

    def boom(*args, **kwargs):
        raise DoomValidationError("That step can't be used.", "Try another one.")

    monkeypatch.setattr(nav, "link", boom)
    at = _app()
    at.run()
    assert not at.exception, at.exception
    assert any("can't be used" in e.value for e in at.error)
    assert any("Try another one." in c.value for c in at.caption)


def test_reports_page_statistics_report_has_eda_charts(monkeypatch, wine_df, wine_profile):
    """A-07: the Reports page passes the dataset in, so statistics reports get charts."""
    from doom.agent.orchestrator import execute_plan
    from doom.data import run_statistics
    from doom.reporting import generator

    built = []
    real = generator.generate_report

    def spy(*args, **kwargs):
        built.append(real(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(generator, "generate_report", spy)

    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"statistics": run_statistics})
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.run()
    at.switch_page("pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert at.get("download_button"), "no download offered"
    assert any(b"<h2>Correlation heatmap</h2>" in report for report in built)


def test_reports_page_offers_pdf(wine_df, wine_profile):
    """S-06: the Reports page offers the PDF next to the HTML report."""
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    analysis = execute_plan(
        wine_df, plan, wine_profile, engines={"classification": lambda df, p: make_experiment()}
    )
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.run()
    at.switch_page("pages/08_reports.py").run()
    assert not at.exception, at.exception
    labels = [b.proto.label for b in at.get("download_button")]
    assert "Download HTML report" in labels and "Download PDF report" in labels
