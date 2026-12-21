"""Smoke tests: every page renders without exceptions (Streamlit AppTest, headless)."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from doom.contracts import TaskPlan
from tests.conftest import make_experiment

APP = str(Path(__file__).resolve().parent.parent / "app.py")

PAGES = [
    "app_pages/00_overview.py",
    "app_pages/01_dataset.py",
    "app_pages/02_analysis.py",
    "app_pages/03_preprocessing.py",
    "app_pages/04_model_arena.py",
    "app_pages/05_clusters.py",
    "app_pages/06_assistant.py",
    "app_pages/07_simulator.py",
    "app_pages/08_reports.py",
]


def _plan_key(at: AppTest, name: str) -> str:
    """The Assistant form's widget key, as ``ui.state.plan_key`` builds it."""
    # AppTest session state has no .get()
    version = at.session_state["plan_form"] if "plan_form" in at.session_state else 0  # noqa: SIM401
    return f"plan_{name}@{version}"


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
    at.switch_page("app_pages/06_assistant.py").run()
    at.text_area(key="question").input("Predict the wine class based on its chemistry")
    next(b for b in at.button if b.label == "Draft a plan").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key=_plan_key(at, "task")).value == "classification"
    assert at.selectbox(key=_plan_key(at, "target")).value == "class"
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
    at.switch_page("app_pages/07_simulator.py").run()
    assert not at.exception, at.exception
    at.number_input(key="sim_proline@0").set_value(2500.0).run()
    assert not at.exception, at.exception
    assert any("outside the training range" in w.value for w in at.warning)

    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert any("0.950" in m.value for m in at.markdown)


def test_assistant_clustering_form_leaves_out_label(wine_df, wine_profile):
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("app_pages/06_assistant.py").run()
    at.text_area(key="question").input("Are there natural groups of wines?")
    next(b for b in at.button if b.label == "Draft a plan").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key=_plan_key(at, "task")).value == "unsupervised"
    features = next(m for m in at.multiselect if m.label == "Input columns").value
    assert "class" not in features and len(features) == 13


# Every page, the default one and the others, runs through app.py and its safety net.


def test_sub_pages_run_through_app_py(wine_df, wine_profile):
    """Regression: with a folder named pages/, Streamlit ran sub-pages without app.py."""
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["analysis"] = "not an analysis"  # makes the Reports page fail
    at.run()
    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert any("Something went wrong" in e.value for e in at.error)
    assert any("Assistant:" in c.value for c in at.sidebar.caption)  # app.py's sidebar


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
    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert at.get("download_button"), "no download offered"
    assert any(b"<h2>Correlation heatmap</h2>" in report for report in built)


def test_reports_page_builds_each_file_and_rewording_once(monkeypatch, wine_df, wine_profile):
    """Reruns (any click) reuse the report files and the LLM rewording of this analysis."""
    from doom.agent import experiments
    from doom.agent.orchestrator import execute_plan
    from doom.reporting import generator
    from ui import state as ui_state

    calls = {"html": 0, "pdf": 0, "json": 0, "llm": 0}
    real_report, real_save = generator.generate_report, experiments.save_experiment

    def report_spy(analysis, fmt="html", **kwargs):
        calls[fmt] += 1
        return real_report(analysis, fmt, **kwargs)

    def save_spy(analysis):
        calls["json"] += 1
        return real_save(analysis)

    class FakeLLM:
        name = "fake"

        def complete_json(self, system, user, schema):
            calls["llm"] += 1
            return {"paragraphs": [f"{p} Put simply." for p in user.split("\n\n")]}

    monkeypatch.setattr(generator, "generate_report", report_spy)
    monkeypatch.setattr(experiments, "save_experiment", save_spy)
    monkeypatch.setattr(ui_state, "llm", lambda: (FakeLLM(), None))

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = execute_plan(wine_df, plan, wine_profile)
    at.run()
    at.switch_page("app_pages/08_reports.py").run()
    at.run()
    assert calls == {"html": 1, "pdf": 1, "json": 1, "llm": 0}

    at.toggle[0].set_value(True).run()  # reworded text: new files, one LLM call
    at.run()
    at.run()
    assert not at.exception, at.exception
    assert calls == {"html": 2, "pdf": 2, "json": 1, "llm": 1}
    assert any("Put simply." in m.value for m in at.markdown)


# --- A-09: bad inputs on each user action give a message and a hint, never a traceback ---


def _upload(content: bytes) -> AppTest:
    at = _app()
    at.run()
    at.switch_page("app_pages/01_dataset.py").run()
    at.file_uploader(key="doom_dataset_upload").upload("data.csv", content, "text/csv").run()
    at.button(key="doom_load_dataset").click().run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "empty"),
        (b"\x89PNG\r\n\x1a\n\x00\x00", "Binary file"),
        (b"a,b,c\n", "empty"),
        (b"a,b\n1,2\n3\n", "Line 3 has 1 value, but the header has 2 columns"),
        (b"a,a\n1,2\n", "Duplicate column names"),
    ],
)
def test_dataset_page_bad_upload_shows_message_and_hint(content, message):
    at = _upload(content)
    assert any(message in e.value for e in at.error), [e.value for e in at.error]
    assert "profile" not in at.session_state  # nothing was loaded
    assert len(at.caption) > 1  # the hint is shown under the message


def test_dataset_page_enforces_upload_limit(monkeypatch):
    monkeypatch.setenv("DOOM_MAX_UPLOAD_MB", "1")
    at = _upload(b"a,b\n" + b"1,2\n" * 300_000)  # about 1.2 MB
    assert any("1 MB limit" in e.value for e in at.error), [e.value for e in at.error]


def test_dataset_page_loads_latin1_file():
    at = _upload("name,v\ncaf\xe9,1\nna\xefve,2\n".encode("latin-1"))
    assert not at.error
    assert at.session_state["profile"].n_rows == 2


def _with_data(df) -> AppTest:
    from tests.conftest import make_profile

    at = _app()
    at.session_state["df"] = df
    at.session_state["profile"] = make_profile(df)
    at.run()
    return at


def test_assistant_invalid_plan_is_readable():
    import pandas as pd

    at = _with_data(pd.DataFrame({"a": range(30), "y": ["p", "q"] * 15}))
    at.switch_page("app_pages/06_assistant.py").run()
    at.selectbox(key=_plan_key(at, "task")).set_value("classification").run()  # no target picked
    next(b for b in at.button if b.label == "Confirm and run").click().run()
    assert not at.exception, at.exception
    errors = [e.value for e in at.error]
    assert any("needs a target column" in e for e in errors), errors
    assert not any("Value error" in e for e in errors)


def test_assistant_class_with_one_member_shows_hint():
    import pandas as pd

    at = _with_data(pd.DataFrame({"a": range(30), "y": ["p"] * 29 + ["q"]}))
    at.switch_page("app_pages/06_assistant.py").run()
    at.selectbox(key=_plan_key(at, "task")).set_value("classification").run()
    at.selectbox(key=_plan_key(at, "target")).set_value("y").run()
    next(b for b in at.button if b.label == "Confirm and run").click().run()
    assert not at.exception, at.exception
    assert at.session_state["analysis"].status == "error"
    assert any("fewer than two" in e.value for e in at.error), [e.value for e in at.error]
    assert any("rare classes" in c.value for c in at.caption)


def test_reports_page_with_failed_analysis_explains_instead_of_offering_report(
    wine_df, wine_profile
):
    from doom.agent.orchestrator import execute_plan
    from doom.contracts import DoomValidationError

    def refuse(df, p):
        raise DoomValidationError("Bad target.", "Pick another.")

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"classification": refuse})
    assert analysis.status == "error"
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.run()
    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    assert any("Bad target." in e.value for e in at.error)
    assert any("Pick another." in c.value for c in at.caption)
    assert not at.get("download_button")


def test_simulator_with_all_missing_feature_and_text_input():
    """An all-missing input column gets a text box; blank predicts, text explains."""
    import pandas as pd

    from doom.agent.orchestrator import execute_plan

    nan = float("nan")
    df = pd.DataFrame({"a": range(30), "b": [nan] * 30, "y": [3 * i for i in range(30)]})
    at = _with_data(df)
    plan = TaskPlan(task="regression", target="y", features=["a", "b"], confirmed=True)
    analysis = execute_plan(df, plan, at.session_state["profile"])
    assert analysis.status != "error", analysis.error
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.switch_page("app_pages/07_simulator.py").run()
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]
    at.text_input(key="sim_b@0").input("abc").run()
    assert not at.exception, at.exception
    assert any("couldn't make a prediction" in e.value for e in at.error)
    assert any("number columns need numbers" in c.value for c in at.caption)


def test_reports_page_offers_experiment_download(wine_df, wine_profile):
    """S-05: the Reports page offers the experiment as JSON next to the report."""
    from doom.agent.experiments import load_experiment
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile)
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis
    at.run()
    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    labels = [b.proto.label for b in at.get("download_button")]
    assert "Download experiment (JSON)" in labels
    from doom.agent.experiments import save_experiment

    assert load_experiment(save_experiment(analysis)).plan == plan


def _upload_and_load(at, data: bytes):
    at.file_uploader(key="experiment_file").upload("experiment.json", data, "application/json")
    at.run()
    at.button(key="experiment_load").click().run()


def test_assistant_loads_saved_experiment(wine_df, wine_profile):
    """S-05: loading a saved experiment re-runs it and says whether it reproduced."""
    from doom.agent.experiments import save_experiment
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    data = save_experiment(execute_plan(wine_df, plan, wine_profile))
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("app_pages/06_assistant.py").run()
    _upload_and_load(at, data)
    assert not at.exception, at.exception
    assert any("Reproduced exactly" in s.value for s in at.success)
    assert at.session_state["plan"] == plan
    analysis = at.session_state["analysis"]
    assert analysis.results.fitted_pipeline is not None


def test_assistant_rejects_bad_experiment_file(wine_df, wine_profile):
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("app_pages/06_assistant.py").run()
    _upload_and_load(at, b"{ not json")
    assert not at.exception, at.exception
    assert any("isn't a saved D.O.O.M. experiment" in e.value for e in at.error)
    assert "analysis" not in at.session_state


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
    at.switch_page("app_pages/08_reports.py").run()
    assert not at.exception, at.exception
    labels = [b.proto.label for b in at.get("download_button")]
    assert "Download HTML report" in labels and "Download PDF report" in labels


@pytest.mark.parametrize(
    ("task", "page"),
    [
        ("classification", "model_arena"),
        ("regression", "model_arena"),
        ("unsupervised", "clusters"),
        ("statistics", "analysis"),
        (None, "model_arena"),
    ],
)
def test_results_page_matches_task(task, page):
    """Regression: the Overview's "Review the results" step always pointed to Model arena."""
    from ui import nav

    assert nav.results_page(task) == page


def test_overview_links_clustering_results_to_cluster_explorer(wine_df, wine_profile):
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="unsupervised", features=["alcohol", "proline"], confirmed=True)
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.session_state["plan"] = plan
    at.session_state["analysis"] = execute_plan(wine_df, plan, wine_profile)
    at.run()
    assert not at.exception, at.exception
    links = [link.proto.page for link in at.get("page_link")]  # URL names, via app.py
    assert "clusters" in links and "model_arena" not in links


def test_assistant_form_shows_loaded_experiment(wine_df, wine_profile):
    """Regression: after loading a saved experiment the form kept its defaults."""
    from doom.agent.experiments import save_experiment
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(
        task="classification",
        target="class",
        features=["alcohol", "proline", "flavanoids"],
        models=["decision_tree"],
        metric="accuracy",
        test_size=0.3,
        cv_folds=3,
        random_state=7,
        confirmed=True,
    )
    data = save_experiment(execute_plan(wine_df, plan, wine_profile))
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("app_pages/06_assistant.py").run()
    _upload_and_load(at, data)
    assert not at.exception, at.exception
    assert at.selectbox(key=_plan_key(at, "task")).value == "classification"
    assert at.selectbox(key=_plan_key(at, "target")).value == "class"
    assert at.multiselect(key=_plan_key(at, "features_class")).value == plan.features
    assert at.multiselect(key=_plan_key(at, "models_classification")).value == ["decision_tree"]
    assert at.selectbox(key=_plan_key(at, "metric_classification")).value == "accuracy"
    assert at.slider(key=_plan_key(at, "test_size")).value == 0.3
    assert at.number_input(key=_plan_key(at, "cv")).value == 3
    assert at.number_input(key=_plan_key(at, "seed")).value == 7
    assert any("saved experiment" in c.value for c in at.caption)


def test_each_draft_gets_fresh_form_widgets(wine_df, wine_profile):
    """Regression: a keyed widget kept its identity across drafts, so a real browser kept
    showing (and sent back) the previous analysis type. Each draft must use new keys."""
    at = _app()
    at.session_state["df"] = wine_df
    at.session_state["profile"] = wine_profile
    at.run()
    at.switch_page("app_pages/06_assistant.py").run()
    first = _plan_key(at, "task")
    at.text_area(key="question").input("Are there natural groups of wines?")
    next(b for b in at.button if b.label == "Draft a plan").click().run()
    second = _plan_key(at, "task")
    assert second != first
    assert at.selectbox(key=second).value == "unsupervised"
    at.text_area(key="question").input("Describe the dataset")
    next(b for b in at.button if b.label == "Draft a plan").click().run()
    assert _plan_key(at, "task") != second
    assert at.selectbox(key=_plan_key(at, "task")).value == "statistics"


def _run_shop(at: AppTest) -> None:
    """A regression with a copy of the target among the inputs, run and stored."""
    from doom.agent.orchestrator import execute_plan

    plan = TaskPlan(task="regression", target="y", confirmed=True)
    analysis = execute_plan(at.session_state["df"], plan, at.session_state["profile"])
    assert analysis.status != "error", analysis.error
    at.session_state["plan"] = plan
    at.session_state["analysis"] = analysis


def _shop_data():
    import pandas as pd

    return pd.DataFrame(
        {
            "x": [float(i % 13) for i in range(65)],
            "member": [i % 3 > 0 for i in range(65)],
            "y": [20_000.0 + 1_500 * (i % 13) for i in range(65)],
        }
    )


def test_simulator_reset_gives_new_widgets_with_the_typical_values():
    """A new widget key makes the browser drop the typed value; the same key would keep it."""
    at = _with_data(_shop_data())
    _run_shop(at)
    at.switch_page("app_pages/07_simulator.py").run()
    assert not at.exception, at.exception
    assert not [c for c in at.caption if c.value.startswith("Changed:")]
    assert [m.delta for m in at.metric] == ["", ""]  # nothing changed: no arrow

    at.number_input(key="sim_x@0").set_value(12.0).run()
    assert [c.value for c in at.caption if c.value.startswith("Changed:")] == ["Changed: x"]
    assert at.metric[1].value == "38,000" and at.metric[1].delta == "+9,000"

    next(b for b in at.button if b.label.startswith("Reset")).click().run()
    assert at.number_input(key="sim_x@1").value == 6.0
    assert not [c for c in at.caption if c.value.startswith("Changed:")]


def test_assistant_shows_the_engine_warnings():
    at = _with_data(_shop_data())
    _run_shop(at)
    at.switch_page("app_pages/06_assistant.py").run()
    assert not at.exception, at.exception
    assert any("Potential data leakage: 'x'" in w.value for w in at.warning)


def test_assistant_links_statistics_to_the_data_analysis_page(wine_df, wine_profile):
    from doom.agent.orchestrator import execute_plan

    at = _with_data(wine_df)
    plan = TaskPlan(task="statistics", confirmed=True)
    at.session_state["analysis"] = execute_plan(wine_df, plan, at.session_state["profile"])
    at.switch_page("app_pages/06_assistant.py").run()
    assert not at.exception, at.exception
    assert "Data analysis" in [link.proto.label for link in at.get("page_link")]
