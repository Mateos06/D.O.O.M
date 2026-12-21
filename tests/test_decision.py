"""Contracts, orchestrator, simulator, explanations and report (A-05 to A-08)."""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from doom.agent.explanations import explain, numbers_in, polish
from doom.agent.orchestrator import ENGINES, execute_plan, resolve_engine
from doom.config import Settings
from doom.contracts import (
    MODELS,
    ClusteringResult,
    DoomValidationError,
    RunMetadata,
    StatisticsResult,
    TaskPlan,
)
from doom.data import profile_dataset
from doom.decision.simulator import default_base_row, simulate
from doom.reporting.generator import generate_report, report_context
from tests.conftest import make_experiment

# --- Contracts -----------------------------------------------------------------------------


def test_taskplan_defaults_and_checks():
    p = TaskPlan(task="regression", target="y")
    assert p.models == ["linear_regression", "decision_tree"] and p.metric == "mae"
    with pytest.raises(ValidationError):
        TaskPlan(task="classification")  # no target
    with pytest.raises(ValidationError):
        TaskPlan(task="classification", target="y", models=["linear_regression"])
    with pytest.raises(ValidationError):
        TaskPlan(task="regression", target="y", metric="accuracy")
    with pytest.raises(ValidationError):
        TaskPlan(task="statistics", models=["decision_tree"])
    with pytest.raises(ValidationError):
        TaskPlan(task="regression", target="y", features=["y", "x"])
    with pytest.raises(ValidationError):
        TaskPlan(task="classification", target="y", eval="x")  # unknown fields refused


def test_beats_baseline_respects_direction():
    assert make_experiment("classification", beats=True).beats_baseline()
    assert not make_experiment("classification", beats=False).beats_baseline()
    assert make_experiment("regression", beats=True).beats_baseline()  # lower MAE
    assert not make_experiment("regression", beats=False).beats_baseline()


# --- Orchestrator --------------------------------------------------------------------------


def _plan(**kw):
    kw.setdefault("confirmed", True)
    return TaskPlan(**kw)


def test_unconfirmed_plan_refused(wine_df, wine_profile):
    called = []
    res = execute_plan(
        wine_df,
        _plan(task="statistics", confirmed=False),
        wine_profile,
        engines={"statistics": lambda df, p: called.append(1)},
    )
    assert res.status == "error" and "confirmed" in res.error and not called


def test_unknown_target_refused(wine_df, wine_profile):
    res = execute_plan(
        wine_df,
        _plan(task="classification", target="nope"),
        wine_profile,
        engines={"classification": lambda df, p: make_experiment()},
    )
    assert res.status == "error" and "nope" in res.error


def test_successful_run(wine_df, wine_profile):
    res = execute_plan(
        wine_df,
        _plan(task="classification", target="class"),
        wine_profile,
        engines={"classification": lambda df, p: make_experiment()},
    )
    assert res.status == "ok" and res.results.selected_model == "logistic_regression"
    assert any("calibrated" in lim for lim in res.limitations)


def test_baseline_not_beaten_is_reported(wine_df, wine_profile):
    res = execute_plan(
        wine_df,
        _plan(task="classification", target="class"),
        wine_profile,
        engines={"classification": lambda df, p: make_experiment(beats=False)},
    )
    assert res.status == "warning" and "did not beat the baseline" in res.limitations[0]


def test_wrong_result_type_is_caught(wine_df, wine_profile):
    res = execute_plan(
        wine_df,
        _plan(task="statistics"),
        wine_profile,
        engines={"statistics": lambda df, p: {"not": "a result"}},
    )
    assert res.status == "error" and "expected StatisticsResult" in res.error


def test_engine_crash_is_caught(wine_df, wine_profile, caplog):
    def boom(df, p):
        raise ZeroDivisionError("oops")

    with caplog.at_level("ERROR", logger="doom"):
        res = execute_plan(
            wine_df, _plan(task="statistics"), wine_profile, engines={"statistics": boom}
        )
    assert res.status == "error" and "failed unexpectedly" in res.error
    # A-09: the exception details go to the log, not to the page.
    assert "ZeroDivisionError" not in res.error and "oops" not in res.error
    assert "bug" in res.error_hint
    assert any("ZeroDivisionError" in (r.exc_text or "") for r in caplog.records)


# --- Limits from doom.config (A-09) -------------------------------------------------------


def _limited(monkeypatch, **limits):
    monkeypatch.setattr("doom.agent.orchestrator.get_settings", lambda: Settings(**limits))


def test_model_limit_enforced(monkeypatch, wine_df, wine_profile):
    _limited(monkeypatch, max_models=1)
    called = []
    res = execute_plan(
        wine_df,
        _plan(task="classification", target="class"),  # both candidate models
        wine_profile,
        engines={"classification": lambda df, p: called.append(1)},
    )
    assert res.status == "error" and not called
    assert "2 candidate models" in res.error and "limit is 1" in res.error


def test_duplicate_models_refused(wine_df, wine_profile):
    plan = _plan(task="classification", target="class", models=["decision_tree"] * 6)
    res = execute_plan(
        wine_df, plan, wine_profile, engines={"classification": lambda df, p: make_experiment()}
    )
    assert res.status == "error" and "more than once" in res.error


def test_cv_fold_limit_enforced(monkeypatch, wine_df, wine_profile):
    _limited(monkeypatch, max_cv_folds=3)
    res = execute_plan(
        wine_df,
        _plan(task="classification", target="class", cv_folds=5),
        wine_profile,
        engines={"classification": lambda df, p: make_experiment()},
    )
    assert res.status == "error" and "limit of 3" in res.error and "2 and 3" in res.error_hint


def test_k_limit_enforced(monkeypatch, wine_df, wine_profile):
    _limited(monkeypatch, max_k=5)
    res = execute_plan(
        wine_df,
        _plan(task="unsupervised", k_range=(2, 8)),
        wine_profile,
        engines={"unsupervised": lambda df, p: None},
    )
    assert res.status == "error" and "up to 8 clusters" in res.error and "5" in res.error_hint


def test_limits_match_the_plan_contract():
    """The TaskPlan bounds and the config limits must agree, or one of them never applies."""
    settings = Settings()
    with pytest.raises(ValidationError):
        TaskPlan(task="classification", target="y", cv_folds=settings.max_cv_folds + 1)
    with pytest.raises(ValidationError):
        TaskPlan(task="unsupervised", k_range=(2, settings.max_k + 1))
    assert max(len(m) for m in MODELS.values()) <= settings.max_models


def test_missing_engine_message():
    # Teammates' engines may not exist yet; the user gets a clear message, not a crash.
    try:
        resolve_engine("unsupervised")
    except DoomValidationError as exc:
        assert "isn't available yet" in exc.message and "M-06" in exc.hint
    with pytest.raises(DoomValidationError):
        resolve_engine("exec")


def test_allow_list_is_fixed():
    assert set(ENGINES) == {"statistics", "classification", "regression", "unsupervised"}
    assert all(path.startswith(("doom.data:", "doom.ml:")) for path, _ in ENGINES.values())


def _mixed_columns_frame() -> pd.DataFrame:
    import numpy as np

    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.normal(size=n),
            "const": 1,
            "note": [f"free text {i}" for i in range(n)],
            "when": pd.date_range("2020-01-01", periods=n).strftime("%Y-%m-%d"),
            "class": rng.integers(0, 2, n),
        }
    )


def test_engines_get_the_profiles_columns_when_features_is_none():
    """features=None means the profile's usable columns (KB section 6), not every column.

    The engines don't see the profile, so the orchestrator resolves the list: a constant
    column, free text and date strings never reach a model. The analysis keeps the plan
    as the user confirmed it.
    """
    from doom.data import profile_dataset

    df = _mixed_columns_frame()
    profile = profile_dataset(df)
    seen = {}

    def spy(data, plan):
        seen[plan.task] = plan.features
        raise DoomValidationError("stop", "")

    for task, target in [("classification", "class"), ("unsupervised", None)]:
        plan = TaskPlan(task=task, target=target, confirmed=True)
        analysis = execute_plan(df, plan, profile, engines={task: spy})
        assert analysis.plan == plan and analysis.plan.features is None
    assert seen["classification"] == ["x", "z"]
    assert seen["unsupervised"] == ["x", "z"]  # the label-like 'class' is left out too

    real = execute_plan(
        df, TaskPlan(task="classification", target="class", confirmed=True), profile
    )
    assert real.status != "error", real.error
    assert real.results.feature_names == ["x", "z"]


def test_explicit_features_and_statistics_plans_pass_through():
    from doom.data import profile_dataset

    df = _mixed_columns_frame()
    profile = profile_dataset(df)
    seen = []

    def spy(data, plan):
        seen.append(plan.features)
        raise DoomValidationError("stop", "")

    execute_plan(
        df,
        TaskPlan(task="regression", target="x", features=["note", "z"], confirmed=True),
        profile,
        engines={"regression": spy},
    )
    execute_plan(
        df, TaskPlan(task="statistics", confirmed=True), profile, engines={"statistics": spy}
    )
    assert seen == [["note", "z"], None]


def test_no_usable_input_column_is_a_clear_error():
    from doom.data import profile_dataset

    df = pd.DataFrame({"id": range(20), "note": [f"t{i}" for i in range(20)], "y": [0, 1] * 10})
    analysis = execute_plan(
        df, TaskPlan(task="classification", target="y", confirmed=True), profile_dataset(df)
    )
    assert analysis.status == "error" and "No column can be used as an input" in analysis.error


def test_cluster_sizes_have_thousands_separators():
    from doom.agent.explanations import _clustering

    result = ClusteringResult(
        k=2,
        k_range=(2, 2),
        silhouette_by_k={2: 0.5},
        inertia_by_k={2: 1.0},
        labels=[0] * 12_345 + [1] * 7,
        pca_projection=[(0.0, 0.0)] * 12_352,
        explained_variance=[0.6, 0.3],
        cluster_profiles={},
        features_used=["a", "b"],
        run_metadata=RunMetadata(dataset_hash="h", random_state=42),
    )
    assert "Cluster sizes: cluster 0: 12,345, cluster 1: 7." in _clustering(result)


def test_cv_spread_uses_the_metrics_format_everywhere():
    """Accuracy reads "96.0% ± 2.0%" in the summary and the HTML, not "± 0.020"."""
    from doom.contracts import AnalysisResult
    from tests.conftest import make_profile

    r = make_experiment().model_copy(update={"metric": "accuracy"})
    analysis = AnalysisResult(
        task="classification",
        profile=make_profile(pd.DataFrame({"x": [1, 2], "class": [0, 1]})),
        plan=TaskPlan(task="classification", target="class", metric="accuracy", confirmed=True),
        results=r,
    )
    assert "Logistic Regression 96.0% ± 2.0%, Decision Tree 90.0% ± 4.0%" in explain(analysis)[1]
    html = generate_report(analysis, figures=[]).decode("utf-8")
    assert '<td class="num">96.0%</td><td class="num">2.0%</td>' in html


# --- Simulator -----------------------------------------------------------------------------


def test_simulator_classification(wine_classifier):
    pipe, X = wine_classifier
    feats = list(X.columns)
    base = default_base_row(X, feats)
    ranges = {c: (float(X[c].min()), float(X[c].max())) for c in feats}
    same = simulate(pipe, base, {}, feature_names=feats, feature_ranges=ranges)
    assert same.base_prediction == same.simulated_prediction and not same.changed_features
    assert abs(sum(same.base_probabilities.values()) - 1) < 1e-9

    moved = simulate(
        pipe, base, {"proline": 2500, "flavanoids": 3.5}, feature_names=feats, feature_ranges=ranges
    )
    assert moved.changed_features == ["proline", "flavanoids"]
    assert moved.simulated_probabilities != moved.base_probabilities
    assert moved.out_of_range_features == ["proline"]  # training max is 1680
    assert any("calibrated" in w for w in moved.warnings)


def test_simulator_regression_difference(spend_regressor):
    pipe, X = spend_regressor
    feats = list(X.columns)
    base = default_base_row(X, feats)
    res = simulate(
        pipe,
        base,
        {"income": "60000", "plan": "pro"},
        feature_names=feats,
        feature_categories={"plan": ["basic", "plus", "pro"]},
    )
    expected = pipe.predict(pd.DataFrame([{**base, "income": 60000.0, "plan": "pro"}]))
    assert res.simulated_prediction == pytest.approx(float(expected[0]))
    assert res.difference == pytest.approx(res.simulated_prediction - res.base_prediction)
    assert res.base_probabilities is None


def test_simulator_input_checks(spend_regressor):
    pipe, X = spend_regressor
    feats = list(X.columns)
    base = default_base_row(X, feats)
    with pytest.raises(DoomValidationError):
        simulate(pipe, base, {"height": 3}, feature_names=feats)
    with pytest.raises(DoomValidationError):
        simulate(pipe, base, {"income": "lots"}, feature_names=feats)
    with pytest.raises(DoomValidationError):
        simulate(None, base, {}, feature_names=feats)
    res = simulate(
        pipe,
        base,
        {"plan": "enterprise"},
        feature_names=feats,
        feature_categories={"plan": ["basic", "plus", "pro"]},
    )
    assert res.out_of_range_features == ["plan"]


@pytest.fixture
def gappy_regressor():
    """A pipeline like the real one (Reina's preprocessor), trained with a column that is
    entirely missing, so its typical value is None."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline

    from doom.contracts import FeatureSchema, PreprocessSettings
    from doom.data import build_preprocessor

    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [float("nan")] * 4, "c": list("xyxy")})
    pre = build_preprocessor(
        FeatureSchema(numeric=["a", "b"], categorical=["c"]), PreprocessSettings()
    )
    pipe = Pipeline([("pre", pre), ("model", LinearRegression())]).fit(X, [2.0, 4.0, 6.0, 8.0])
    kw = {
        "feature_names": ["a", "b", "c"],
        "feature_ranges": {"a": (1.0, 4.0)},
        "feature_categories": {"c": ["x", "y"]},
    }
    return pipe, default_base_row(X, ["a", "b", "c"]), kw


def test_simulator_blank_input_is_missing(gappy_regressor):
    """A-09: the page shows a text box for an all-missing column; leaving it blank or
    clearing a number must predict (the pipeline imputes), not crash."""
    pipe, base, kw = gappy_regressor
    assert base["b"] is None
    res = simulate(pipe, base, {"b": ""}, **kw)
    assert res.base_prediction == pytest.approx(res.simulated_prediction)
    assert not res.changed_features
    blank_a = simulate(pipe, base, {"a": "  "}, **kw)  # blank number -> imputed median
    assert blank_a.changed_features == ["a"]


def test_simulator_text_in_number_column_is_explained(gappy_regressor):
    pipe, base, kw = gappy_regressor
    with pytest.raises(DoomValidationError) as err:
        simulate(pipe, base, {"b": "abc"}, **kw)
    # A-09: a plain hint, not the pipeline's internal exception text.
    assert "number columns need numbers" in err.value.hint
    assert "convert" not in err.value.hint and "strategy" not in err.value.hint
    with pytest.raises(DoomValidationError) as err:
        simulate(pipe, base, {"a": "abc"}, **kw)  # a known number column
    assert "'a' must be a number" in err.value.message


# --- Explanations and report ---------------------------------------------------------------


def _analysis(wine_df, wine_profile, result, task="classification"):
    engines = {task: lambda df, p: result}
    plan = _plan(
        task=task,
        target="class" if task in ("classification", "regression") else None,
        question="Predict the <b>wine</b> class",
    )
    return execute_plan(wine_df, plan, wine_profile, engines=engines)


def test_explanations_use_real_numbers(wine_df, wine_profile):
    text = " ".join(explain(_analysis(wine_df, wine_profile, make_experiment())))
    assert "0.950" in text and "0.187" in text and "Logistic Regression" in text
    bad = " ".join(explain(_analysis(wine_df, wine_profile, make_experiment(beats=False))))
    assert "No model beat the baseline" in bad


def test_clustering_and_statistics_explanations(wine_df, wine_profile):
    clus = ClusteringResult(
        k=3,
        k_range=(2, 4),
        silhouette_by_k={2: 0.259, 3: 0.285, 4: 0.260},
        inertia_by_k={2: 1658.8, 3: 1277.9, 4: 1175.4},
        labels=[0, 1, 2, 2],
        pca_projection=[(0, 0)] * 4,
        explained_variance=[0.36, 0.19],
        cluster_profiles={},
        features_used=["a", "b"],
        run_metadata=RunMetadata(dataset_hash="h", random_state=42),
    )
    text = " ".join(explain(_analysis(wine_df, wine_profile, clus, "unsupervised")))
    assert "3 clusters" in text and "0.285" in text
    stats = StatisticsResult(correlations={"alcohol": {"proline": 0.64}})
    text = " ".join(explain(_analysis(wine_df, wine_profile, stats, "statistics")))
    assert "178 rows" in text and "+0.64" in text


def test_polish_keeps_numbers_or_reverts():
    paras = ["The model scored 0.950 against 0.187."]

    class LLM:
        name = "x"

        def __init__(self, out):
            self.out = out

        def complete_json(self, *a):
            return {"paragraphs": self.out}

    good = ["Nice: 0.950 versus 0.187 for the baseline."]
    assert polish(paras, LLM(good)) == good
    assert polish(paras, LLM(["It scored 0.95 against 0.19."])) == paras  # numbers changed
    assert polish(paras, LLM(["a", "b"])) == paras  # wrong count
    assert numbers_in("1,234 and 0.5%") == ["0.5%", "1234"]


def test_multiclass_importance_shown_as_magnitude(wine_df, wine_profile):
    """Three or more classes: importances are sizes, so no sign and a note saying so."""
    from doom.agent.explanations import importance_label
    from doom.visualization.model_charts import experiment_figures

    binary = make_experiment(classes=["0", "1"])
    multi = make_experiment(
        classes=["0", "1", "2"], feature_importance={"proline": 0.8, "hue": 0.2}
    )
    text = " ".join(explain(_analysis(wine_df, wine_profile, multi)))
    assert "proline (0.800)" in text and "+0.800" not in text
    assert "strength, not direction" in text
    assert "+0.800" in " ".join(explain(_analysis(wine_df, wine_profile, binary)))
    assert importance_label(multi) == "Mean absolute coefficient"
    assert importance_label(binary) == "Coefficient"
    figure = dict(experiment_figures(multi))["Feature importance"]
    assert figure.layout.xaxis.title.text == "Mean absolute coefficient"
    html = generate_report(_analysis(wine_df, wine_profile, multi), figures=[]).decode()
    assert "<h2>Feature importance (mean absolute coefficient)</h2>" in html


def test_report_html(wine_df, wine_profile):
    analysis = _analysis(wine_df, wine_profile, make_experiment())
    html = generate_report(analysis).decode()
    assert html.startswith("<!DOCTYPE html>")
    assert "&lt;b&gt;wine&lt;/b&gt;" in html and "<b>wine</b>" not in html  # escaped
    assert "0.950" in html and "0.187" in html and "selected" in html
    assert "scikit-learn 1.10.0" in html and "Limitations" in html


def test_report_builds_its_own_charts(wine_df, wine_profile):
    """A-07: the report has the model charts even if no chart page was opened."""
    analysis = _analysis(wine_df, wine_profile, make_experiment())
    html = generate_report(analysis).decode()
    assert "<h2>Cross-validation leaderboard</h2>" in html
    assert html.count('class="plotly-graph-div"') >= 1
    assert '<script src="https://cdn.plot.ly' not in html  # works offline
    assert 'class="plotly-graph-div"' not in generate_report(analysis, figures=[]).decode()


def test_statistics_report_includes_eda_charts(wine_df, wine_profile):
    """A-07: with the data passed in, a statistics report has the D-06 EDA charts."""
    from doom.data import run_statistics

    plan = _plan(task="statistics", target=None, confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"statistics": run_statistics})
    assert analysis.status != "error", analysis.error
    html = generate_report(analysis, data=wine_df).decode()
    assert "<h2>Histogram: alcohol</h2>" in html and "<h2>Box plot: alcohol</h2>" in html
    assert "<h2>Correlation heatmap</h2>" in html and "<h2>Missing values</h2>" in html
    assert '<script src="https://cdn.plot.ly' not in html  # works offline
    # Without the data there are no charts, and a mismatched dataset is refused.
    assert 'class="plotly-graph-div"' not in generate_report(analysis).decode()
    with pytest.raises(DoomValidationError, match="doesn't match"):
        generate_report(analysis, data=wine_df.drop(columns="alcohol"))


def test_report_for_error_and_unknown_format(wine_df, wine_profile):
    analysis = execute_plan(wine_df, _plan(task="statistics", confirmed=False), wine_profile)
    assert b"could not run" in generate_report(analysis)
    assert generate_report(analysis, "pdf").startswith(b"%PDF")  # S-06
    with pytest.raises(DoomValidationError, match="Unknown report format"):
        generate_report(analysis, "docx")


# --- Second review -------------------------------------------------------------------------


def test_permutation_summary_names_only_features_that_matter(wine_df, wine_profile):
    def summary(importance):
        result = make_experiment(feature_importance=importance, importance_kind="permutation")
        plan = TaskPlan(task="classification", target="class", confirmed=True)
        run = {"classification": lambda df, p: result}
        return " ".join(explain(execute_plan(wine_df, plan, wine_profile, engines=run)))

    text = summary({"hue": -0.30, "proline": 0.20, "ash": 0.0})
    assert "relies on most are proline (0.200)." in text
    assert "hue" not in text and "training data" in text

    text = summary({"hue": -0.30, "ash": 0.0})
    assert "No single feature stands out" in text and "relies on most" not in text


def test_rows_without_a_target_are_left_out_and_reported():
    df = pd.DataFrame({"x": [float(i % 17) for i in range(60)], "y": [2.0 * i for i in range(60)]})
    df.loc[[3, 8, 40], "y"] = None
    profile = profile_dataset(df)
    plan = TaskPlan(task="regression", target="y", confirmed=True)

    analysis = execute_plan(df, plan, profile)

    assert analysis.status == "warning", analysis.error
    result = analysis.results
    assert result.warnings[0].startswith("3 rows have no value for 'y'")
    assert len(result.chart_data["residuals"]["predicted"]) == 12  # 20% of 57 rows
    # The report must show one dataset hash: the uploaded file's.
    assert result.run_metadata.dataset_hash == profile.dataset_hash
    assert result.run_metadata.preprocessing["rows_without_target_left_out"] == 3
    assert result.fitted_pipeline is not None


def test_complete_targets_reach_the_engine_unchanged(wine_df, wine_profile):
    seen = []

    def engine(df, plan):
        seen.append(df)
        return make_experiment()

    plan = TaskPlan(task="classification", target="class", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"classification": engine})
    assert seen[0] is wine_df and analysis.results.warnings == []


def test_simulator_reads_true_false_text_as_booleans():
    """The what-if form offers a true/false column's values as text."""

    class Recorder:
        def predict(self, X):
            self.rows = X["member"].tolist()
            return [0.0, 1.0]

    model = Recorder()
    kwargs = {"feature_categories": {"member": ["True", "False"]}}
    same = simulate(model, {"member": True}, {"member": "True"}, **kwargs)
    assert same.changed_features == [] and model.rows == [True, True]
    changed = simulate(model, {"member": True}, {"member": "False"}, **kwargs)
    assert changed.changed_features == ["member"] and model.rows == [True, False]
    assert changed.out_of_range_features == []


@pytest.mark.parametrize("fmt", ["html", "pdf"])
def test_statistics_report_shows_every_statistic(fmt):
    """The first column has one value, so it has no variance; the second one does."""
    df = pd.DataFrame({"a": [1.0, None, None, None], "b": [1.0, 2.0, 3.0, 4.0]})
    analysis = execute_plan(df, TaskPlan(task="statistics", confirmed=True), profile_dataset(df))
    assert report_context(analysis)["stat_names"][:5] == [
        "count",
        "mean",
        "median",
        "variance",
        "std",
    ]
    report = generate_report(analysis, fmt, figures=[])
    if fmt == "html":
        assert b"<th>variance</th><th>std</th>" in report
