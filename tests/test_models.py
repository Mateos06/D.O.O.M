from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import dendrogram
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from doom.agent.orchestrator import execute_plan
from doom.contracts import (
    AnalysisResult,
    DoomValidationError,
    ExperimentResult,
    TaskPlan,
)
from doom.ml import (
    clustering,
    experiment,
    run_clustering,
    run_experiment,
    run_hierarchical_clustering,
)
from doom.ml.experiment import (
    _CLASSIFICATION_METRICS,
    _REGRESSION_METRICS,
    _holdout_diagnostics,
)
from doom.reporting.generator import generate_report
from doom.visualization.model_charts import clustering_figures, experiment_figures, hierarchy_figure
from tests.conftest import make_experiment, make_profile
from ui import state


def test_classification_experiment(wine_df):
    plan = TaskPlan(
        task="classification",
        target="class",
        metric="macro_f1",
        random_state=42,
    )
    result = run_experiment(wine_df, plan)

    assert isinstance(result, ExperimentResult)
    assert result.task == "classification"
    assert result.selected_model in {"logistic_regression", "decision_tree"}
    assert any(score.is_baseline for score in result.leaderboard)
    assert result.feature_names
    assert set(result.feature_ranges).issubset(set(wine_df.columns))
    assert result.chart_data["confusion_matrix"]["labels"] == result.classes


def test_regression_experiment(customers_df):
    plan = TaskPlan(
        task="regression",
        target="monthly_spend",
        metric="mae",
        random_state=42,
    )
    result = run_experiment(customers_df, plan)

    assert isinstance(result, ExperimentResult)
    assert result.task == "regression"
    assert "mae" in result.holdout_metrics
    assert "mae" in result.baseline_holdout_metrics
    assert result.run_metadata.random_state == 42
    assert len(result.chart_data["residuals"]["residual"]) == 40


def test_wine_classification_beats_dummy():
    data = load_wine(as_frame=True)
    df = data.frame.rename(columns={"target": "class"})
    result = run_experiment(
        df,
        TaskPlan(
            task="classification",
            target="class",
            metric="macro_f1",
            random_state=42,
        ),
    )

    assert result.beats_baseline()


def test_baseline_always_included_and_identical_cv_splits(monkeypatch):
    df = pd.DataFrame(
        {
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "target": ["a", "a", "a", "a", "b", "b", "b", "b"],
        }
    )
    plan = TaskPlan(
        task="classification",
        target="target",
        models=["logistic_regression", "decision_tree"],
        cv_folds=2,
        random_state=7,
    )
    calls = []
    real_cross_validate = experiment.cross_validate

    def record_cv(pipeline, X_train, y_train, *, cv, **kwargs):
        calls.append(
            (X_train.index.tolist(), [(train.tolist(), test.tolist()) for train, test in cv])
        )
        assert not hasattr(pipeline.named_steps["preprocessor"], "transformers_")
        scores = real_cross_validate(
            pipeline, X_train, y_train, cv=cv, return_estimator=True, **kwargs
        )
        for fitted, (train, _) in zip(scores["estimator"], cv, strict=True):
            numeric = fitted.named_steps["preprocessor"].named_transformers_["numeric"]
            assert (
                numeric.named_steps["imputer"].statistics_[0] == X_train.iloc[train]["x"].median()
            )
        return scores

    monkeypatch.setattr(experiment, "cross_validate", record_cv)
    result = run_experiment(df, plan)

    assert [score.name for score in result.leaderboard].count("dummy_most_frequent") == 1
    assert result.run_metadata.cv_folds == 2
    assert len(calls) == 3
    assert calls[0] == calls[1] == calls[2]
    assert len(calls[0][0]) == 6


def test_reproducible_run():
    data = load_wine(as_frame=True)
    df = data.frame.rename(columns={"target": "class"})
    plan = TaskPlan(
        task="classification",
        target="class",
        metric="accuracy",
        random_state=123,
    )

    first = run_experiment(df, plan)
    second = run_experiment(df, plan)

    assert first.holdout_metrics == second.holdout_metrics
    assert first.leaderboard == second.leaderboard


def test_invalid_target():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})
    with pytest.raises(DoomValidationError, match="Target column 'missing'"):
        run_experiment(
            df,
            TaskPlan(task="classification", target="missing"),
        )


def test_missing_target_values():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": ["a", "a", None, "b"]})
    with pytest.raises(DoomValidationError, match="missing values"):
        run_experiment(
            df,
            TaskPlan(task="classification", target="y"),
        )


def test_feature_metadata_uses_training_columns():
    df = pd.DataFrame(
        {
            "age": [20, 21, 22, 23, 24, 25, 26, 27],
            "segment": ["a", "b", "a", "b", "a", "b", "a", "b"],
            "customer_id": [1, 2, 3, 4, 5, 6, 7, 8],
            "target": [0, 1, 0, 1, 0, 1, 0, 1],
        }
    )
    plan = TaskPlan(task="classification", target="target", cv_folds=2)
    train, holdout = train_test_split(
        df.index, stratify=df["target"], test_size=plan.test_size, random_state=plan.random_state
    )
    df.loc[holdout, "age"] = 1000
    df.loc[holdout, "segment"] = "holdout-only"
    result = run_experiment(df, plan)

    assert "customer_id" not in result.feature_names
    assert "target" not in result.feature_names
    assert result.feature_ranges["age"] == (df.loc[train, "age"].min(), df.loc[train, "age"].max())
    assert set(result.feature_categories["segment"]) == set(df.loc[train, "segment"])


def test_boolean_feature_and_plan_seed():
    df = pd.DataFrame({"flag": [False, True] * 10, "target": [0, 1] * 10})
    plan = TaskPlan(
        task="classification", target="target", models=["decision_tree"], random_state=123
    )

    result = run_experiment(df, plan)

    assert set(result.feature_categories["flag"]) == {"False", "True"}
    assert result.run_metadata.model_params["decision_tree"]["random_state"] == 123
    assert result.fitted_pipeline.predict(pd.DataFrame({"flag": [False, "True"]})).tolist() == [
        0,
        1,
    ]


def test_unspecified_features_leave_out_what_the_profile_sets_aside():
    n = 40
    dates = pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d")
    df = pd.DataFrame(
        {
            "x": np.random.default_rng(0).normal(size=n),
            "row": range(n),
            "customer_id": range(100, 100 + n),
            "const": [1] * n,
            "empty": [np.nan] * n,
            "note": [f"free text {i}" for i in range(n)],
            "ordered_on": dates,
            "colour": ["red", "blue"] * (n // 2),
            "y": [0, 1] * (n // 2),
        }
    )

    result = run_experiment(df, TaskPlan(task="classification", target="y"))

    assert result.feature_names == ["x", "colour"]


def test_holdout_must_represent_rare_class():
    df = pd.DataFrame({"x": range(100), "target": [0] * 98 + [1] * 2})

    with pytest.raises(DoomValidationError, match="every target class in both sets"):
        run_experiment(df, TaskPlan(task="classification", target="target", features=["x"]))


def test_three_row_minority_reduces_cv_folds():
    df = pd.DataFrame({"x": range(100), "target": [0] * 97 + [1] * 3})

    plan = TaskPlan(task="classification", target="target", features=["x"])
    result = run_experiment(df, plan)

    assert result.run_metadata.cv_folds == 2
    assert result.warnings == ["Cross-validation folds reduced from 5 to 2."]


def test_regression_primary_r2_requires_enough_rows():
    df = pd.DataFrame({"x": range(5), "target": [1, 3, 5, 7, 9]})

    with pytest.raises(DoomValidationError, match="R² requires at least two rows"):
        run_experiment(df, TaskPlan(task="regression", target="target", metric="r2"))

    result = run_experiment(df, TaskPlan(task="regression", target="target", cv_folds=2))
    assert result.holdout_metrics == pytest.approx({"mae": 0.0, "rmse": 0.0})
    assert result.baseline_holdout_metrics == pytest.approx({"mae": 2.5, "rmse": 2.5})
    assert any("Holdout R² is unavailable" in warning for warning in result.warnings)


def test_cross_validation_failure_returns_actionable_error():
    df = pd.DataFrame({"x": [float("inf")] * 20, "target": range(20)})

    with pytest.raises(DoomValidationError, match="Cross-validation could not run") as captured:
        run_experiment(df, TaskPlan(task="regression", target="target", features=["x"]))

    assert "finite" in captured.value.hint


def test_classification_metrics_and_confusion_matrix_by_hand():
    actual = pd.Series(["a", "a", "b", "b"])
    predicted = np.array(["a", "b", "b", "b"])

    assert {name: score(actual, predicted) for name, score in _CLASSIFICATION_METRICS.items()} == (
        pytest.approx(
            {
                "accuracy": 3 / 4,
                "macro_precision": 5 / 6,
                "macro_recall": 3 / 4,
                "macro_f1": 11 / 15,
            }
        )
    )
    assert _holdout_diagnostics(actual, predicted, ["a", "b"]) == {
        "confusion_matrix": {"labels": ["a", "b"], "counts": [[1, 1], [0, 2]]}
    }


def test_regression_metrics_and_residuals_by_hand():
    actual = pd.Series([1.0, 3.0, 5.0])
    predicted = np.array([2.0, 3.0, 3.0])

    assert {name: score(actual, predicted) for name, score in _REGRESSION_METRICS.items()} == (
        pytest.approx({"mae": 1.0, "rmse": (5 / 3) ** 0.5, "r2": 3 / 8})
    )
    assert _holdout_diagnostics(actual, predicted, None) == {
        "residuals": {"predicted": [2.0, 3.0, 3.0], "residual": [-1.0, 0.0, 2.0]}
    }


def test_wine_clustering_matches_benchmark(wine_df):
    plan = TaskPlan(task="unsupervised", target="class")
    result = run_clustering(wine_df, plan)
    repeat = run_clustering(wine_df, plan)

    assert result.k == 3
    assert result.silhouette_by_k == pytest.approx(
        {2: 0.259317, 3: 0.284859, 4: 0.260170, 5: 0.201619, 6: 0.237167, 7: 0.203628, 8: 0.157014},
        abs=1e-6,
    )
    assert result.labels == repeat.labels
    assert result.pca_projection == repeat.pca_projection
    assert len(result.pca_projection) == len(wine_df)
    assert sum(result.explained_variance[:2]) == pytest.approx(0.554063, abs=1e-6)
    assert "class" not in result.features_used
    assert list(result.inertia_by_k) == list(range(2, 9))


def test_clustering_excludes_ids_and_profiles_original_units():
    df = pd.DataFrame(
        {"ID record": [1, 2, 3, 4], "x": [1, 1, 9, 9], "y": [2, 2, 8, 8]},
        index=[4, 3, 2, 1],
    )
    plan = TaskPlan(
        task="unsupervised", k_range=(2, 3), features=["ID record", "x", "y"], random_state=7
    )

    result = run_clustering(df, plan)

    assert result.features_used == ["x", "y"]
    assert result.silhouette_by_k == {2: 1.0}
    assert result.inertia_by_k == {2: 0.0}
    assert result.cluster_profiles[result.labels[0]] == {"x": 1.0, "y": 2.0}
    assert result.cluster_profiles[result.labels[-1]] == {"x": 9.0, "y": 8.0}
    assert result.run_metadata.random_state == 7
    assert any("Skipped k=3" in warning for warning in result.warnings)


@pytest.mark.parametrize("text_dtype", ["str", object])
def test_date_text_inputs_are_left_out_with_a_warning(text_dtype):
    """Date strings are not model inputs, whether pandas stores text as ``str`` (pandas 3)
    or ``object``. A column counts as dates by its values (ISO dates) or by having "date"
    as a word in its name; "candidate" contains "date" but is a category."""
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "order_date": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
            "StartDate": ["soon"] * n,
            "shipped": pd.date_range("2024-02-01", periods=n).strftime("%Y-%m-%d"),
            "candidate": ["a", "b"] * (n // 2),
            "y": [0, 1] * (n // 2),
        }
    )
    text = ["order_date", "StartDate", "shipped", "candidate"]
    df[text] = df[text].astype(text_dtype)
    plan = TaskPlan(
        task="classification", target="y", features=["x", *text], models=["decision_tree"]
    )

    result = run_experiment(df, plan)

    assert result.feature_names == ["x", "candidate"]
    assert result.run_metadata.preprocessing["categorical_features"] == ["candidate"]
    assert (
        "Left out as dates: 'order_date', 'StartDate', 'shipped'. Dates are not used as model "
        "inputs; add numbers derived from them (such as the year or month) as columns to use "
        "them."
    ) in result.warnings


def test_an_all_missing_text_input_is_not_called_a_date():
    df = pd.DataFrame(
        {"x": [float(i) for i in range(40)], "note": pd.Series([None] * 40, dtype="str")}
    )
    df["y"] = [0, 1] * 20
    plan = TaskPlan(task="classification", target="y", features=["x", "note"])
    result = run_experiment(df, plan)
    assert result.feature_names == ["x", "note"]
    assert not any("Left out as dates" in w for w in result.warnings)


def test_experiment_and_clustering_record_the_profiles_dataset_hash(wine_df):
    """One fingerprint per dataset: reports used to show a 16-character experiment hash
    next to the profile's SHA-256."""
    from doom.data import profile_dataset

    expected = profile_dataset(wine_df).dataset_hash
    experiment_result = run_experiment(wine_df, TaskPlan(task="classification", target="class"))
    clustering_result = run_clustering(
        wine_df, TaskPlan(task="unsupervised", target="class", k_range=(3, 3))
    )
    assert len(expected) == 64
    assert experiment_result.run_metadata.dataset_hash == expected
    assert clustering_result.run_metadata.dataset_hash == expected


def test_large_clustering_scores_silhouette_on_a_seeded_sample(monkeypatch):
    """Silhouette compares every pair of rows; past the threshold it uses a sample.

    The sample is seeded from the plan, so the same plan gives the same scores, and it is
    the same rows for every k, so the scores stay comparable. K-Means uses all rows.
    """
    from sklearn.metrics import silhouette_score

    from doom.ml import clustering

    monkeypatch.setattr(clustering, "SILHOUETTE_SAMPLE", 50)
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        np.vstack([rng.normal(0, 1, (60, 2)), rng.normal(6, 1, (60, 2))]), columns=["a", "b"]
    )
    plan = TaskPlan(task="unsupervised", k_range=(2, 3), random_state=11)

    result = run_clustering(df, plan)

    assert result.k == 2 and len(result.labels) == 120
    assert result.run_metadata.model_params["silhouette"] == {"sample_size": 50}
    assert any("random sample of 50 of the 120 rows" in w for w in result.warnings)
    scaled = (df - df.mean()) / df.std(ddof=0)
    expected = silhouette_score(scaled, result.labels, sample_size=50, random_state=11)
    assert result.silhouette_by_k[2] == pytest.approx(expected)
    assert run_clustering(df, plan).silhouette_by_k == result.silhouette_by_k


def test_small_clustering_scores_silhouette_on_every_row(wine_df):
    result = run_clustering(wine_df, TaskPlan(task="unsupervised", target="class", k_range=(3, 3)))
    assert result.run_metadata.model_params["silhouette"] == {"sample_size": None}
    assert not any("random sample" in w for w in result.warnings)


def test_clustering_rejects_k_at_or_above_row_count():
    df = pd.DataFrame({"x": [0, 1, 2], "y": [1, 2, 3]})
    plan = TaskPlan(task="unsupervised", k_range=(2, 3))

    with pytest.raises(DoomValidationError, match="maximum k must be smaller"):
        run_clustering(df, plan)


@pytest.mark.parametrize("scale", [1e154, 1e200])
def test_clustering_refuses_values_too_large_to_scale(scale):
    values = np.random.default_rng(0).normal(size=(40, 2))
    df = pd.DataFrame({"big": values[:, 0] * scale, "small": values[:, 1]})
    plan = TaskPlan(task="unsupervised")

    with pytest.raises(DoomValidationError, match="'big' are too large"):
        run_clustering(df, plan)
    with pytest.raises(DoomValidationError, match="'big' are too large"):
        run_hierarchical_clustering(df, plan, k=3)


def test_clustering_accepts_large_values_that_do_not_overflow():
    values = np.random.default_rng(0).normal(size=(40, 2))
    plain = pd.DataFrame(values, columns=["a", "b"])
    large = plain.assign(a=plain["a"] * 1e100)
    plan = TaskPlan(task="unsupervised")

    assert run_clustering(large, plan).labels == run_clustering(plain, plan).labels


def test_classification_figures_highlight_baseline_and_render_confusion_matrix():
    result = make_experiment(
        chart_data={"confusion_matrix": {"labels": ["1", "2"], "counts": [[8, 2], [1, 9]]}}
    )

    figures = dict(experiment_figures(result))

    leaderboard = figures["Cross-validation leaderboard"].data[0]
    assert list(leaderboard.x) == [0.96, 0.90, 0.19]
    assert list(leaderboard.error_x.array) == [0.02, 0.04, 0.01]
    assert leaderboard.y[-1] == "Dummy baseline"
    assert leaderboard.marker.color[-1] != leaderboard.marker.color[0]
    matrix = figures["Holdout confusion matrix"].data[0]
    assert list(matrix.x) == list(matrix.y) == ["1", "2"]
    assert [list(row) for row in matrix.z] == [[8, 2], [1, 9]]
    importance = figures["Feature importance"]
    assert list(importance.data[0].x) == [0.8, -0.6, 0.2]
    caveat = importance.layout.annotations[0].text.replace("<br>", " ")
    assert "standardised scale" in caveat
    assert "association, not causation" in caveat


def test_regression_figures_render_residuals_and_show_lower_is_better():
    result = make_experiment(
        task="regression",
        chart_data={"residuals": {"predicted": [4.0, 6.0], "residual": [-1.0, 2.0]}},
        feature_importance=None,
    )

    figures = dict(experiment_figures(result))

    leaderboard = figures["Cross-validation leaderboard"]
    assert "lower is better" in leaderboard.layout.xaxis.title.text
    residuals = figures["Holdout residuals"]
    assert list(residuals.data[0].x) == [4.0, 6.0]
    assert list(residuals.data[0].y) == [-1.0, 2.0]
    assert residuals.layout.shapes[0].y0 == residuals.layout.shapes[0].y1 == 0
    assert "Feature importance" not in figures


def test_experiment_figures_accept_results_without_optional_diagnostics():
    result = make_experiment(feature_importance=None)

    assert [title for title, _ in experiment_figures(result)] == ["Cross-validation leaderboard"]


def test_clustering_figures_plot_projection_and_evaluated_k_values(wine_df):
    result = run_clustering(wine_df, TaskPlan(task="unsupervised", target="class"))

    figures = dict(clustering_figures(result))

    projection = figures["PCA cluster projection"]
    assert len(projection.data) == result.k
    assert sum(len(trace.x) for trace in projection.data) == len(result.labels)
    assert "36.2% explained" in projection.layout.xaxis.title.text
    for title, scores in (
        ("Silhouette by k", result.silhouette_by_k),
        ("Inertia by k", result.inertia_by_k),
    ):
        trace = figures[title].data[0]
        assert list(zip(trace.x, trace.y, strict=True)) == sorted(scores.items())
        assert trace.marker.size[list(trace.x).index(result.k)] == max(trace.marker.size)


def test_large_scatter_plots_draw_with_webgl(wine_df, monkeypatch):
    """Tens of thousands of SVG markers freeze a browser; past the threshold, use WebGL."""
    from doom.visualization import model_charts

    result = run_clustering(wine_df, TaskPlan(task="unsupervised", target="class"))
    small = dict(clustering_figures(result))["PCA cluster projection"]
    assert {trace.type for trace in small.data} == {"scatter"}

    monkeypatch.setattr(model_charts, "WEBGL_POINTS", 100)
    large = dict(clustering_figures(result))["PCA cluster projection"]
    assert {trace.type for trace in large.data} == {"scattergl"}
    assert sum(len(trace.x) for trace in large.data) == len(wine_df)
    residuals = make_experiment(
        task="regression",
        chart_data={"residuals": {"predicted": [1.0] * 101, "residual": [0.0] * 101}},
    )
    assert dict(experiment_figures(residuals))["Holdout residuals"].data[0].type == "scattergl"


def test_model_figures_can_be_registered_and_exported_to_an_offline_report(
    wine_df, wine_profile, monkeypatch
):
    plan = TaskPlan(task="classification", target="class", confirmed=True)
    result = run_experiment(wine_df, plan)
    analysis = AnalysisResult(task=plan.task, profile=wine_profile, plan=plan, results=result)
    figures = experiment_figures(result)
    monkeypatch.setattr(state, "st", SimpleNamespace(session_state={}))
    for title, figure in figures:
        state.add_figure(title, figure)

    report = generate_report(analysis, figures=state.get("figures")).decode("utf-8")

    assert len(figures) == 3
    for title, _ in figures:
        assert f"<h2>{title}</h2>" in report
    assert report.count('class="plotly-graph-div"') == len(figures)
    assert '<script src="https://cdn.plot.ly' not in report


@pytest.mark.parametrize(
    ("fixture", "task", "target", "page", "figure_title", "metric_label"),
    [
        (
            "wine_df",
            "classification",
            "class",
            "04_model_arena.py",
            "Holdout confusion matrix",
            "Selected model",
        ),
        (
            "customers_df",
            "regression",
            "monthly_spend",
            "04_model_arena.py",
            "Holdout residuals",
            "Selected model",
        ),
        (
            "wine_df",
            "unsupervised",
            "class",
            "05_clusters.py",
            "PCA cluster projection",
            "Selected k",
        ),
    ],
)
def test_model_pages_display_confirmed_results_and_register_figures_once(
    request, fixture, task, target, page, figure_title, metric_label
):
    df = request.getfixturevalue(fixture)
    profile = make_profile(df)
    plan = TaskPlan(task=task, target=target, confirmed=True)
    analysis = execute_plan(df, plan, profile)
    assert analysis.results is not None, analysis.error
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.session_state["df"] = df
    app.session_state["profile"] = profile
    app.session_state["analysis"] = analysis
    app.run().switch_page(f"app_pages/{page}").run()

    assert not app.exception, app.exception
    assert app.metric[0].label == metric_label
    assert app.dataframe
    expected = [figure_title]
    if isinstance(analysis.results, ExperimentResult):
        expected.insert(0, "Cross-validation leaderboard")
        if analysis.results.feature_importance:
            expected.append("Feature importance")
    else:
        expected.extend(["Silhouette by k", "Inertia by k"])
    assert len(app.get("plotly_chart")) == len(expected)
    headings = [heading.value for heading in app.subheader]
    assert [title for title in headings if title in expected] == expected
    titles = [title for title, _ in app.session_state["figures"]]
    assert titles == expected

    app.run()

    assert not app.exception, app.exception
    assert [title for title, _ in app.session_state["figures"]] == titles
    app.switch_page("app_pages/08_reports.py").run()
    assert not app.exception, app.exception
    assert app.get("download_button")


@pytest.mark.parametrize(
    ("page", "task_label"),
    [("04_model_arena.py", "classification"), ("05_clusters.py", "clustering")],
)
def test_model_pages_prompt_for_confirmed_analysis(wine_df, wine_profile, page, task_label):
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.session_state["df"] = wine_df
    app.session_state["profile"] = wine_profile
    app.run().switch_page(f"app_pages/{page}").run()

    assert not app.exception, app.exception
    assert any(task_label in info.value and "Assistant" in info.value for info in app.info)
    assert not app.get("plotly_chart")


def test_coefficient_importance_by_number_of_rows():
    """Hand-computed: binary/regression keep the signed row; multiclass averages |coef|."""
    from doom.ml.experiment import _coefficient_importance

    assert _coefficient_importance(np.array([0.5, -2.0])) == [0.5, -2.0]
    assert _coefficient_importance(np.array([[0.5, -2.0]])) == [0.5, -2.0]
    multiclass = np.array([[1.0, -0.2], [-0.4, 0.1], [-0.6, 0.1]])  # columns sum to zero
    assert _coefficient_importance(multiclass) == pytest.approx([2.0 / 3, 0.4 / 3])


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_random_forest_is_an_opt_in_candidate_with_a_dummy(wine_df, task):
    plan = TaskPlan(task=task, target="class", random_state=13)
    original = run_experiment(wine_df, plan)
    result = run_experiment(wine_df, plan, include_random_forest=True)
    repeat = run_experiment(wine_df, plan, include_random_forest=True)

    assert "random_forest" not in [score.name for score in original.leaderboard]
    assert "random_forest" in [score.name for score in result.leaderboard]
    assert result.baseline == original.baseline
    assert result.run_metadata.model_params["random_forest"]["random_state"] == 13
    assert result.leaderboard == repeat.leaderboard


def test_permutation_importance_scores_raw_features_on_cv_validation_rows(monkeypatch):
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"signal": [0, 1] * 40, "noise": rng.normal(size=80), "target": [0, 1] * 40})
    plan = TaskPlan(task="classification", target="target", models=["decision_tree"])
    train, holdout = train_test_split(
        df.index, stratify=df["target"], test_size=plan.test_size, random_state=plan.random_state
    )
    original = experiment.permutation_importance
    validated = []

    def record_importance(estimator, inputs, target, **kwargs):
        assert set(inputs.index).isdisjoint(holdout)
        validated.extend(inputs.index)
        return original(estimator, inputs, target, **kwargs)

    monkeypatch.setattr(experiment, "permutation_importance", record_importance)
    result = run_experiment(df, plan, use_permutation_importance=True)
    assert sorted(validated) == sorted(train)
    assert result.importance_kind == "permutation"
    assert result.feature_importance["signal"] > 0.2
    assert result.feature_importance["noise"] == 0
    chart = dict(experiment_figures(result))["Feature importance"]
    note = chart.layout.annotations[0].text.replace("<br>", " ").replace("- ", "-")
    assert "cross-validation folds of the training data" in note


def test_tree_grid_uses_inner_cv_and_keeps_fitted_pipeline(monkeypatch):
    df = pd.DataFrame({"x": [0, 1] * 30, "target": [0, 1] * 30})
    plan = TaskPlan(task="classification", target="target", models=["decision_tree"])
    original = experiment.cross_validate
    searches = []

    def record_cv(estimator, inputs, target, **kwargs):
        if isinstance(estimator, experiment.GridSearchCV):
            searches.append(estimator)
            assert estimator.cv.n_splits == 3
            assert estimator.estimator.named_steps["preprocessor"] is not None
        return original(estimator, inputs, target, **kwargs)

    monkeypatch.setattr(experiment, "cross_validate", record_cv)
    result = run_experiment(df, plan, tune_decision_tree=True)
    params = result.run_metadata.model_params["decision_tree"]
    assert len(searches) == 1
    assert len(params["search_grid"]) == 2
    assert result.selected_model == "decision_tree"
    assert result.baseline is not None
    assert result.fitted_pipeline.predict(pd.DataFrame({"x": [0, 1]})).tolist() == [0, 1]
    assert all(
        result.fitted_pipeline.get_params()[key] == value
        for key, value in params["best_params"].items()
    )


def test_nested_tree_search_rejects_insufficient_inner_training_rows():
    df = pd.DataFrame({"x": range(8), "target": [0, 1] * 4})
    plan = TaskPlan(task="classification", target="target", cv_folds=2)
    with pytest.raises(DoomValidationError, match="too few rows for an inner"):
        run_experiment(df, plan, tune_decision_tree=True)


def test_holdout_values_do_not_change_date_feature_selection():
    df = pd.DataFrame({"x": range(16), "event": ["2024-01-01", "2024-02-01"] * 8, "y": [0, 1] * 8})
    plan = TaskPlan(task="classification", target="y", features=["x", "event"])
    _, holdout = train_test_split(
        df.index, stratify=df["y"], test_size=plan.test_size, random_state=plan.random_state
    )
    original = run_experiment(df, plan)
    df.loc[holdout[0], "event"] = "unknown date"
    changed = run_experiment(df, plan)

    assert original.feature_names == changed.feature_names == ["x"]
    assert original.leaderboard == changed.leaderboard
    assert original.holdout_metrics == changed.holdout_metrics
    assert len(changed.fitted_pipeline.predict(df[["x"]])) == len(df)


def test_hierarchical_clustering_and_dendrogram_exclude_target_and_ids():
    df = pd.DataFrame(
        {
            "id": range(1, 7),
            "x": [1, 2, 3, 10, 11, 12],
            "y": [1, 3, 2, 11, 10, 12],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )
    result = run_hierarchical_clustering(
        df, TaskPlan(task="unsupervised", target="target", k_range=(2, 3)), k=2
    )
    assert result.features_used == ["x", "y"]
    assert result.row_positions == list(range(6))
    assert result.labels == [0, 0, 0, 1, 1, 1]
    assert len(result.merges) == 5 and result.merges[-1][3] == 6
    figure = hierarchy_figure(result)
    assert set(figure.layout.xaxis.ticktext) == set("123456")
    assert len(figure.data[0].x) == 25


def test_hierarchical_clustering_limits_and_records_a_seeded_sample(wine_df, monkeypatch):
    monkeypatch.setattr(clustering, "HIERARCHICAL_SAMPLE", 12)
    plan = TaskPlan(task="unsupervised", target="class", random_state=7)
    result = run_hierarchical_clustering(wine_df, plan, k=3)
    repeat = run_hierarchical_clustering(wine_df, plan, k=3)
    assert len(result.row_positions) == 12
    assert result.row_positions == repeat.row_positions
    assert result.merges == repeat.merges
    assert "seeded sample" in " ".join(result.warnings)
    with pytest.raises(DoomValidationError, match="out of range"):
        run_hierarchical_clustering(wine_df, plan, k=9)


def test_large_clustering_reports_invalid_silhouette_sample(monkeypatch):
    monkeypatch.setattr(clustering, "SILHOUETTE_SAMPLE", 10)
    rng = np.random.RandomState(42)
    rare_index = rng.permutation(11)[-1]
    values = np.zeros((11, 2))
    values[rare_index] = [1, 2]
    plan = TaskPlan(task="unsupervised", k_range=(2, 2))
    with pytest.raises(DoomValidationError, match="No cluster count"):
        run_clustering(pd.DataFrame(values, columns=["x", "y"]), plan)


def test_multiclass_logistic_importance_is_not_zero(wine_df):
    """Regression: the signed mean of multinomial coefficients is always ~0 (bug in A-11)."""
    plan = TaskPlan(
        task="classification",
        target="class",
        models=["logistic_regression"],
        confirmed=True,
    )
    result = run_experiment(wine_df, plan)
    assert result.selected_model == "logistic_regression"
    importance = result.feature_importance
    assert importance and set(importance) == set(wine_df.columns) - {"class"}  # no prefixes
    assert max(abs(v) for v in importance.values()) > 0.1
    assert all(v >= 0 for v in importance.values())  # magnitudes for multiclass


def test_prediction_run_warns_about_leaking_inputs_from_training_rows(monkeypatch):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 80)
    df = pd.DataFrame({"x": rng.normal(size=80), "outcome": np.where(y == 1, "w", "l"), "y": y})
    seen = []
    original = experiment.leakage_warnings
    monkeypatch.setattr(
        experiment,
        "leakage_warnings",
        lambda X, target: seen.append(len(X)) or original(X, target),
    )

    result = run_experiment(df, TaskPlan(task="classification", target="y"))

    assert [w for w in result.warnings if "leakage" in w and "'outcome'" in w]
    assert not [w for w in result.warnings if "'x'" in w]
    assert seen == [64]  # 80% of 80: the holdout isn't looked at


@pytest.mark.parametrize("name", ["when", "start_date"])
def test_inputs_that_are_all_dates_get_a_clear_message(name):
    days = pd.date_range("2024-01-01", periods=40).strftime("%Y-%m-%d")
    df = pd.DataFrame({name: days, "y": [0, 1] * 20})

    with pytest.raises(DoomValidationError, match="holds dates"):
        run_experiment(df, TaskPlan(task="classification", target="y", features=[name]))


def test_dendrogram_matches_scipy(wine_df):
    result = run_hierarchical_clustering(wine_df, TaskPlan(task="unsupervised"), k=3)
    figure = hierarchy_figure(result)
    expected = dendrogram(result.merges, no_plot=True)

    def branches(xs, ys):
        return sorted(zip(map(tuple, xs), map(tuple, ys), strict=True))

    x, y = figure.data[0].x, figure.data[0].y
    drawn = branches(
        [np.round(x[i : i + 4], 6) for i in range(0, len(x), 5)],
        [np.round(y[i : i + 4], 6) for i in range(0, len(y), 5)],
    )
    assert drawn == branches(np.round(expected["icoord"], 6), np.round(expected["dcoord"], 6))
    assert list(figure.layout.xaxis.ticktext) == [
        str(result.row_positions[leaf] + 1) for leaf in expected["leaves"]
    ]


def test_dendrogram_draws_a_very_deep_tree():
    """1,500 equal rows chain into a tree deeper than Python's recursion limit."""
    rng = np.random.default_rng(0)
    values = np.vstack([np.zeros((1500, 2)), rng.normal(size=(100, 2))])
    df = pd.DataFrame(values, columns=["a", "b"])
    result = run_hierarchical_clustering(df, TaskPlan(task="unsupervised"), k=3)

    figure = hierarchy_figure(result)

    assert len(figure.data[0].x) == 5 * (len(df) - 1)


def test_permutation_chart_puts_negative_scores_last():
    result = make_experiment(
        feature_importance={"noise": -0.3, "signal": 0.2, "weak": 0.01},
        importance_kind="permutation",
    )
    chart = dict(experiment_figures(result))["Feature importance"]
    assert list(chart.data[0].y) == ["signal", "weak", "noise"]
