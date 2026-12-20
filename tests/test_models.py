from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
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
from doom.ml import experiment, run_clustering, run_experiment
from doom.ml.experiment import (
    _CLASSIFICATION_METRICS,
    _REGRESSION_METRICS,
    _holdout_diagnostics,
)
from doom.reporting.generator import generate_report
from doom.visualization.model_charts import clustering_figures, experiment_figures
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


def test_holdout_must_represent_rare_class():
    df = pd.DataFrame({"x": range(100), "target": [0] * 98 + [1] * 2})

    with pytest.raises(DoomValidationError, match="every target class in both sets"):
        run_experiment(df, TaskPlan(task="classification", target="target"))


def test_three_row_minority_reduces_cv_folds():
    df = pd.DataFrame({"x": range(100), "target": [0] * 97 + [1] * 3})

    result = run_experiment(df, TaskPlan(task="classification", target="target"))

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
        run_experiment(df, TaskPlan(task="regression", target="target"))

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


def test_clustering_rejects_k_at_or_above_row_count():
    df = pd.DataFrame({"x": [0, 1, 2], "y": [1, 2, 3]})
    plan = TaskPlan(task="unsupervised", k_range=(2, 3))

    with pytest.raises(DoomValidationError, match="maximum k must be smaller"):
        run_clustering(df, plan)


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
