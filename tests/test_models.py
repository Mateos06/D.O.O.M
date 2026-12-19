from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_wine

from doom.contracts import (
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
        return real_cross_validate(pipeline, X_train, y_train, cv=cv, **kwargs)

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
    result = run_experiment(
        df,
        TaskPlan(task="classification", target="target", cv_folds=2),
    )

    assert "customer_id" not in result.feature_names
    assert "target" not in result.feature_names
    assert "age" in result.feature_ranges
    assert "segment" in result.feature_categories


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
        {"customer_id": [1, 2, 3, 4], "x": [1, 1, 9, 9], "y": [2, 2, 8, 8]},
        index=[4, 3, 2, 1],
    )
    plan = TaskPlan(
        task="unsupervised", k_range=(2, 3), features=["customer_id", "x", "y"], random_state=7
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
