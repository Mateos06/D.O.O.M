"""Supervised classification and regression experiments."""

from __future__ import annotations

import platform
import re
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.utils.multiclass import type_of_target

from doom.contracts import (
    BASELINES,
    LOWER_IS_BETTER,
    METRICS,
    DoomValidationError,
    ExperimentResult,
    FeatureSchema,
    ModelScore,
    PreprocessSettings,
    RunMetadata,
    TaskPlan,
)
from doom.data import build_preprocessor, leakage_warnings, profile_dataset
from doom.data.profiler import dataset_hash, is_iso_date_text

_CLASSIFICATION_METRICS = {
    "macro_f1": lambda y, pred: f1_score(y, pred, average="macro", zero_division=0),
    "accuracy": accuracy_score,
    "macro_precision": lambda y, pred: precision_score(y, pred, average="macro", zero_division=0),
    "macro_recall": lambda y, pred: recall_score(y, pred, average="macro", zero_division=0),
}

_REGRESSION_METRICS = {
    "mae": mean_absolute_error,
    "rmse": lambda y, pred: float(np.sqrt(mean_squared_error(y, pred))),
    "r2": r2_score,
}
_TREE_GRID = {"model__max_depth": [3, None], "model__min_samples_leaf": [1, 3]}
_PERMUTATION_REPEATS = 5


def _validation(message: str, hint: str) -> DoomValidationError:
    return DoomValidationError(message, hint)


def _only_dates() -> DoomValidationError:
    return _validation(
        "Every selected input column holds dates, which the models can't use.",
        "Pick other columns, or add numbers derived from the dates, such as the year or month.",
    )


def _is_declared_date_column(series: pd.Series, name: str) -> bool:
    """Recognize dates from dtype or column name without inspecting their values."""
    if pd.api.types.is_datetime64_any_dtype(series):
        return True
    if pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
        return False
    words = re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower())
    return "date" in words


def _categorical_columns(frame: pd.DataFrame, columns: list[str]) -> list[str]:
    """Keep text inputs whose fitted rows do not identify them as dates."""
    return [name for name in columns if not is_iso_date_text(frame[name])]


def _feature_columns(df: pd.DataFrame, plan: TaskPlan) -> tuple[list[str], list[str], list[str]]:
    if plan.features is not None:
        features = list(plan.features)
    else:
        # The same columns the app proposes: none the dataset profile sets aside
        # (identifiers, row numbers, constant or empty columns, free text, dates).
        usable = set(profile_dataset(df).feature_schema.usable_features())
        features = [column for column in df.columns if column in usable and column != plan.target]

    invalid = [column for column in features if column not in df.columns]
    if invalid:
        raise _validation(
            f"Unknown feature column(s): {', '.join(invalid)}.",
            "Choose feature names that exist in the uploaded dataset.",
        )
    if plan.target in features:
        raise _validation(
            "The target column must not be one of the input features.",
            "Remove the target from the feature list.",
        )

    numeric = [
        column
        for column in features
        if pd.api.types.is_numeric_dtype(df[column]) and not pd.api.types.is_bool_dtype(df[column])
    ]
    categorical = [column for column in features if column not in numeric]
    datetime = [column for column in features if _is_declared_date_column(df[column], column)]
    categorical = [column for column in categorical if column not in datetime]
    usable = [column for column in features if column not in datetime]
    return usable, numeric, categorical


def _classification_candidate(
    name: str, random_state: int
) -> LogisticRegression | DecisionTreeClassifier | RandomForestClassifier:
    if name == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=random_state)
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_state)
    raise _validation(
        f"Unknown classification model: {name}.", "Use the models listed in TaskPlan."
    )


def _regression_candidate(
    name: str, random_state: int
) -> LinearRegression | DecisionTreeRegressor | RandomForestRegressor:
    if name == "linear_regression":
        return LinearRegression()
    if name == "decision_tree":
        return DecisionTreeRegressor(random_state=random_state)
    if name == "random_forest":
        return RandomForestRegressor(random_state=random_state)
    raise _validation(f"Unknown regression model: {name}.", "Use the models listed in TaskPlan.")


def _package_versions() -> dict[str, str]:
    result = {"python": platform.python_version()}
    for name in ("numpy", "pandas", "scikit-learn"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "unknown"
    return result


def _feature_metadata(
    X_train: pd.DataFrame,
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[list[str], dict[str, tuple[float, float]], dict[str, list[str]]]:
    ranges: dict[str, tuple[float, float]] = {}
    categories: dict[str, list[str]] = {}
    for column in numeric_features:
        if X_train[column].notna().any():
            ranges[column] = (
                float(X_train[column].min()),
                float(X_train[column].max()),
            )
    for column in categorical_features:
        values = X_train[column].dropna().unique().tolist()
        categories[column] = [str(value) for value in values]
    return list(X_train.columns), ranges, categories


def _holdout_diagnostics(
    y_test: pd.Series, predictions: np.ndarray, classes: list[Any] | None
) -> dict[str, Any]:
    if classes is not None:
        return {
            "confusion_matrix": {
                "labels": [str(label) for label in classes],
                "counts": confusion_matrix(y_test, predictions, labels=classes).tolist(),
            }
        }
    return {
        "residuals": {
            "predicted": predictions.tolist(),
            "residual": (y_test.to_numpy() - predictions).tolist(),
        }
    }


def _score_model(
    name: str,
    pipeline: Pipeline | GridSearchCV,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    scorer: str,
    metric: str,
    *,
    is_baseline: bool = False,
) -> ModelScore:
    try:
        scores = cross_validate(
            pipeline, X_train, y_train, cv=cv_splits, scoring=scorer, error_score="raise"
        )["test_score"]
    except (TypeError, ValueError) as exc:
        raise _validation(
            f"Cross-validation could not run for {name}.",
            "Check that numeric values are finite and that the selected columns are usable.",
        ) from exc
    scores = -scores if metric in LOWER_IS_BETTER else scores
    if not np.isfinite(scores).all():
        raise _validation(
            f"Cross-validation produced an undefined {metric} score for {name}.",
            "Choose another primary metric or provide more training data.",
        )
    return ModelScore(
        name=name,
        cv_mean=float(np.mean(scores)),
        cv_std=float(np.std(scores, ddof=1)),
        is_baseline=is_baseline,
    )


def _tree_search_splitter(
    y_train: pd.Series, outer_splits: list[tuple[np.ndarray, np.ndarray]], plan: TaskPlan
) -> KFold | StratifiedKFold:
    if plan.task == "classification":
        size = min(int(y_train.iloc[train].value_counts().min()) for train, _ in outer_splits)
        splitter = StratifiedKFold
    else:
        size = min(len(train) for train, _ in outer_splits)
        if plan.metric == "r2":
            size //= 2
        splitter = KFold
    if size < 2:
        raise _validation(
            "The outer folds leave too few rows for an inner tree search.",
            "Use more training rows or run without tree tuning.",
        )
    return splitter(n_splits=min(3, size), shuffle=True, random_state=plan.random_state)


def _permutation_scores(
    estimator: Pipeline | GridSearchCV,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: list[tuple[np.ndarray, np.ndarray]],
    scorer: str,
    random_state: int,
) -> dict[str, float]:
    fold_importances = []
    for train, valid in cv_splits:
        pipeline = clone(estimator).fit(X_train.iloc[train], y_train.iloc[train])
        scores = permutation_importance(
            pipeline,
            X_train.iloc[valid],
            y_train.iloc[valid],
            scoring=scorer,
            n_repeats=_PERMUTATION_REPEATS,
            random_state=random_state,
        )
        fold_importances.append(scores.importances_mean)
    return dict(zip(X_train.columns, np.mean(fold_importances, axis=0).tolist(), strict=True))


def run_experiment(
    df: pd.DataFrame,
    plan: TaskPlan,
    *,
    include_random_forest: bool = False,
    use_permutation_importance: bool = False,
    tune_decision_tree: bool = False,
) -> ExperimentResult:
    """Run a supervised experiment with a Dummy and optional ML API extensions."""
    if not isinstance(df, pd.DataFrame):
        raise _validation(
            "The experiment input must be a pandas DataFrame.",
            "Load the dataset with a DataFrame-returning function.",
        )
    if df.empty:
        raise _validation(
            "The dataset is empty.",
            "Upload a dataset containing at least one row.",
        )
    if plan.task not in ("classification", "regression"):
        raise _validation(
            f"Task {plan.task!r} is not a supervised experiment.",
            "Use classification or regression in the TaskPlan.",
        )
    if not plan.target:
        raise _validation(
            "The TaskPlan does not specify a target column.",
            "Add a target column name to the plan.",
        )
    if plan.target not in df.columns:
        raise _validation(
            f"Target column '{plan.target}' was not found.",
            "Choose a target column that exists in the dataset.",
        )
    if not df.columns.is_unique or df.columns.inferred_type != "string":
        raise _validation(
            "The dataset must have unique text column names.",
            "Rename any duplicate or non-text headers and retry.",
        )
    if plan.features is not None and len(set(plan.features)) != len(plan.features):
        raise _validation("The feature list contains duplicates.", "Select each feature once.")
    if not 0 <= plan.random_state <= np.iinfo(np.uint32).max:
        raise _validation("The random seed is out of range.", "Use a seed from 0 to 4294967295.")
    if df[plan.target].isna().any():
        raise _validation(
            f"Target column '{plan.target}' contains missing values.",
            "Remove rows with missing target values before running the experiment.",
        )

    features, numeric_features, categorical_features = _feature_columns(df, plan)
    if not features and plan.features:
        raise _only_dates()  # dates are the only thing removed from an explicit list
    if not features:
        raise _validation(
            "No usable input features remain.",
            "Choose at least one feature other than the target. Identifier, constant, free-text "
            "and date columns aren't picked automatically.",
        )
    X = df[features]
    y = df[plan.target]

    if plan.task == "classification":
        try:
            target_kind = type_of_target(y)
        except (TypeError, ValueError) as exc:
            raise _validation(
                "The classification target contains unsupported values.",
                "Use a column of text labels or discrete numeric classes.",
            ) from exc
        if target_kind not in {"binary", "multiclass"}:
            raise _validation(
                "The classification target must contain discrete classes.",
                "Choose a class label or use a regression plan for continuous values.",
            )
        class_counts = y.value_counts()
        if len(class_counts) < 2:
            raise _validation(
                "Classification requires at least two target classes.",
                "Provide a target with at least two observed classes.",
            )
        if int(class_counts.min()) < 2:
            raise _validation(
                "A target class has fewer than two observations.",
                "Combine rare classes or add more observations before cross-validation.",
            )
        stratify = y
    else:
        if not pd.api.types.is_numeric_dtype(y):
            raise _validation(
                f"Regression target '{plan.target}' must be numeric.",
                "Choose a numeric target or use a classification plan.",
            )
        try:
            y = y.astype(float)
        except (TypeError, ValueError) as exc:
            raise _validation(
                f"Regression target '{plan.target}' could not be converted to numbers.",
                "Clean the target column and retry.",
            ) from exc
        if not np.isfinite(y).all():
            raise _validation(
                "The regression target contains non-finite values.",
                "Remove rows with infinite target values before running the experiment.",
            )
        stratify = None

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=plan.test_size,
            random_state=plan.random_state,
            stratify=stratify,
        )
    except ValueError as exc:
        raise _validation(
            "The train/test split could not be created.",
            "Reduce test_size or add enough observations for each target class.",
        ) from exc

    usable_categories = _categorical_columns(X_train, categorical_features)
    used_features = [
        name for name in features if name in numeric_features or name in usable_categories
    ]
    if not used_features:
        raise _only_dates()
    if not X_train[used_features].notna().any().any():
        raise _validation(
            "All selected features are missing in the training data.",
            "Select features with observed training values.",
        )
    if plan.task == "classification":
        if set(y_train) != set(y) or set(y_test) != set(y):
            raise _validation(
                "The train/test split does not represent every target class in both sets.",
                "Adjust the test size or provide more observations for rare classes.",
            )
        cv_folds = min(plan.cv_folds, int(y_train.value_counts().min()))
        if cv_folds < 2:
            raise _validation(
                "Cross-validation needs at least two observations in the smallest class.",
                "Add observations or adjust the test size to leave more training rows.",
            )
        splitter = StratifiedKFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=plan.random_state,
        )
        cv_splits = list(splitter.split(X_train, y_train))
        baseline_estimator = DummyClassifier(strategy="most_frequent")
    else:
        cv_folds = min(plan.cv_folds, len(X_train))
        if cv_folds < 2:
            raise _validation(
                "Cross-validation needs at least two training observations.",
                "Use a larger dataset.",
            )
        splitter = KFold(
            n_splits=cv_folds,
            shuffle=True,
            random_state=plan.random_state,
        )
        cv_splits = list(splitter.split(X_train))
        baseline_estimator = DummyRegressor(strategy="mean")

    cv_scorer = {
        "classification": {
            "macro_f1": "f1_macro",
            "accuracy": "accuracy",
            "macro_precision": "precision_macro",
            "macro_recall": "recall_macro",
        },
        "regression": {
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error",
            "r2": "r2",
        },
    }
    metric = plan.metric or METRICS[plan.task][0]
    if metric == "r2" and (len(y_test) < 2 or min(len(valid) for _, valid in cv_splits) < 2):
        raise _validation(
            "R² requires at least two rows in every validation fold and the holdout.",
            "Use MAE or RMSE, or adjust the split and fold count.",
        )
    scorer = cv_scorer[plan.task][metric]
    schema = FeatureSchema(numeric=numeric_features, categorical=categorical_features)
    settings = PreprocessSettings(categorical_impute="most_frequent")
    preprocessor = build_preprocessor(schema, settings)
    preprocessor.set_params(
        transformers=[
            (name, steps, partial(_categorical_columns, columns=columns))
            if name == "categorical"
            else (name, steps, columns)
            for name, steps, columns in preprocessor.transformers
        ]
    )
    model_names = list(plan.models)
    if include_random_forest:
        model_names.append("random_forest")
    inner_cv = None
    if tune_decision_tree:
        if "decision_tree" not in model_names:
            raise _validation(
                "Tree tuning needs a Decision Tree candidate.", "Include decision_tree in the plan."
            )
        inner_cv = _tree_search_splitter(y_train, cv_splits, plan)
    baseline_name = BASELINES[plan.task]
    baseline = Pipeline([("preprocessor", preprocessor), ("model", baseline_estimator)])
    leaderboard = [
        _score_model(
            baseline_name, baseline, X_train, y_train, cv_splits, scorer, metric, is_baseline=True
        )
    ]

    candidates: dict[str, Pipeline | GridSearchCV] = {}
    model_params = {baseline_name: baseline_estimator.get_params()}
    for name in model_names:
        estimator = (
            _classification_candidate(name, plan.random_state)
            if plan.task == "classification"
            else _regression_candidate(name, plan.random_state)
        )
        pipeline: Pipeline | GridSearchCV = Pipeline(
            [("preprocessor", preprocessor), ("model", estimator)]
        )
        model_params[name] = estimator.get_params()
        if name == "decision_tree" and inner_cv is not None:
            pipeline = GridSearchCV(
                pipeline, _TREE_GRID, cv=inner_cv, scoring=scorer, error_score="raise"
            )
            model_params[name]["search_grid"] = _TREE_GRID
            model_params[name]["inner_cv_folds"] = inner_cv.n_splits
        leaderboard.append(
            _score_model(name, pipeline, X_train, y_train, cv_splits, scorer, metric)
        )
        candidates[name] = pipeline

    reverse = metric not in LOWER_IS_BETTER
    leaderboard.sort(key=lambda item: item.cv_mean, reverse=reverse)
    selected_name = leaderboard[0].name
    selected_candidate = candidates.get(selected_name, baseline)

    try:
        importance_scores = (
            _permutation_scores(
                selected_candidate, X_train, y_train, cv_splits, scorer, plan.random_state
            )
            if use_permutation_importance
            else None
        )
        fitted = clone(selected_candidate).fit(X_train, y_train)
        if isinstance(fitted, GridSearchCV):
            selected_estimator = fitted.best_estimator_
            model_params[selected_name]["best_params"] = fitted.best_params_
        else:
            selected_estimator = fitted
        y_pred = selected_estimator.predict(X_test)
        y_baseline_pred = y_pred
        if selected_name != baseline_name:
            y_baseline_pred = baseline.fit(X_train, y_train).predict(X_test)
    except (TypeError, ValueError) as exc:
        raise _validation(
            "The selected model could not be evaluated on the holdout.",
            "Check that numeric values are finite and that the selected columns are usable.",
        ) from exc

    warnings = []
    left_out = [column for column in plan.features or [] if column not in used_features]
    if left_out:
        names = ", ".join(f"'{column}'" for column in left_out)
        warnings.append(
            f"Left out as dates: {names}. Dates are not used as model inputs; add numbers "
            "derived from them (such as the year or month) as columns to use them."
        )
    # Training rows only: the holdout stays unseen until the final score.
    warnings.extend(leakage_warnings(X_train[used_features], y_train))
    duplicate_share = float(df.duplicated().mean())
    if duplicate_share > 0.01:
        warnings.append(
            f"{duplicate_share:.1%} of rows are exact duplicates. Identical rows may cross the "
            "split and inflate validation scores."
        )
    if cv_folds < plan.cv_folds:
        warnings.append(f"Cross-validation folds reduced from {plan.cv_folds} to {cv_folds}.")
    metric_functions = (
        _CLASSIFICATION_METRICS if plan.task == "classification" else _REGRESSION_METRICS
    )
    if plan.task == "regression" and len(y_test) < 2:
        metric_functions = {name: func for name, func in metric_functions.items() if name != "r2"}
        warnings.append("Holdout R² is unavailable because the holdout has fewer than two rows.")
    holdout_metrics = {
        name: float(function(y_test, y_pred)) for name, function in metric_functions.items()
    }
    baseline_metrics = {
        name: float(function(y_test, y_baseline_pred))
        for name, function in metric_functions.items()
    }

    labels = sorted(y_train.unique().tolist()) if plan.task == "classification" else None
    feature_names, feature_ranges, feature_categories = _feature_metadata(
        X_train[used_features],
        numeric_features,
        usable_categories,
    )

    feature_importance: dict[str, float] | None = None
    importance_kind: str | None = None
    model = selected_estimator.named_steps["model"]
    if importance_scores is not None:
        feature_importance = {name: importance_scores[name] for name in used_features}
        importance_kind = "permutation"
        model_params[selected_name]["permutation_importance"] = {
            "partition": "training_cv_validation",
            "repeats": _PERMUTATION_REPEATS,
        }
    elif hasattr(model, "coef_"):
        names = _output_feature_names(selected_estimator, features)
        feature_importance = dict(zip(names, _coefficient_importance(model.coef_), strict=True))
        importance_kind = "coefficient"
    elif hasattr(model, "feature_importances_"):
        names = _output_feature_names(selected_estimator, features)
        feature_importance = {
            name: float(value)
            for name, value in zip(names, model.feature_importances_, strict=True)
        }
        importance_kind = "impurity"

    return ExperimentResult(
        task=plan.task,
        metric=metric,
        leaderboard=leaderboard,
        selected_model=selected_name,
        holdout_metrics=holdout_metrics,
        baseline_holdout_metrics=baseline_metrics,
        feature_importance=feature_importance,
        importance_kind=importance_kind,
        classes=[str(label) for label in labels] if labels is not None else None,
        feature_names=feature_names,
        feature_ranges=feature_ranges,
        feature_categories=feature_categories,
        chart_data={
            **_holdout_diagnostics(y_test, y_pred, labels),
            "leaderboard": [
                {
                    "name": score.name,
                    "cv_mean": score.cv_mean,
                    "cv_std": score.cv_std,
                    "is_baseline": score.is_baseline,
                }
                for score in leaderboard
            ],
        },
        fitted_pipeline=selected_estimator,
        warnings=warnings,
        run_metadata=RunMetadata(
            dataset_hash=dataset_hash(df),
            random_state=plan.random_state,
            test_size=plan.test_size,
            cv_folds=cv_folds,
            model_params=model_params,
            preprocessing={
                "numeric_features": numeric_features,
                "categorical_features": usable_categories,
                "scaler": "standard",
                "categorical_encoder": "one_hot",
                "numeric_impute": settings.numeric_impute,
                "categorical_impute": settings.categorical_impute,
            },
            library_versions=_package_versions(),
        ),
    )


def _coefficient_importance(coef: np.ndarray) -> list[float]:
    """One importance value per input column from a linear model's coefficients.

    Binary classification and regression have one row of coefficients: keep it, sign
    included. Multiclass models have one row per class, and multinomial coefficients sum
    to zero across classes for every feature, so a signed mean is always zero. Use the
    mean absolute coefficient instead: how strongly the feature moves the classes apart.
    """
    coefficients = np.asarray(coef, dtype=float)
    if coefficients.ndim == 1:
        return coefficients.tolist()
    if coefficients.shape[0] == 1:
        return coefficients[0].tolist()
    return np.abs(coefficients).mean(axis=0).tolist()


def _output_feature_names(pipeline, features: list[str]) -> list[str]:
    """Preprocessed column names without the ColumnTransformer prefix (``numeric__``).

    The prefixes are kept if dropping them would make two names the same.
    """
    names = [
        str(name) for name in pipeline.named_steps["preprocessor"].get_feature_names_out(features)
    ]
    short = [name.split("__", 1)[-1] for name in names]
    return short if len(set(short)) == len(short) else names
