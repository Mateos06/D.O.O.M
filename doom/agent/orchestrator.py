"""Run a confirmed TaskPlan by calling allow-listed engine functions only.

No plan source (user, rules or LLM) can name a function to call: the task type picks
the engine from ``ENGINES``, a fixed table. Engines are imported lazily, so the app
still runs while a teammate's engine is not built yet; the user then gets a clear
"not available yet" message instead of a crash.
"""

from __future__ import annotations

import importlib
import logging
from collections.abc import Callable
from typing import Any

import pandas as pd

from doom.agent.planner import proposed_features
from doom.config import get_settings
from doom.contracts import (
    SUPERVISED_TASKS,
    AnalysisResult,
    ClusteringResult,
    DatasetProfile,
    DoomValidationError,
    ExperimentResult,
    StatisticsResult,
    TaskPlan,
)

#: The allow-list. task -> (dotted path, owner issue). Nothing else is ever called.
ENGINES: dict[str, tuple[str, str]] = {
    "statistics": ("doom.data:run_statistics", "D-04"),
    "classification": ("doom.ml:run_experiment", "M-03"),
    "regression": ("doom.ml:run_experiment", "M-03"),
    "unsupervised": ("doom.ml:run_clustering", "M-06"),
}
_EXPECTED: dict[str, type] = {
    "statistics": StatisticsResult,
    "classification": ExperimentResult,
    "regression": ExperimentResult,
    "unsupervised": ClusteringResult,
}

Engine = Callable[[pd.DataFrame, TaskPlan], Any]

_log = logging.getLogger("doom")

_STANDARD_LIMITATIONS: dict[str, list[str]] = {
    "classification": [
        "Scores come from one held-out test set; a different split would give somewhat "
        "different numbers.",
        "Feature importance shows association with the prediction, not cause and effect.",
        "Predicted probabilities are not calibrated; don't read them as exact risks.",
    ],
    "regression": [
        "Scores come from one held-out test set; a different split would give somewhat "
        "different numbers.",
        "Feature importance shows association with the prediction, not cause and effect.",
        "Predictions outside the range of the training data are unreliable.",
    ],
    "unsupervised": [
        "Clusters describe structure in this data; they are not ground-truth categories.",
        "Silhouette scores are only comparable within the same features and scaling.",
    ],
    "statistics": [
        "Correlation measures association, not causation.",
    ],
}


def resolve_engine(task: str) -> Engine:
    """Import the allow-listed engine for ``task``, or raise DoomValidationError."""
    if task not in ENGINES:
        raise DoomValidationError(
            f"Unknown analysis type {task!r}.",
            "Choose statistics, classification, regression or unsupervised.",
        )
    path, issue = ENGINES[task]
    module_name, func_name = path.split(":")
    try:
        module = importlib.import_module(module_name)
        func = getattr(module, func_name)
    except (ImportError, AttributeError) as exc:
        raise DoomValidationError(
            f"The {task} engine isn't available yet.",
            f"It is being built under issue {issue}. Try another analysis for now.",
        ) from exc
    return func


def _check_limits(plan: TaskPlan) -> None:
    """Enforce the experiment limits in ``doom.config`` (KB section 7)."""
    settings = get_settings()
    if plan.task in SUPERVISED_TASKS:
        if len(set(plan.models)) != len(plan.models):
            raise DoomValidationError(
                "The plan lists the same model more than once.", "Pick each model once."
            )
        if len(plan.models) > settings.max_models:
            raise DoomValidationError(
                f"The plan has {len(plan.models)} candidate models; the limit is "
                f"{settings.max_models}.",
                "Remove some candidate models.",
            )
        if plan.cv_folds > settings.max_cv_folds:
            raise DoomValidationError(
                f"{plan.cv_folds} cross-validation folds is over the limit of "
                f"{settings.max_cv_folds}.",
                f"Use between 2 and {settings.max_cv_folds} folds.",
            )
    if plan.task == "unsupervised" and plan.k_range[1] > settings.max_k:
        raise DoomValidationError(
            f"The plan tries up to {plan.k_range[1]} clusters; the limit is {settings.max_k}.",
            f"Choose a cluster range that ends at {settings.max_k} or below.",
        )


def validate_plan(df: pd.DataFrame, plan: TaskPlan, profile: DatasetProfile) -> None:
    """Check the plan against the actual data before anything runs."""
    if not plan.confirmed:
        raise DoomValidationError(
            "This plan hasn't been confirmed.",
            "Review the plan and press Confirm before running it.",
        )
    if df is None or df.empty:
        raise DoomValidationError("There is no data to analyse.", "Upload a CSV first.")
    if list(df.columns) != list(profile.columns):
        raise DoomValidationError(
            "The dataset changed after it was profiled.",
            "Reload the dataset and confirm the plan again.",
        )
    _check_limits(plan)
    cols = set(df.columns)
    if plan.target is not None and plan.target not in cols:
        raise DoomValidationError(
            f"Column {plan.target!r} doesn't exist in this dataset.",
            "Pick the target from the list of columns.",
        )
    if plan.features is not None:
        missing = [f for f in plan.features if f not in cols]
        if missing:
            raise DoomValidationError(
                f"Unknown feature columns: {', '.join(missing)}.",
                "Pick features from the list of columns.",
            )
        if not plan.features:
            raise DoomValidationError(
                "No feature columns were selected.", "Select at least one input column."
            )
    if plan.task in SUPERVISED_TASKS:
        n_target = int(df[plan.target].notna().sum())
        if n_target < 10:
            raise DoomValidationError(
                f"Only {n_target} rows have a value for {plan.target!r}.",
                "A supervised model needs at least 10 labelled rows.",
            )


def engine_plan(plan: TaskPlan, profile: DatasetProfile) -> TaskPlan:
    """The plan as an engine should run it: ``features=None`` resolved from the profile.

    ``None`` means "the columns the system proposes" (KB section 6): the profile's usable
    columns minus the target, and for clustering minus label-like columns too. Engines
    don't see the profile, so without this they would decide on their own, and could use
    a column the profile excluded (constant, free text, dates, identifiers).
    Statistics plans keep ``None``: describing every column is the point there.
    """
    if plan.features is not None or plan.task == "statistics":
        return plan
    features = proposed_features(profile, plan.target, plan.task)
    if not features:
        raise DoomValidationError(
            "No column can be used as an input: they are all identifiers, free text, "
            "dates or constant.",
            "Check the column types on the Dataset page, or pick input columns by hand.",
        )
    return plan.model_copy(update={"features": features})


def _labelled_rows(df: pd.DataFrame, plan: TaskPlan) -> pd.DataFrame:
    """The rows a supervised model can learn from: those with a target value."""
    if plan.task not in SUPERVISED_TASKS or not df[plan.target].isna().any():
        return df
    return df[df[plan.target].notna()].reset_index(drop=True)


def _note_unlabelled_rows(
    result: ExperimentResult, n_dropped: int, plan: TaskPlan, profile: DatasetProfile
) -> ExperimentResult:
    """Record the rows left out, and keep the hash of the file the user uploaded."""
    rows = "1 row has" if n_dropped == 1 else f"{n_dropped:,} rows have"
    metadata = result.run_metadata
    return result.model_copy(
        update={
            "warnings": [
                f"{rows} no value for '{plan.target}' and took no part in training or testing.",
                *result.warnings,
            ],
            "run_metadata": metadata.model_copy(
                update={
                    "dataset_hash": profile.dataset_hash,
                    "preprocessing": {
                        **metadata.preprocessing,
                        "rows_without_target_left_out": n_dropped,
                    },
                }
            ),
        }
    )


def execute_plan(
    df: pd.DataFrame,
    confirmed_plan: TaskPlan,
    profile: DatasetProfile,
    engines: dict[str, Engine] | None = None,
) -> AnalysisResult:
    """Run the plan and wrap the outcome. Never raises for user-fixable problems.

    ``engines`` replaces the allow-list lookup; it exists for tests only.
    """
    plan = confirmed_plan
    base = {"task": plan.task, "profile": profile, "plan": plan}
    try:
        validate_plan(df, plan, profile)
        engine = engines[plan.task] if engines is not None else resolve_engine(plan.task)
        # The analysis keeps the plan as confirmed; the engine gets explicit columns.
        rows = _labelled_rows(df, plan)
        result = engine(rows, engine_plan(plan, profile))
        if len(rows) < len(df) and isinstance(result, ExperimentResult):
            result = _note_unlabelled_rows(result, len(df) - len(rows), plan, profile)
    except DoomValidationError as exc:
        return AnalysisResult(**base, status="error", error=exc.message, error_hint=exc.hint)
    except Exception:  # an engine bug must not crash the app
        # The details go to the server log; the page gets a plain message, no traceback.
        _log.exception("The %s engine failed", plan.task)
        return AnalysisResult(
            **base,
            status="error",
            error=f"The {plan.task} analysis failed unexpectedly.",
            error_hint="This is probably a bug in D.O.O.M., not a problem with your data. "
            "Please report it; the details are in the terminal that runs the app.",
        )

    expected = _EXPECTED[plan.task]
    if not isinstance(result, expected):
        return AnalysisResult(
            **base,
            status="error",
            error=f"The {plan.task} engine returned {type(result).__name__}, "
            f"expected {expected.__name__}.",
            error_hint="This is a bug in the engine, not in your data. Please report it.",
        )

    limitations = list(_STANDARD_LIMITATIONS.get(plan.task, []))
    warnings = [*profile.warnings, *getattr(result, "warnings", [])]
    if isinstance(result, ExperimentResult) and not result.beats_baseline():
        limitations.insert(
            0,
            "The selected model did not beat the baseline on the test set. "
            "Its predictions are no more useful than the trivial guess.",
        )
    status = (
        "warning"
        if warnings or (isinstance(result, ExperimentResult) and not result.beats_baseline())
        else "ok"
    )
    return AnalysisResult(**base, results=result, limitations=limitations, status=status)
