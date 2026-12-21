"""What-if simulator: compare the model's prediction for a row before and after changes.

It always uses the real fitted pipeline (preprocessing + model). It answers "what does
the model predict if...", never "what would happen if...": predictions are not causal.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

from doom.contracts import DoomValidationError, PredictionResult

_log = logging.getLogger("doom")

CAUSAL_CAVEAT = (
    "These are the model's predictions for the inputs you chose. They show how the model "
    "responds, not what would actually happen if you changed these values."
)


def default_base_row(df: pd.DataFrame, features: list[str]) -> dict[str, Any]:
    """A typical row: median for numeric columns, most frequent value otherwise."""
    row: dict[str, Any] = {}
    for col in features:
        s = df[col].dropna()
        if s.empty:
            row[col] = None
        elif pd.api.types.is_bool_dtype(s):
            row[col] = bool(s.mode().iloc[0])
        elif pd.api.types.is_numeric_dtype(s):
            row[col] = float(s.median())
        else:
            row[col] = s.mode().iloc[0]
    return row


def _coerce(value: Any, like: Any, col: str, numeric: bool = False) -> Any:
    """Make ``value`` the same kind as the base value (numbers stay numbers).

    ``numeric`` marks a column the model was trained on as numbers, even when the base
    value is missing. A blank entry means "missing"; the pipeline imputes it.
    """
    if isinstance(like, (bool, np.bool_)) and str(value) in ("True", "False"):
        return str(value) == "True"  # a form offers the categories as text
    if isinstance(like, bool) or isinstance(value, bool):
        return value
    if isinstance(value, str) and not value.strip():
        return None
    numeric = numeric or isinstance(like, (int, float, np.number))
    if numeric and not isinstance(value, (int, float)):
        try:
            value = float(str(value).strip())
        except ValueError as exc:
            raise DoomValidationError(
                f"{col!r} must be a number, got {value!r}.", "Enter a numeric value."
            ) from exc
    if isinstance(value, float) and not math.isfinite(value):
        raise DoomValidationError(f"{col!r} must be a finite number.", "Enter a real value.")
    return value


def _probabilities(pipeline: Any, X: pd.DataFrame) -> list[dict[str, float]] | None:
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        proba = pipeline.predict_proba(X)
    except (AttributeError, NotImplementedError):
        return None
    classes = [str(c) for c in getattr(pipeline, "classes_", range(proba.shape[1]))]
    return [dict(zip(classes, map(float, p), strict=True)) for p in proba]


def _plain(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def simulate(
    fitted_pipeline: Any,
    base_row: dict[str, Any],
    changes: dict[str, Any],
    *,
    feature_names: list[str] | None = None,
    feature_ranges: dict[str, tuple[float, float]] | None = None,
    feature_categories: dict[str, list[str]] | None = None,
) -> PredictionResult:
    """Predict for ``base_row`` and for ``base_row`` updated with ``changes``."""
    if fitted_pipeline is None:
        raise DoomValidationError(
            "There is no trained model to simulate with.",
            "Run a classification or regression analysis first.",
        )
    columns = feature_names or list(base_row)
    missing = [c for c in columns if c not in base_row]
    if missing:
        raise DoomValidationError(
            f"The base row is missing {', '.join(missing)}.", "Start from a complete row."
        )
    unknown = [c for c in changes if c not in columns]
    if unknown:
        raise DoomValidationError(
            f"Unknown input(s): {', '.join(unknown)}.",
            "Only the model's input columns can be changed.",
        )

    modified = dict(base_row)
    changed: list[str] = []
    for col, value in changes.items():
        value = _coerce(value, base_row[col], col, numeric=col in (feature_ranges or {}))
        if value != base_row[col]:
            changed.append(col)
        modified[col] = value

    warnings: list[str] = []
    out_of_range: list[str] = []
    for col in columns:
        value = modified[col]
        if feature_ranges and col in feature_ranges and isinstance(value, (int, float)):
            lo, hi = feature_ranges[col]
            if not lo <= value <= hi:
                out_of_range.append(col)
                warnings.append(
                    f"{col} = {value:g} is outside the training range "
                    f"[{lo:g}, {hi:g}]; the prediction is an extrapolation."
                )
        unseen = (
            feature_categories
            and col in feature_categories
            and value is not None
            and not isinstance(value, (int, float))
            and str(value) not in feature_categories[col]
        )
        if unseen:
            out_of_range.append(col)
            warnings.append(
                f"{col} = {value!r} never appeared in training; the model treats it as unknown."
            )

    X = pd.DataFrame([base_row, modified], columns=columns)
    if feature_categories is not None:
        # A column with no categories was a number column in training. If it is blank
        # in both rows, pandas makes it a column of None objects, which the numeric
        # imputer rejects; NaN is what it expects.
        for col in columns:
            if col not in feature_categories and X[col].isna().all():
                X[col] = X[col].astype(float)
    try:
        preds = fitted_pipeline.predict(X)
    except Exception as exc:  # a bad input the pipeline can't handle
        _log.warning("What-if prediction failed: %s: %s", type(exc).__name__, exc)
        raise DoomValidationError(
            "The model couldn't make a prediction for these inputs.",
            "Check the values you entered: number columns need numbers, and a blank "
            "box counts as a missing value.",
        ) from exc
    base_pred, sim_pred = _plain(preds[0]), _plain(preds[1])
    probs = _probabilities(fitted_pipeline, X)

    difference = None
    if probs is None and isinstance(base_pred, (int, float)) and isinstance(sim_pred, (int, float)):
        difference = float(sim_pred) - float(base_pred)
    if probs is not None:
        warnings.append("Probabilities are not calibrated; treat them as relative, not exact.")

    return PredictionResult(
        base_prediction=base_pred,
        simulated_prediction=sim_pred,
        difference=difference,
        base_probabilities=probs[0] if probs else None,
        simulated_probabilities=probs[1] if probs else None,
        changed_features=changed,
        out_of_range_features=out_of_range,
        warnings=warnings,
    )
