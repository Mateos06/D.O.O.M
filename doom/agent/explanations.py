"""Plain-language explanations built only from real result numbers.

Templates write every sentence. An LLM may optionally reword them, but its text is
kept only if it contains exactly the same numbers; otherwise the template text is used.
"""

from __future__ import annotations

import re

from doom.agent.llm import LLMClient, LLMError
from doom.contracts import (
    BASELINES,
    LOWER_IS_BETTER,
    AnalysisResult,
    ClusteringResult,
    ExperimentResult,
    StatisticsResult,
)

METRIC_NAMES = {
    "macro_f1": "macro-F1",
    "accuracy": "accuracy",
    "macro_precision": "macro precision",
    "macro_recall": "macro recall",
    "mae": "mean absolute error (MAE)",
    "rmse": "root mean squared error (RMSE)",
    "r2": "R²",
    "silhouette": "silhouette score",
}
MODEL_NAMES = {
    "logistic_regression": "Logistic Regression",
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree",
    "dummy_most_frequent": "the baseline (always predicts the most common class)",
    "dummy_mean": "the baseline (always predicts the training mean)",
}
IMPORTANCE_CAVEAT = {
    "coefficient": "Coefficients compare features on a standardised scale; one-hot encoded "
    "categories split a feature's effect across several columns.",
    "impurity": "Tree-based importance tends to favour continuous and many-valued features.",
    "permutation": "Permutation importance is the average drop in the primary score when a "
    "feature is shuffled, measured on cross-validation folds of the training data. Around zero "
    "or below means the model didn't rely on that feature.",
}
_MAGNITUDE_NOTE = (
    "With more than two classes, each value is the average size of the feature's "
    "coefficients across the classes, so it shows strength, not direction."
)
_IMPORTANCE_AXIS = {
    "coefficient": "Coefficient",
    "impurity": "Impurity-based importance",
    "permutation": "Decrease in score",
}


def importance_is_magnitude(r: ExperimentResult) -> bool:
    """True when coefficient importances are unsigned magnitudes (three or more classes)."""
    return (
        r.importance_kind == "coefficient"
        and r.task == "classification"
        and len(r.classes or []) > 2
    )


def importance_label(r: ExperimentResult) -> str:
    """Short name for the importance values, for chart axes and headings."""
    if importance_is_magnitude(r):
        return "Mean absolute coefficient"
    return _IMPORTANCE_AXIS.get(r.importance_kind or "", "Importance")


def importance_caveat(r: ExperimentResult) -> str:
    """What the importance values can and can't tell you."""
    caveat = IMPORTANCE_CAVEAT.get(r.importance_kind or "", "")
    if importance_is_magnitude(r):
        caveat = f"{caveat} {_MAGNITUDE_NOTE}"
    return caveat.strip()


def ranked_importance(r: ExperimentResult) -> list[tuple[str, float]]:
    """Features from most to least important.

    Coefficients rank by size, whatever their sign. A permutation score below zero is
    noise (shuffling the feature happened to help), so it ranks last, not by its size.
    """
    size = float if r.importance_kind == "permutation" else abs
    return sorted(
        (r.feature_importance or {}).items(), key=lambda item: size(item[1]), reverse=True
    )


def metric_name(m: str) -> str:
    return METRIC_NAMES.get(m, m)


#: Metrics whose spoken name starts with a vowel sound ("an accuracy", "an R²").
_AN_METRICS = frozenset({"accuracy", "r2"})


def metric_with_article(m: str) -> str:
    return f"{'an' if m in _AN_METRICS else 'a'} {metric_name(m)}"


def model_name(m: str) -> str:
    return MODEL_NAMES.get(m, m.replace("_", " ").title())


def fmt(value: float, metric: str | None = None) -> str:
    if metric == "accuracy":
        return f"{value:.1%}"
    return f"{value:.3f}"


def _experiment(r: ExperimentResult) -> list[str]:
    m = r.metric
    ours = r.holdout_metrics.get(m)
    base = r.baseline_holdout_metrics.get(m)
    out: list[str] = []
    if ours is not None and base is not None:
        better = "Lower is better" if m in LOWER_IS_BETTER else "Higher is better"
        if r.beats_baseline():
            out.append(
                f"{model_name(r.selected_model)} was selected by cross-validation. On the "
                f"held-out test set it scored {metric_with_article(m)} of {fmt(ours, m)}, against "
                f"{fmt(base, m)} for {model_name(BASELINES[r.task])}. {better}."
            )
        else:
            out.append(
                f"No model beat the baseline. {model_name(r.selected_model)} scored "
                f"{fmt(ours, m)} on the test set, and the baseline scored {fmt(base, m)} "
                f"({better.lower()}). The features may not carry enough signal for this target."
            )
    ranked = [s for s in r.leaderboard if not s.is_baseline]
    if len(ranked) > 1:
        parts = ", ".join(
            f"{model_name(s.name)} {fmt(s.cv_mean, m)} ± {fmt(s.cv_std, m)}" for s in ranked
        )
        out.append(f"Cross-validation {metric_name(m)} on the training data: {parts}.")
    # Only features that count: not a zero, nor a permutation score below zero.
    used = [
        (name, value)
        for name, value in ranked_importance(r)
        if (value > 0 if r.importance_kind == "permutation" else value != 0)
    ]
    if r.feature_importance and not used:
        out.append("No single feature stands out: the model doesn't clearly rely on any of them.")
    elif used:
        top = used[:3]
        signed = r.importance_kind == "coefficient" and not importance_is_magnitude(r)
        names = ", ".join(f"{k} ({v:+.3f})" if signed else f"{k} ({v:.3f})" for k, v in top)
        caveat = importance_caveat(r)
        out.append(f"The features the model relies on most are {names}. {caveat}".strip())
    return out


def _clustering(r: ClusteringResult) -> list[str]:
    lo, hi = r.k_range
    sil = r.silhouette_by_k.get(r.k)
    out = [
        f"K-Means was tried with {lo} to {hi} clusters on {len(r.features_used)} "
        f"features. {r.k} clusters gave the best silhouette score"
        + (f" ({sil:.3f})." if sil is not None else ".")
    ]
    sizes = {c: r.labels.count(c) for c in sorted(set(r.labels))}
    out.append("Cluster sizes: " + ", ".join(f"cluster {c}: {n:,}" for c, n in sizes.items()) + ".")
    if sil is not None and sil < 0.25:
        out.append(
            "A silhouette below 0.25 means the groups overlap a lot; treat them as "
            "a rough segmentation, not clear-cut types."
        )
    return out


def _statistics(r: StatisticsResult, a: AnalysisResult) -> list[str]:
    p = a.profile
    total_missing = sum(p.missing.values())
    out = [
        f"The dataset has {p.n_rows:,} rows and {p.n_cols} columns, with "
        f"{total_missing:,} missing values and {p.duplicates:,} duplicate rows."
    ]
    pairs = []
    for a_col, row in r.correlations.items():
        for b_col, v in row.items():
            if a_col < b_col:
                pairs.append((abs(v), v, a_col, b_col))
    pairs.sort(reverse=True)
    if pairs:
        _, v, a_col, b_col = pairs[0]
        out.append(f"The strongest correlation is between {a_col} and {b_col} ({v:+.2f}).")
    return out


def explain(analysis: AnalysisResult) -> list[str]:
    """Paragraphs describing the result, from templates only."""
    if analysis.status == "error":
        return [f"The analysis could not run: {analysis.error}"]
    r = analysis.results
    if isinstance(r, ExperimentResult):
        return _experiment(r)
    if isinstance(r, ClusteringResult):
        return _clustering(r)
    if isinstance(r, StatisticsResult):
        return _statistics(r, analysis)
    return []


_NUM = re.compile(r"[-+]?\d[\d,]*\.?\d*%?")


def numbers_in(text: str) -> list[str]:
    return sorted(n.replace(",", "").rstrip(".") for n in _NUM.findall(text))


def polish(paragraphs: list[str], llm: LLMClient | None) -> list[str]:
    """Optionally reword ``paragraphs`` with an LLM. Keeps the originals unless every
    number survives unchanged."""
    if llm is None or not paragraphs:
        return paragraphs
    schema = {
        "type": "object",
        "properties": {"paragraphs": {"type": "array", "items": {"type": "string"}}},
        "required": ["paragraphs"],
        "additionalProperties": False,
    }
    system = (
        "Rewrite each paragraph in plain, friendly English for a non-expert. Keep every "
        "number exactly as written. Add no new facts or numbers. Return the same number "
        "of paragraphs."
    )
    try:
        out = llm.complete_json(system, "\n\n".join(paragraphs), schema).get("paragraphs")
    except LLMError:
        return paragraphs
    if not isinstance(out, list) or len(out) != len(paragraphs):
        return paragraphs
    if not all(
        isinstance(t, str) and numbers_in(t) == numbers_in(o)
        for t, o in zip(out, paragraphs, strict=True)
    ):
        return paragraphs
    return out
