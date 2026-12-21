"""Deterministic intent rules (KB §3.1). These run before, and without, any LLM."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from doom.contracts import DatasetProfile

Modality = Literal["statistics", "predictive", "unsupervised"]
TargetKind = Literal["classification", "regression", "ambiguous", "invalid"]

# Word stems. A question word matches a stem if it starts with it.
_STATS = (
    "describ",
    "summar",
    "distribut",
    "correlat",
    "statistic",
    "overview",
    "explor",
    "eda",
    "missing",
    "outlier",
    "relat",
    "profile",
    "spread",
    "variance",
    "average",
    "median",
)
_UNSUP = (
    "cluster",
    "group",
    "segment",
    "similar",
    "pca",
    "dimension",
    "structure",
    "unsupervised",
    "pattern",
    "natural",
)
_PREDICT = (
    "predict",
    "forecast",
    "estimat",
    "classif",
    "regress",
    "determin",
    "model",
    "infer",
    "detect",
    "identif",
    "anticipat",
)
_CLASSIF_HINT = (
    "classif",
    "class",
    "categor",
    "label",
    "whether",
    "type",
    "kind",
    "species",
    "churn",
    "fraud",
    "spam",
    "default",
    "pass",
    "fail",
    "survive",
    "yes",
    "approve",
)
_REGR_HINT = (
    "how",
    "much",
    "many",
    "amount",
    "price",
    "cost",
    "value",
    "score",
    "quantit",
    "number",
    "regress",
    "salary",
    "income",
    "revenue",
    "temperature",
    "rating",
    "age",
    "weight",
    "height",
    "sales",
    "duration",
)
_TRIGGERS = ("predict", "forecast", "estimat", "classif", "determin", "regress", "model")


def _words(text: str) -> list[str]:
    # Letters and digits of any alphabet ("çmimi", "цена"), split on "_" and punctuation.
    return re.findall(r"[^\W_]+", text.lower())


def _hits(words: list[str], stems: tuple[str, ...]) -> int:
    return sum(1 for w in words for s in stems if w.startswith(s))


def _norm(name: str) -> str:
    return " ".join(_words(name.replace("_", " ").replace("-", " ")))


@dataclass
class Intent:
    modality: Modality | None
    task_hint: Literal["classification", "regression"] | None = None
    target: str | None = None
    target_candidates: list[str] = field(default_factory=list)


def detect_modality(question: str) -> tuple[Modality | None, str | None]:
    """Return ``(modality, task_hint)`` from keywords; ``(None, None)`` if unclear."""
    w = _words(question)
    scores = {
        "statistics": _hits(w, _STATS),
        "unsupervised": _hits(w, _UNSUP),
        "predictive": _hits(w, _PREDICT),
    }
    best = max(scores.values())
    if best == 0:
        return None, None
    # Ties: prediction wins over grouping wins over describing (the more specific ask).
    for name in ("predictive", "unsupervised", "statistics"):
        if scores[name] == best:
            modality = name
            break
    hint = None
    c, r = _hits(w, _CLASSIF_HINT), _hits(w, _REGR_HINT)
    if c > r:
        hint = "classification"
    elif r > c:
        hint = "regression"
    return modality, hint  # type: ignore[return-value]


def find_target(question: str, profile: DatasetProfile) -> tuple[str | None, list[str]]:
    """Find the column the question is about.

    Returns ``(target, candidates)``: ``target`` is set only when one column is clearly
    meant; otherwise ``candidates`` lists every column mentioned.
    """
    q = f" {_norm(question)} "
    mentioned: list[tuple[int, str]] = []
    # Longest names first, so "residual sugar" is matched before "sugar".
    for col in sorted(profile.columns, key=lambda c: -len(_norm(c))):
        name = _norm(col)
        if not name:
            continue
        pos = q.find(f" {name} ")
        if pos >= 0 and not any(name in _norm(m) for _, m in mentioned):
            mentioned.append((pos, col))
    if not mentioned:
        return None, []
    mentioned.sort()
    cols = [c for _, c in mentioned]
    if len(cols) == 1:
        return cols[0], cols
    # Several columns: take the first one that follows a trigger word ("predict X ...").
    trig = [m.start() for t in _TRIGGERS for m in re.finditer(rf" {t}\w*", q)]
    if trig:
        first = min(trig)
        after = [c for p, c in mentioned if p > first]
        if after:
            return after[0], cols
    return None, cols


def target_kind(profile: DatasetProfile, target: str, hint: str | None = None) -> TargetKind:
    """Decide classification vs regression for a target column (KB §3.1)."""
    fs = profile.feature_schema
    if target not in profile.columns:
        return "invalid"
    if target in (*fs.id_like, *fs.text, *fs.excluded, *fs.datetime):
        return "invalid"
    n = profile.n_unique.get(target, 0)
    if n < 2:
        return "invalid"
    if target in fs.boolean or n == 2:
        return "classification"
    if target in fs.categorical:
        return "classification" if n <= 50 else "invalid"
    # Numeric target
    dtype = profile.dtypes.get(target, "")
    name_hint = _hits(_words(target), _CLASSIF_HINT)
    if n <= 20:
        if name_hint and hint != "regression":
            return "classification"
        if hint in ("classification", "regression"):
            return hint  # type: ignore[return-value]
        return "ambiguous" if ("int" in dtype or n <= 10) else "regression"
    return "regression"


# Whole words in a column name that mark it as a label rather than a measurement.
_LABEL_WORDS = frozenset(
    {"target", "targets", "label", "labels", "class", "classes", "y", "outcome", "cluster"}
)


def label_like_columns(profile: DatasetProfile) -> list[str]:
    """Usable columns whose name marks them as a label (``class``, ``target_y``, ...).

    Clustering should leave these out: clustering on the answer makes the groups echo
    the label instead of finding structure in the measurements.
    """
    usable = profile.feature_schema.usable_features()
    return [c for c in profile.columns if c in usable and _LABEL_WORDS & set(_words(c))]


def suggest_targets(profile: DatasetProfile, limit: int = 3) -> list[str]:
    """Plausible target columns when the question names none (for the user to pick)."""
    usable = [c for c in profile.columns if c in profile.feature_schema.usable_features()]
    # Whole words only: "year" and "yield" are not labels just because they start with "y".
    named = label_like_columns(profile)
    rest = [c for c in reversed(usable) if c not in named]  # last column is a common convention
    return (named + rest)[:limit]


def recognise(question: str, profile: DatasetProfile) -> Intent:
    modality, hint = detect_modality(question)
    target, candidates = find_target(question, profile)
    return Intent(modality, hint, target, candidates)  # type: ignore[arg-type]
