"""Save an experiment as JSON and reload it later (owner: Blevis, S-05).

A saved experiment holds the confirmed plan, the analysis results and enough about the
dataset (hash, shape, columns) to refuse a different file. It never holds the fitted
model or raw rows: the model is rebuilt by re-running the plan on the same CSV, which
is deterministic because every random step is seeded from the plan.

Loading parses JSON into Pydantic models only. Nothing is unpickled, evaluated or
executed, so a saved file from someone else can at worst be rejected as invalid.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

import doom
from doom.agent.planner import PlanProposal
from doom.contracts import (
    AnalysisResult,
    ClusteringResult,
    DatasetProfile,
    DoomValidationError,
    ExperimentResult,
    StatisticsResult,
    TaskPlan,
)

#: Bump when the file layout changes in a way older code can't read.
FORMAT_VERSION = "doom-experiment/1"
#: Largest saved experiment we accept. Clustering files grow with the row count
#: (one label and one 2D point per row); 200,000 rows stay well under this.
MAX_EXPERIMENT_BYTES = 25 * 1024 * 1024


class SavedExperiment(BaseModel):
    """What goes into the experiment JSON file."""

    model_config = ConfigDict(extra="forbid")

    format: Literal["doom-experiment/1"] = FORMAT_VERSION
    app_version: str
    saved_at: datetime
    dataset_hash: str
    n_rows: int = Field(ge=0)
    n_cols: int = Field(ge=0)
    columns: list[str]
    plan: TaskPlan
    analysis: AnalysisResult

    @model_validator(mode="after")
    def _check_consistency(self) -> SavedExperiment:
        if not self.plan.confirmed:
            raise ValueError("the saved plan was never confirmed")
        if self.analysis.plan != self.plan:
            raise ValueError("the plan does not match the plan inside the analysis")
        profile = self.analysis.profile
        if (
            profile.dataset_hash != self.dataset_hash
            or profile.columns != self.columns
            or (profile.n_rows, profile.n_cols) != (self.n_rows, self.n_cols)
        ):
            raise ValueError("the dataset details do not match the saved profile")
        return self


class ReproductionCheck(BaseModel):
    """Whether a re-run gave the same headline number as the saved experiment."""

    model_config = ConfigDict(extra="forbid")

    reproduced: bool
    metric: str  # e.g. "macro_f1", "silhouette", "summary statistics"
    saved_value: float | None = None
    rerun_value: float | None = None
    difference: float | None = None  # rerun - saved
    identical_results: bool = False  # every result field equal, timestamps aside
    message: str
    notes: list[str] = Field(default_factory=list)


class RestoredExperiment(BaseModel):
    """The outcome of loading a saved experiment and re-running it."""

    model_config = ConfigDict(extra="forbid")

    saved: SavedExperiment
    analysis: AnalysisResult  # the fresh run, with a fitted pipeline for supervised tasks
    check: ReproductionCheck
    proposal: PlanProposal  # the saved plan as a draft, so a UI can show it for editing


# ---------------------------------------------------------------------------
# Save and load
# ---------------------------------------------------------------------------


def save_experiment(analysis: AnalysisResult) -> bytes:
    """Serialise a finished analysis to UTF-8 JSON. The fitted model is not included."""
    if analysis.status == "error" or analysis.results is None:
        raise DoomValidationError(
            "There is no finished analysis to save.",
            "Run the analysis successfully first, then save it.",
        )
    if not analysis.plan.confirmed:
        raise DoomValidationError(
            "This plan hasn't been confirmed, so it can't be saved.",
            "Confirm and run the plan first.",
        )
    profile = analysis.profile
    saved = SavedExperiment(
        app_version=doom.__version__,
        saved_at=datetime.now(UTC),
        dataset_hash=profile.dataset_hash,
        n_rows=profile.n_rows,
        n_cols=profile.n_cols,
        columns=list(profile.columns),
        plan=analysis.plan,
        analysis=analysis,
    )
    # Through the stdlib encoder so NaN survives the round trip (Pydantic would write null).
    payload = saved.model_dump(mode="json", round_trip=True)
    _restore_nan(payload, saved.model_dump(mode="python"))
    return json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=True).encode("utf-8")


def load_experiment(data: bytes, *, max_bytes: int = MAX_EXPERIMENT_BYTES) -> SavedExperiment:
    """Parse a saved experiment. Raises DoomValidationError for anything invalid."""
    if len(data) > max_bytes:
        raise DoomValidationError(
            f"This file is {len(data) / 1_048_576:.1f} MB; saved experiments are at most "
            f"{max_bytes / 1_048_576:.0f} MB.",
            "Choose an experiment file saved from D.O.O.M.'s Reports page.",
        )
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DoomValidationError(
            "This file isn't a saved D.O.O.M. experiment (it isn't valid JSON).",
            "Choose the .json file downloaded from the Reports page.",
        ) from exc
    if not isinstance(raw, dict):
        raise DoomValidationError(
            "This file isn't a saved D.O.O.M. experiment.",
            "Choose the .json file downloaded from the Reports page.",
        )
    fmt = raw.get("format")
    if fmt != FORMAT_VERSION:
        raise DoomValidationError(
            f"Unsupported experiment format {fmt!r}; this version reads {FORMAT_VERSION!r}.",
            "Save the experiment again with this version of D.O.O.M.",
        )
    try:
        return SavedExperiment.model_validate(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "file"
        raise DoomValidationError(
            f"This experiment file is damaged or was edited: {where}: {first['msg']}.",
            "Use an unmodified file downloaded from the Reports page.",
        ) from exc


# ---------------------------------------------------------------------------
# Re-run and compare
# ---------------------------------------------------------------------------


def rerun_experiment(
    saved: SavedExperiment, df: pd.DataFrame, profile: DatasetProfile
) -> AnalysisResult:
    """Run the saved plan again on the same dataset, giving back a fitted pipeline."""
    if profile.dataset_hash != saved.dataset_hash:
        raise DoomValidationError(
            "The loaded dataset is not the one this experiment was saved with.",
            f"Load the same CSV ({saved.n_rows} rows, {saved.n_cols} columns) on the "
            "Dataset page, then load the experiment again.",
        )
    from doom.agent.orchestrator import execute_plan  # the allow-listed path, as usual

    return execute_plan(df, saved.plan, profile)


def compare(saved: SavedExperiment, rerun: AnalysisResult) -> ReproductionCheck:
    """Compare the re-run with the saved results on the headline number."""
    old, new = saved.analysis.results, rerun.results
    if rerun.status == "error" or new is None:
        return ReproductionCheck(
            reproduced=False,
            metric="-",
            message=f"The re-run failed: {rerun.error or 'no results'}",
        )
    if type(old) is not type(new):
        return ReproductionCheck(
            reproduced=False,
            metric="-",
            message="The re-run produced a different kind of result than the saved one.",
        )

    notes: list[str] = []
    same_choice = True
    if isinstance(old, ExperimentResult) and isinstance(new, ExperimentResult):
        metric = old.metric
        before = old.holdout_metrics.get(metric)
        after = new.holdout_metrics.get(metric)
        if old.selected_model != new.selected_model:
            same_choice = False
            notes.append(f"Selected model changed: {old.selected_model} -> {new.selected_model}.")
        versions = (old.run_metadata.library_versions, new.run_metadata.library_versions)
    elif isinstance(old, ClusteringResult) and isinstance(new, ClusteringResult):
        metric = "silhouette"
        before = old.silhouette_by_k.get(old.k)
        after = new.silhouette_by_k.get(new.k)
        if old.k != new.k:
            same_choice = False
            notes.append(f"Chosen number of clusters changed: k={old.k} -> k={new.k}.")
        versions = (old.run_metadata.library_versions, new.run_metadata.library_versions)
    else:  # statistics: there is no single headline number, so compare everything
        metric = "summary statistics"
        before = after = None
        versions = ({}, {})

    if versions[0] != versions[1]:
        notes.append(
            "Library versions differ from when the experiment was saved, "
            "which can change results slightly."
        )
    identical = _comparable(old) == _comparable(new)
    if isinstance(old, StatisticsResult):
        reproduced = identical
        diff = None
    else:
        reproduced = same_choice and _same_float(before, after)
        diff = None if before is None or after is None else after - before

    if reproduced:
        shown = "" if before is None else f" ({metric} = {before:.4f})"
        message = f"Reproduced exactly{shown}."
    elif before is not None and after is not None:
        message = f"Not reproduced: {metric} was {before:.4f}, the re-run gave {after:.4f}."
    else:
        message = "Not reproduced: the re-run results differ from the saved ones."
    return ReproductionCheck(
        reproduced=reproduced,
        metric=metric,
        saved_value=before,
        rerun_value=after,
        difference=diff,
        identical_results=identical,
        message=message,
        notes=notes,
    )


def restore_experiment(
    data: bytes, df: pd.DataFrame, profile: DatasetProfile
) -> RestoredExperiment:
    """Load a saved experiment, re-run it on ``df`` and check it reproduces. One call for UIs."""
    saved = load_experiment(data)
    analysis = rerun_experiment(saved, df, profile)
    return RestoredExperiment(
        saved=saved,
        analysis=analysis,
        check=compare(saved, analysis),
        proposal=plan_as_proposal(saved.plan),
    )


def plan_as_proposal(plan: TaskPlan) -> PlanProposal:
    """A saved plan as an unconfirmed draft: editing it and running again makes a new plan."""
    return PlanProposal(
        plan=plan.model_copy(update={"confirmed": False}),
        notes=["Plan loaded from a saved experiment. Change it and run again, or keep it."],
        source=plan.source,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _same_float(a: float | None, b: float | None) -> bool:
    if a is None or b is None:
        return a is b
    return a == b or (math.isnan(a) and math.isnan(b))


def _comparable(result: Any) -> str:
    """A canonical JSON form of a result without its run timestamp (NaN kept as text)."""
    dumped = result.model_dump(mode="python")
    dumped.get("run_metadata", {}).pop("timestamp", None)
    return json.dumps(dumped, sort_keys=True, default=str, allow_nan=True)


def _restore_nan(json_obj: Any, py_obj: Any) -> None:
    """Put NaN/inf floats back where ``model_dump(mode="json")`` turned them into null."""
    if isinstance(json_obj, dict) and isinstance(py_obj, dict):
        py_by_key = {str(k): v for k, v in py_obj.items()}
        for key, value in json_obj.items():
            other = py_by_key.get(key)
            if value is None and isinstance(other, float) and not math.isfinite(other):
                json_obj[key] = other
            else:
                _restore_nan(value, other)
    elif isinstance(json_obj, list) and isinstance(py_obj, list | tuple):
        for i, (value, other) in enumerate(zip(json_obj, py_obj, strict=False)):
            if value is None and isinstance(other, float) and not math.isfinite(other):
                json_obj[i] = other
            else:
                _restore_nan(value, other)
