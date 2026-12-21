"""Shared contracts between the three D.O.O.M. engines.

STATUS: agreed by all three members on 19 December 2026 (issue X-01). Any change to
this file needs agreement from all three again (see AGENTS.md).

Function signatures each part implements against these models:

    # Part 1 (data)
    doom.data.load_csv(file, *, max_bytes: int) -> pd.DataFrame
    doom.data.profile_dataset(df) -> DatasetProfile
    doom.data.build_preprocessor(feature_schema, settings) -> ColumnTransformer   # unfitted
    doom.data.run_statistics(df, plan) -> StatisticsResult

    # Part 2 (ML)
    doom.ml.run_experiment(df, plan) -> ExperimentResult        # classification / regression
    doom.ml.run_clustering(df, plan) -> ClusteringResult        # unsupervised

    # Part 3 (agent and decision)
    doom.agent.planner.interpret_question(question, profile, llm=None) -> PlanProposal
    doom.agent.orchestrator.execute_plan(df, confirmed_plan, profile) -> AnalysisResult
    doom.decision.simulator.simulate(fitted_pipeline, base_row, changes, ...) -> PredictionResult
    doom.reporting.generator.generate_report(analysis, fmt="html", ...) -> bytes

Nothing in ``doom/`` imports Streamlit.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

TaskType = Literal["statistics", "classification", "regression", "unsupervised"]
SUPERVISED_TASKS: tuple[str, ...] = ("classification", "regression")

#: Candidate models per task. The ML engine always adds the Dummy baseline itself.
MODELS: dict[str, tuple[str, ...]] = {
    "classification": ("logistic_regression", "decision_tree"),
    "regression": ("linear_regression", "decision_tree"),
}
BASELINES: dict[str, str] = {
    "classification": "dummy_most_frequent",
    "regression": "dummy_mean",
}
#: Allowed primary metrics per task. The first one is the default.
METRICS: dict[str, tuple[str, ...]] = {
    "classification": ("macro_f1", "accuracy", "macro_precision", "macro_recall"),
    "regression": ("mae", "rmse", "r2"),
    "unsupervised": ("silhouette",),
}
#: Metrics where a lower value is better.
LOWER_IS_BETTER: frozenset[str] = frozenset({"mae", "rmse"})


class DoomValidationError(Exception):
    """A problem the user can fix. Pages show ``message`` and ``hint``, never a traceback."""

    def __init__(self, message: str, hint: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def __str__(self) -> str:
        return f"{self.message} ({self.hint})" if self.hint else self.message


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------------------------------------------------------------------------
# Part 1 outputs
# ---------------------------------------------------------------------------


class FeatureSchema(_Model):
    """How each column will be treated. A column appears in exactly one list."""

    numeric: list[str] = Field(default_factory=list)
    categorical: list[str] = Field(default_factory=list)
    boolean: list[str] = Field(default_factory=list)
    datetime: list[str] = Field(default_factory=list)
    id_like: list[str] = Field(default_factory=list)
    text: list[str] = Field(default_factory=list)
    excluded: list[str] = Field(default_factory=list)  # constant, all-missing, ...

    def usable_features(self) -> list[str]:
        """Columns a model may use as inputs (before removing the target)."""
        return [*self.numeric, *self.categorical, *self.boolean]


class DatasetProfile(_Model):
    n_rows: int
    n_cols: int
    columns: list[str]
    dtypes: dict[str, str]
    missing: dict[str, int]
    n_unique: dict[str, int]
    duplicates: int = 0
    feature_schema: FeatureSchema
    dataset_hash: str
    warnings: list[str] = Field(default_factory=list)


class PreprocessSettings(_Model):
    numeric_impute: Literal["median", "mean"] = "median"
    categorical_impute: Literal["most_frequent", "missing"] = "missing"
    scale: bool = True


class StatisticsResult(_Model):
    """Output of the statistical-analysis modality (Part 1)."""

    summary: dict[str, dict[str, float]] = Field(default_factory=dict)  # column -> stat -> value
    correlations: dict[str, dict[str, float]] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# The task plan (Part 3 produces it, Parts 1 and 2 consume it)
# ---------------------------------------------------------------------------


class TaskPlan(_Model):
    task: TaskType
    target: str | None = None
    features: list[str] | None = None  # None: all usable features except target and IDs
    models: list[str] = Field(default_factory=list)
    metric: str | None = None
    test_size: float = Field(0.2, ge=0.1, le=0.5)
    cv_folds: int = Field(5, ge=2, le=10)
    random_state: int = 42
    k_range: tuple[int, int] = (2, 8)
    confirmed: bool = False
    question: str | None = None
    source: Literal["rules", "llm", "manual"] = "manual"

    @model_validator(mode="after")
    def _check_consistency(self) -> TaskPlan:
        if self.task in SUPERVISED_TASKS:
            if not self.target:
                raise ValueError(f"A {self.task} plan needs a target column.")
            allowed = MODELS[self.task]
            if not self.models:
                self.models = list(allowed)
            bad = [m for m in self.models if m not in allowed]
            if bad:
                raise ValueError(f"Models {bad} are not available for {self.task}: {allowed}.")
        elif self.models:
            raise ValueError(f"A {self.task} plan takes no models.")
        if self.task in METRICS:
            if self.metric is None:
                self.metric = METRICS[self.task][0]
            elif self.metric not in METRICS[self.task]:
                raise ValueError(f"Metric {self.metric!r} does not fit {self.task}.")
        elif self.metric is not None:
            raise ValueError(f"A {self.task} plan takes no metric.")
        if self.task == "unsupervised":
            lo, hi = self.k_range
            if not 2 <= lo <= hi <= 10:
                raise ValueError("k_range must satisfy 2 <= low <= high <= 10.")
        if self.features is not None and self.target and self.target in self.features:
            raise ValueError("The target cannot also be a feature.")
        return self


# ---------------------------------------------------------------------------
# Part 2 outputs
# ---------------------------------------------------------------------------


class RunMetadata(_Model):
    dataset_hash: str
    random_state: int
    test_size: float | None = None
    cv_folds: int | None = None
    model_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    library_versions: dict[str, str] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ModelScore(_Model):
    name: str
    cv_mean: float
    cv_std: float
    is_baseline: bool = False


class ExperimentResult(_Model):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    task: Literal["classification", "regression"]
    metric: str
    leaderboard: list[ModelScore]  # sorted best first, baseline included
    selected_model: str
    holdout_metrics: dict[str, float]  # selected model on the untouched test set
    baseline_holdout_metrics: dict[str, float]
    feature_importance: dict[str, float] | None = None
    importance_kind: Literal["coefficient", "impurity", "permutation"] | None = None
    classes: list[str] | None = None
    feature_names: list[str] = Field(default_factory=list)  # raw input columns, in order
    feature_ranges: dict[str, tuple[float, float]] = Field(default_factory=dict)  # train min/max
    feature_categories: dict[str, list[str]] = Field(default_factory=dict)  # train categories
    chart_data: dict[str, Any] = Field(default_factory=dict)
    fitted_pipeline: Any = Field(default=None, exclude=True)
    warnings: list[str] = Field(default_factory=list)
    run_metadata: RunMetadata

    @property
    def baseline(self) -> ModelScore | None:
        return next((s for s in self.leaderboard if s.is_baseline), None)

    def beats_baseline(self) -> bool:
        """True if the selected model beats the baseline on the holdout primary metric."""
        ours = self.holdout_metrics.get(self.metric)
        base = self.baseline_holdout_metrics.get(self.metric)
        if ours is None or base is None:
            return False
        return ours < base if self.metric in LOWER_IS_BETTER else ours > base


class ClusteringResult(_Model):
    k: int
    k_range: tuple[int, int]
    silhouette_by_k: dict[int, float]
    inertia_by_k: dict[int, float]
    labels: list[int]
    pca_projection: list[tuple[float, float]]
    explained_variance: list[float]
    cluster_profiles: dict[int, dict[str, float]]  # cluster -> feature -> mean (original units)
    features_used: list[str]
    warnings: list[str] = Field(default_factory=list)
    run_metadata: RunMetadata


# ---------------------------------------------------------------------------
# Part 3 outputs
# ---------------------------------------------------------------------------


class AnalysisResult(_Model):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    task: TaskType
    profile: DatasetProfile
    plan: TaskPlan
    results: StatisticsResult | ExperimentResult | ClusteringResult | None = None
    limitations: list[str] = Field(default_factory=list)
    status: Literal["ok", "warning", "error"] = "ok"
    error: str | None = None
    error_hint: str | None = None


class PredictionResult(_Model):
    base_prediction: Any
    simulated_prediction: Any
    difference: float | None = None  # regression only: simulated - base
    base_probabilities: dict[str, float] | None = None
    simulated_probabilities: dict[str, float] | None = None
    changed_features: list[str] = Field(default_factory=list)
    out_of_range_features: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
