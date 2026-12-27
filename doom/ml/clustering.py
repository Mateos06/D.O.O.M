"""K-Means evaluation on standardized numeric inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy
from pydantic import BaseModel, ConfigDict
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from doom.contracts import (
    ClusteringResult,
    DatasetProfile,
    DoomValidationError,
    FeatureSchema,
    PreprocessSettings,
    RunMetadata,
    TaskPlan,
)
from doom.data import build_preprocessor, profile_dataset
from doom.ml.experiment import _package_versions

#: Above this many rows, silhouette is scored on a seeded random sample of this size.
#: The full score compares every pair of rows, so its cost grows with the square of the
#: row count: about 20 s per k at 30,000 rows, many minutes per k at the 200,000-row
#: limit, against about 1 s for 5,000 rows. On 30,000 rows in 3 clusters the sample was
#: within 0.002 of the full score.
SILHOUETTE_SAMPLE = 5_000
HIERARCHICAL_SAMPLE = 2_000


class HierarchicalClusteringResult(BaseModel):
    """Ward clustering output for the optional Python API."""

    model_config = ConfigDict(extra="forbid")
    k: int
    labels: list[int]
    row_positions: list[int]
    merges: list[tuple[int, int, float, int]]
    features_used: list[str]
    warnings: list[str]
    run_metadata: RunMetadata


def _clustering_inputs(
    df: pd.DataFrame, plan: TaskPlan
) -> tuple[pd.DataFrame, DatasetProfile, list[str]]:
    if plan.task != "unsupervised":
        raise DoomValidationError("Clustering requires an unsupervised plan.", "Select clustering.")
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DoomValidationError("There are no rows to cluster.", "Load a non-empty dataset.")
    if not df.columns.is_unique or df.columns.inferred_type != "string":
        raise DoomValidationError(
            "Clustering requires unique text column names.", "Rename headers."
        )
    if not 0 <= plan.random_state <= np.iinfo(np.uint32).max:
        raise DoomValidationError(
            "The random seed is out of range.", "Use a seed from 0 to 4294967295."
        )
    if plan.target is not None and plan.target not in df.columns:
        raise DoomValidationError("The target column does not exist.", "Check the excluded target.")
    requested = list(df.columns) if plan.features is None else plan.features
    if len(set(requested)) != len(requested) or any(name not in df.columns for name in requested):
        raise DoomValidationError(
            "The feature list is invalid.", "Choose distinct existing columns."
        )

    profile = profile_dataset(df)
    numeric = set(profile.feature_schema.numeric)
    features = [name for name in requested if name in numeric and name != plan.target]
    excluded = [name for name in requested if name not in features]
    if len(features) < 2:
        raise DoomValidationError(
            "Clustering needs at least two varying numeric features for the PCA view.",
            "Select two or more numeric columns after excluding the target and identifiers.",
        )

    inputs = df[features]
    values = inputs.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise DoomValidationError("A clustering feature contains infinity.", "Use finite values.")
    # Scaling and distances square the values. Past about 1e154 that overflows, and the
    # result is a crash or silently wrong clusters.
    with np.errstate(over="ignore"):
        squares = np.nansum(np.square(values), axis=0)
    too_large = [name for name, total in zip(features, squares, strict=True) if np.isinf(total)]
    if too_large:
        names = ", ".join(f"'{name}'" for name in too_large)
        raise DoomValidationError(
            f"Values in {names} are too large to cluster.",
            "Change the unit, for example divide the column by a constant, or leave it out.",
        )
    warnings = ["Excluded clustering columns: " + ", ".join(excluded) + "."] if excluded else []
    return inputs, profile, warnings


def run_clustering(df: pd.DataFrame, plan: TaskPlan) -> ClusteringResult:
    """Evaluate an inclusive K-Means sweep and project the same rows with PCA."""
    inputs, profile, warnings = _clustering_inputs(df, plan)
    low, high = plan.k_range
    if high >= len(df):
        raise DoomValidationError(
            "The maximum k must be smaller than the number of rows.",
            "Reduce the upper k or supply more rows so silhouette can be evaluated.",
        )
    features = list(inputs.columns)
    settings = PreprocessSettings()
    scaled = build_preprocessor(FeatureSchema(numeric=features), settings).fit_transform(inputs)
    distinct = len(np.unique(scaled, axis=0))

    sample_size = SILHOUETTE_SAMPLE if len(scaled) > SILHOUETTE_SAMPLE else None
    sample = None
    if sample_size:
        sample = np.random.RandomState(plan.random_state).permutation(len(scaled))[:sample_size]
        warnings.append(
            f"Silhouette scores use a random sample of {sample_size:,} of the {len(scaled):,} "
            "rows (the same rows for every k, seeded); K-Means itself uses all rows."
        )

    scores: dict[int, float] = {}
    inertia: dict[int, float] = {}
    best_k = low
    best_labels: np.ndarray | None = None
    for k in range(low, high + 1):
        if k > distinct:
            warnings.append(f"Skipped k={k}: only {distinct} distinct observations are available.")
            continue
        model = KMeans(n_clusters=k, n_init=10, random_state=plan.random_state).fit(scaled)
        if not 2 <= len(np.unique(model.labels_)) < len(df):
            warnings.append(f"Skipped k={k}: fitted labels do not support silhouette scoring.")
            continue
        if sample is not None and not 2 <= len(np.unique(model.labels_[sample])) < len(sample):
            warnings.append(f"Skipped k={k}: the sampled labels do not support silhouette scoring.")
            continue
        score = float(
            silhouette_score(
                scaled, model.labels_, sample_size=sample_size, random_state=plan.random_state
            )
        )
        if best_labels is None or score > scores[best_k]:
            best_k = k
            best_labels = model.labels_
        scores[k] = score
        inertia[k] = float(model.inertia_)
    if best_labels is None:
        raise DoomValidationError(
            "No cluster count in the declared range could be evaluated.",
            "Reduce k or select features with more distinct observations.",
        )

    pca = PCA(svd_solver="full")
    coordinates = pca.fit_transform(scaled)[:, :2]
    profiles = {
        int(label): {name: float(value) for name, value in means.dropna().items()}
        for label, means in inputs.groupby(best_labels).mean().iterrows()
    }
    return ClusteringResult(
        k=best_k,
        k_range=plan.k_range,
        silhouette_by_k=scores,
        inertia_by_k=inertia,
        labels=best_labels.tolist(),
        pca_projection=[(float(x), float(y)) for x, y in coordinates],
        explained_variance=pca.explained_variance_ratio_.tolist(),
        cluster_profiles=profiles,
        features_used=features,
        warnings=warnings,
        run_metadata=RunMetadata(
            dataset_hash=profile.dataset_hash,
            random_state=plan.random_state,
            model_params={
                "kmeans": {"n_init": 10, "random_state": plan.random_state},
                "silhouette": {"sample_size": sample_size},
            },
            preprocessing={
                "impute": settings.numeric_impute,
                "scaler": "standard",
                "pca_projection_dimensions": 2,
            },
            library_versions=_package_versions(),
        ),
    )


def run_hierarchical_clustering(
    df: pd.DataFrame, plan: TaskPlan, *, k: int
) -> HierarchicalClusteringResult:
    """Fit a Ward hierarchy and cut it at k within the plan's declared range."""
    inputs, profile, warnings = _clustering_inputs(df, plan)
    low, high = plan.k_range
    if not isinstance(k, int) or not low <= k <= high or k >= len(inputs):
        raise DoomValidationError(
            "The hierarchical cluster count is out of range.",
            "Choose a k in the plan's range and smaller than the number of rows.",
        )

    positions = np.arange(len(inputs))
    if len(positions) > HIERARCHICAL_SAMPLE:
        rng = np.random.default_rng(plan.random_state)
        positions = np.sort(rng.choice(positions, size=HIERARCHICAL_SAMPLE, replace=False))
        warnings.append(f"Ward clustering used a seeded sample of {len(positions):,} rows.")

    features = list(inputs.columns)
    settings = PreprocessSettings()
    preprocessor = build_preprocessor(FeatureSchema(numeric=features), settings)
    scaled = preprocessor.fit_transform(inputs.iloc[positions])
    if k > len(np.unique(scaled, axis=0)):
        raise DoomValidationError(
            "Too few distinct rows for the requested hierarchical clusters.",
            "Reduce k or choose features with more distinct observations.",
        )
    tree = linkage(scaled, method="ward")
    return HierarchicalClusteringResult(
        k=k,
        labels=cut_tree(tree, n_clusters=[k]).ravel().tolist(),
        row_positions=positions.tolist(),
        merges=[
            (int(left), int(right), float(distance), int(n)) for left, right, distance, n in tree
        ],
        features_used=features,
        warnings=warnings,
        run_metadata=RunMetadata(
            dataset_hash=profile.dataset_hash,
            random_state=plan.random_state,
            model_params={"ward": {"k": k, "sample_rows": len(positions)}},
            preprocessing={"impute": settings.numeric_impute, "scaler": "standard"},
            library_versions={**_package_versions(), "scipy": scipy.__version__},
        ),
    )
