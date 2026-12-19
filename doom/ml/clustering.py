"""K-Means evaluation on standardized numeric inputs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from doom.contracts import ClusteringResult, DoomValidationError, RunMetadata, TaskPlan
from doom.ml.experiment import _dataset_hash, _is_id_like, _package_versions


def run_clustering(df: pd.DataFrame, plan: TaskPlan) -> ClusteringResult:
    """Evaluate an inclusive K-Means sweep and project the same rows with PCA."""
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
    low, high = plan.k_range
    if high >= len(df):
        raise DoomValidationError(
            "The maximum k must be smaller than the number of rows.",
            "Reduce the upper k or supply more rows so silhouette can be evaluated.",
        )
    if plan.target is not None and plan.target not in df.columns:
        raise DoomValidationError("The target column does not exist.", "Check the excluded target.")
    requested = list(df.columns) if plan.features is None else plan.features
    if len(set(requested)) != len(requested) or any(name not in df.columns for name in requested):
        raise DoomValidationError(
            "The feature list is invalid.", "Choose distinct existing columns."
        )

    features = []
    excluded = []
    for name in requested:
        series = df[name]
        if (
            name == plan.target
            or _is_id_like(name)
            or not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
            or series.nunique(dropna=True) < 2
        ):
            excluded.append(name)
        else:
            features.append(name)
    if len(features) < 2:
        raise DoomValidationError(
            "Clustering needs at least two varying numeric features for the PCA view.",
            "Select two or more numeric columns after excluding the target and identifiers.",
        )

    inputs = df[features]
    if np.isinf(inputs.to_numpy(dtype=float)).any():
        raise DoomValidationError("A clustering feature contains infinity.", "Use finite values.")
    scaled = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(inputs))
    distinct = len(np.unique(scaled, axis=0))
    warnings = []
    if excluded:
        warnings.append("Excluded clustering columns: " + ", ".join(excluded) + ".")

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
        score = float(silhouette_score(scaled, model.labels_))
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
            dataset_hash=_dataset_hash(df),
            random_state=plan.random_state,
            model_params={"kmeans": {"n_init": 10, "random_state": plan.random_state}},
            preprocessing={
                "impute": "median",
                "scaler": "standard",
                "pca_projection_dimensions": 2,
            },
            library_versions=_package_versions(),
        ),
    )
