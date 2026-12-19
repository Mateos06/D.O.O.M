"""Shared fixtures. Small, in-memory, offline.

``make_profile`` is a test stand-in for Reina's ``profile_dataset`` (D-02). It is only
good enough for Part 3's tests; do not use it in app code.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_wine
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from doom.contracts import (
    DatasetProfile,
    ExperimentResult,
    FeatureSchema,
    ModelScore,
    RunMetadata,
)


def make_profile(df: pd.DataFrame, **schema_overrides: list[str]) -> DatasetProfile:
    special = {c for cols in schema_overrides.values() for c in cols}
    numeric = [
        c
        for c in df.columns
        if c not in special
        and pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]
    boolean = [c for c in df.columns if c not in special and pd.api.types.is_bool_dtype(df[c])]
    categorical = [c for c in df.columns if c not in special and c not in numeric + boolean]
    schema = FeatureSchema(
        numeric=numeric, categorical=categorical, boolean=boolean, **schema_overrides
    )
    digest = hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()[:16]
    return DatasetProfile(
        n_rows=len(df),
        n_cols=df.shape[1],
        columns=list(df.columns),
        dtypes={c: str(t) for c, t in df.dtypes.items()},
        missing={c: int(v) for c, v in df.isna().sum().items()},
        n_unique={c: int(df[c].nunique()) for c in df.columns},
        duplicates=int(df.duplicated().sum()),
        feature_schema=schema,
        dataset_hash=digest,
    )


@pytest.fixture(scope="session")
def wine_df() -> pd.DataFrame:
    data = load_wine(as_frame=True)
    df = data.frame.rename(columns={"target": "class"})
    return df


@pytest.fixture(scope="session")
def wine_profile(wine_df) -> DatasetProfile:
    return make_profile(wine_df)


@pytest.fixture(scope="session")
def quality_profile() -> DatasetProfile:
    """Columns like UCI White Wine Quality (values synthetic)."""
    rng = np.random.default_rng(0)
    n = 300
    df = pd.DataFrame(
        {
            "fixed_acidity": rng.normal(6.8, 0.8, n),
            "residual_sugar": rng.gamma(2, 3, n),
            "density": rng.normal(0.994, 0.003, n),
            "alcohol": rng.normal(10.5, 1.2, n),
            "quality": rng.integers(3, 10, n),
        }
    )
    return make_profile(df)


@pytest.fixture(scope="session")
def customers_df() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 200
    return pd.DataFrame(
        {
            "customer_id": [f"C{i:04d}" for i in range(n)],
            "age": rng.integers(18, 80, n),
            "income": rng.normal(40_000, 12_000, n).round(2),
            "plan": rng.choice(["basic", "plus", "pro"], n),
            "signup_date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
            "monthly_spend": rng.gamma(3, 20, n).round(2),
            "churned": rng.choice([True, False], n),
        }
    )


@pytest.fixture(scope="session")
def customers_profile(customers_df) -> DatasetProfile:
    return make_profile(customers_df, id_like=["customer_id"], datetime=["signup_date"])


@pytest.fixture(scope="session")
def wine_classifier(wine_df):
    X, y = wine_df.drop(columns="class"), wine_df["class"]
    pipe = Pipeline(
        [("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1000))]
    ).fit(X, y)
    return pipe, X


@pytest.fixture(scope="session")
def spend_regressor(customers_df):
    feats = ["age", "income", "plan"]
    X, y = customers_df[feats], customers_df["monthly_spend"]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), ["age", "income"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["plan"]),
        ]
    )
    pipe = Pipeline([("pre", pre), ("model", LinearRegression())]).fit(X, y)
    return pipe, X


def make_experiment(task: str = "classification", beats: bool = True, **kw) -> ExperimentResult:
    """A hand-made ExperimentResult (stand-in for Mateos's engine output)."""
    if task == "classification":
        metric, ours, base = "macro_f1", (0.95 if beats else 0.15), 0.187
        board = [
            ModelScore(name="logistic_regression", cv_mean=0.96, cv_std=0.02),
            ModelScore(name="decision_tree", cv_mean=0.90, cv_std=0.04),
            ModelScore(name="dummy_most_frequent", cv_mean=0.19, cv_std=0.01, is_baseline=True),
        ]
        selected, holdout = "logistic_regression", {"macro_f1": ours, "accuracy": 0.94}
        baseline = {"macro_f1": base, "accuracy": 0.389}
    else:
        metric, ours, base = "mae", (0.55 if beats else 0.80), 0.675
        board = [
            ModelScore(name="linear_regression", cv_mean=0.58, cv_std=0.02),
            ModelScore(name="dummy_mean", cv_mean=0.68, cv_std=0.01, is_baseline=True),
        ]
        selected, holdout = "linear_regression", {"mae": ours, "rmse": 0.75, "r2": 0.28}
        baseline = {"mae": base, "rmse": 0.881, "r2": 0.0}
    defaults = dict(
        task=task,
        metric=metric,
        leaderboard=board,
        selected_model=selected,
        holdout_metrics=holdout,
        baseline_holdout_metrics=baseline,
        feature_importance={"proline": 0.8, "flavanoids": -0.6, "hue": 0.2},
        importance_kind="coefficient",
        run_metadata=RunMetadata(
            dataset_hash="abc123",
            random_state=42,
            test_size=0.2,
            cv_folds=5,
            library_versions={"scikit-learn": "1.10.0"},
        ),
    )
    defaults.update(kw)
    return ExperimentResult(**defaults)
