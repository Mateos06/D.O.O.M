"""Unit tests for preprocessing pipelines."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline

from doom.contracts import (
    DoomValidationError,
    FeatureSchema,
    PreprocessSettings,
)
from doom.data import build_preprocessor


def test_preprocessor_unfitted():
    """Verify that preprocessing is initially unfitted."""

    schema = FeatureSchema(numeric=["Age"], categorical=["City"])

    preprocessor = build_preprocessor(schema, PreprocessSettings())

    assert not hasattr(preprocessor, "transformers_")


def test_numeric_imputation():
    """Verify median imputation without scaling."""

    df = pd.DataFrame({"Age": [20, np.nan, 30]})

    schema = FeatureSchema(numeric=["Age"])

    settings = PreprocessSettings(numeric_impute="median", scale=False)

    preprocessor = build_preprocessor(schema, settings)

    result = preprocessor.fit_transform(df)

    np.testing.assert_allclose(result, [[20], [25], [30]])


def test_standardization():
    """Verify that scaling produces standardized data."""

    df = pd.DataFrame({"Age": [20, 25, 30]})

    schema = FeatureSchema(numeric=["Age"])

    preprocessor = build_preprocessor(schema, PreprocessSettings(scale=True))

    result = preprocessor.fit_transform(df)

    assert np.isclose(result.mean(), 0)
    assert np.isclose(result.std(), 1)


def test_categorical_encoding():
    """Verify missing and previously unseen categories."""

    train = pd.DataFrame({"City": ["Tirana", "Shkodra", None]})

    test = pd.DataFrame({"City": ["Durres"]})

    schema = FeatureSchema(categorical=["City"])

    preprocessor = build_preprocessor(schema, PreprocessSettings())

    train_result = preprocessor.fit_transform(train)
    test_result = preprocessor.transform(test)

    assert train_result.shape == (3, 3)
    assert test_result.shape == (1, 3)

    assert test_result.sum() == 0


def test_cross_validation(wine_df):
    """Verify preprocessing inside a cross-validation pipeline."""

    X = wine_df.drop(columns=["class"])
    y = wine_df["class"]

    schema = FeatureSchema(numeric=list(X.columns))

    preprocessor = build_preprocessor(schema, PreprocessSettings())

    pipeline = Pipeline(
        [("preprocessor", preprocessor), ("model", LogisticRegression(max_iter=1000))]
    )

    scores = cross_val_score(pipeline, X, y, cv=3, scoring="accuracy")

    assert len(scores) == 3
    assert np.isfinite(scores).all()


def test_no_usable_features():
    """Reject schemas without usable features."""

    schema = FeatureSchema(id_like=["ID"], excluded=["Constant"])

    with pytest.raises(DoomValidationError):
        build_preprocessor(schema, PreprocessSettings())


def test_mean_imputation():
    """Verify mean imputation."""

    df = pd.DataFrame({"Age": [10, 20, 90, np.nan]})

    schema = FeatureSchema(numeric=["Age"])

    settings = PreprocessSettings(numeric_impute="mean", scale=False)

    preprocessor = build_preprocessor(schema, settings)

    result = preprocessor.fit_transform(df)

    np.testing.assert_allclose(result, [[10], [20], [90], [40]])


def test_most_frequent_imputation():
    """Verify most-frequent categorical imputation."""

    df = pd.DataFrame({"City": ["Tirana", "Tirana", "Shkodra", None]})

    schema = FeatureSchema(categorical=["City"])

    settings = PreprocessSettings(categorical_impute="most_frequent")

    preprocessor = build_preprocessor(schema, settings)

    result = preprocessor.fit_transform(df)

    assert result.shape == (4, 2)
    np.testing.assert_array_equal(result[0], result[3])


def test_boolean_features():
    """Verify preprocessing of boolean features."""

    df = pd.DataFrame({"Active": [True, False, None]})

    schema = FeatureSchema(boolean=["Active"])

    preprocessor = build_preprocessor(schema, PreprocessSettings())

    result = preprocessor.fit_transform(df)

    assert result.shape == (3, 3)
    assert result.sum() == 3
