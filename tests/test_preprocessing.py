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
from doom.data import build_preprocessor, prepare_preprocessing_configuration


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


def test_preprocessing_page(wine_df):
    """Verify feature selection and preprocessing configuration."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from doom.data import profile_dataset

    profile = profile_dataset(wine_df)

    app_path = Path(__file__).resolve().parents[1] / "app.py"

    app = AppTest.from_file(app_path, default_timeout=30)

    app.session_state["df"] = wine_df
    app.session_state["profile"] = profile

    app.run()
    app.switch_page("app_pages/03_preprocessing.py").run()

    assert not app.exception

    feature_key = f"feature_{profile.dataset_hash}_numeric_0"

    app.checkbox(key=feature_key).uncheck()

    submit = next(button for button in app.button if button.label == "Validate configuration")

    submit.click().run()

    assert not app.exception

    draft = app.session_state["doom_preprocessing_draft"]

    removed_feature = profile.feature_schema.numeric[0]

    assert removed_feature not in draft["schema"].numeric

    # Select the removed feature again
    app.checkbox(key=feature_key).check()

    submit = next(button for button in app.button if button.label == "Validate configuration")

    submit.click().run()

    assert not app.exception

    draft = app.session_state["doom_preprocessing_draft"]

    assert removed_feature in draft["schema"].numeric


def test_prepare_preprocessing_configuration(monkeypatch):
    """Select features without modifying the source schema or fitting a transformer."""
    from doom.data import preprocessing

    schema = FeatureSchema(
        numeric=["Age", "Salary"],
        categorical=["City"],
        boolean=["Active"],
        id_like=["ID"],
        excluded=["Constant"],
    )
    settings = PreprocessSettings(numeric_impute="mean", scale=False)
    transformers = []
    original_builder = preprocessing.build_preprocessor

    def record_builder(selected_schema, selected_settings):
        assert selected_settings == settings
        transformer = original_builder(selected_schema, selected_settings)
        transformers.append(transformer)
        return transformer

    monkeypatch.setattr(preprocessing, "build_preprocessor", record_builder)

    selected = prepare_preprocessing_configuration(
        schema,
        ["Age", "Active"],
        settings,
    )

    assert selected.numeric == ["Age"]
    assert selected.categorical == []
    assert selected.boolean == ["Active"]
    assert selected.id_like == ["ID"]
    assert selected.excluded == ["Constant", "Salary", "City"]
    assert schema.numeric == ["Age", "Salary"]
    assert schema.categorical == ["City"]
    assert schema.excluded == ["Constant"]
    assert len(transformers) == 1
    assert not hasattr(transformers[0], "transformers_")


@pytest.mark.parametrize(
    "features",
    [
        pytest.param([], id="empty"),
        pytest.param(["Unknown"], id="unknown"),
        pytest.param(["ID"], id="identifier"),
        pytest.param(["Age", "Age"], id="duplicate"),
    ],
)
def test_invalid_preprocessing_configuration(features):
    """Reject empty, unknown, excluded and duplicate feature selections."""
    schema = FeatureSchema(numeric=["Age"], id_like=["ID"])

    with pytest.raises(DoomValidationError) as error:
        prepare_preprocessing_configuration(
            schema,
            features,
            PreprocessSettings(),
        )

    assert error.value.message
    assert error.value.hint
