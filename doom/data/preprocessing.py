"""Build preprocessing pipelines for tabular datasets."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from doom.contracts import (
    DoomValidationError,
    FeatureSchema,
    PreprocessSettings,
)


def _normalize_categories(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize categorical and boolean values."""
    return data.astype("string").astype(object).where(data.notna(), np.nan)


def build_preprocessor(
    feature_schema: FeatureSchema, settings: PreprocessSettings
) -> ColumnTransformer:
    """Build an unfitted preprocessing transformer."""

    numeric = feature_schema.numeric

    categorical = feature_schema.categorical + feature_schema.boolean

    if not numeric and not categorical:
        raise DoomValidationError(
            "No usable features available.", "Select numeric or categorical features."
        )

    # Numeric preprocessing
    numeric_steps = [
        ("imputer", SimpleImputer(strategy=settings.numeric_impute, keep_empty_features=True))
    ]

    # Apply scaling only when requested
    if settings.scale:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(numeric_steps)

    # Categorical missing value imputation
    if settings.categorical_impute == "most_frequent":
        categorical_imputer = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    else:
        categorical_imputer = SimpleImputer(
            strategy="constant", fill_value="missing", keep_empty_features=True
        )

    categorical_pipeline = Pipeline(
        [
            (
                "normalize",
                FunctionTransformer(_normalize_categories, feature_names_out="one-to-one"),
            ),
            ("imputer", categorical_imputer),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    # Combine transformations
    transformers = []

    if numeric:
        transformers.append(("numeric", numeric_pipeline, numeric))

    if categorical:
        transformers.append(("categorical", categorical_pipeline, categorical))

    return ColumnTransformer(transformers=transformers, remainder="drop")
