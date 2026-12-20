"""Dataset profiling and feature type detection."""

import hashlib
import re

import pandas as pd

from doom.contracts import DatasetProfile, DoomValidationError, FeatureSchema
from doom.data.validator import validate_column_names


def _detect_feature_type(
    series: pd.Series,
    name: str,
    n_unique: int,
) -> str:
    """Identify the role of a dataset column."""

    normalized = re.sub(r"[^a-z0-9]+", "_", name.lower())

    # Detect ID-like columns
    if (
        normalized == "id"
        or normalized.endswith("_id")
        or normalized.startswith("id_")
        or normalized in ("uuid", "identifier")
    ):
        return "id_like"

    # Detect boolean columns
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    # Detect datetime columns
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    # Detect numeric columns
    if pd.api.types.is_numeric_dtype(series):
        return "numeric"

    # Detect ISO-formatted dates
    values = series.dropna().astype(str)

    if (
        values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
        and pd.to_datetime(
            values,
            format="ISO8601",
            errors="coerce",
        )
        .notna()
        .all()
    ):
        return "datetime"

    # Detect high-cardinality text columns
    unique_ratio = n_unique / series.count()

    if n_unique >= 20 and unique_ratio >= 0.5:
        return "text"

    return "categorical"


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Generate a structured profile of the dataset."""

    if df.empty:
        raise DoomValidationError(
            "The dataset is empty.",
            "Upload a dataset containing data.",
        )

    columns = [str(column) for column in df.columns]

    # Validate column names using the shared validator
    validate_column_names(columns)

    schema = FeatureSchema()
    warnings = []

    # Collect column metadata
    dtypes = {}
    missing = {}
    n_unique = {}

    for column, name in zip(df.columns, columns, strict=True):
        series = df[column]

        dtypes[name] = str(series.dtype)
        missing[name] = int(series.isna().sum())
        n_unique[name] = int(series.nunique())

        # Exclude constant and entirely missing columns
        if n_unique[name] <= 1:
            schema.excluded.append(name)

            warnings.append(f"Column '{name}' is constant or all missing.")

            continue

        # Assign the column to the correct feature group
        feature_type = _detect_feature_type(
            series,
            name,
            n_unique[name],
        )

        getattr(schema, feature_type).append(name)

        if feature_type == "id_like":
            warnings.append(f"Column '{name}' looks like an identifier.")

        elif feature_type == "text":
            warnings.append(f"Column '{name}' has high cardinality.")

    # Count duplicate rows
    duplicates = int(df.duplicated().sum())

    if duplicates:
        warnings.append(f"The dataset contains {duplicates} duplicate rows.")

    # Generate a reproducible dataset hash
    digest = hashlib.sha256()

    digest.update(repr(list(zip(columns, dtypes.values(), strict=True))).encode("utf-8"))

    digest.update(
        pd.util.hash_pandas_object(
            df,
            index=True,
        ).values.tobytes()
    )

    dataset_hash = digest.hexdigest()

    # Return the shared Pydantic model
    return DatasetProfile(
        n_rows=df.shape[0],
        n_cols=df.shape[1],
        columns=columns,
        dtypes=dtypes,
        missing=missing,
        n_unique=n_unique,
        duplicates=duplicates,
        feature_schema=schema,
        dataset_hash=dataset_hash,
        warnings=warnings,
    )
