"""Dataset profiling and feature type detection."""

import hashlib
import re

import pandas as pd

from doom.contracts import DatasetProfile, DoomValidationError, FeatureSchema
from doom.data.validator import validate_column_names


def is_iso_date_text(series: pd.Series) -> bool:
    """True if every non-missing value is text holding an ISO date such as ``2024-05-01``."""
    values = series.dropna().astype(str)
    return bool(
        not values.empty
        and values.str.fullmatch(r"\d{4}-\d{2}-\d{2}").all()
        and pd.to_datetime(values, format="ISO8601", errors="coerce").notna().all()
    )


def _normalized(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower())


#: A whole-number column with fewer rows than this is never called a row counter.
_MIN_COUNTER_ROWS = 20


def _row_counter_reason(series: pd.Series, name: str) -> str | None:
    """Why ``series`` looks like whole numbers that only number the rows, or None.

    Either every value from 0 (or 1) up to the row count, each once and in any order (an
    index saved with the CSV, a record number), or unique whole numbers in a column pandas
    named "Unnamed: N" (an index saved after rows were filtered). A model would learn the
    row order from such a column, not anything about the rows.
    """
    if not pd.api.types.is_integer_dtype(series) or pd.api.types.is_bool_dtype(series):
        return None
    if series.isna().any() or not series.is_unique:
        return None
    if re.fullmatch(r"_?unnamed_\d+", _normalized(name)):
        return "a row index saved with the file: unique whole numbers in a column with no header"
    n = len(series)
    low, high = int(series.min()), int(series.max())
    if n >= _MIN_COUNTER_ROWS and low in (0, 1) and high - low + 1 == n:
        return f"a row number: each whole number from {low:,} to {high:,} appears once"
    return None


def _detect_feature_type(
    series: pd.Series,
    name: str,
    n_unique: int,
) -> str:
    """Identify the role of a dataset column."""

    normalized = _normalized(name)

    # Detect ID-like columns, by name or because they only number the rows
    if (
        normalized == "id"
        or normalized.endswith("_id")
        or normalized.startswith("id_")
        or normalized in ("uuid", "identifier")
        or _row_counter_reason(series, name)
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
    if is_iso_date_text(series):
        return "datetime"

    # Detect high-cardinality text columns
    unique_ratio = n_unique / series.count()

    if n_unique >= 20 and unique_ratio >= 0.5:
        return "text"

    return "categorical"


def dataset_hash(df: pd.DataFrame) -> str:
    """SHA-256 of the column names, dtypes and every value (index included).

    The one dataset fingerprint: profiles, experiments and saved experiments all use it.
    """
    digest = hashlib.sha256()
    columns = [str(column) for column in df.columns]
    dtypes = [str(dtype) for dtype in df.dtypes]
    digest.update(repr(list(zip(columns, dtypes, strict=True))).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(df, index=True).values.tobytes())
    return digest.hexdigest()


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
            reason = _row_counter_reason(series, name)
            warnings.append(
                f"Column '{name}' looks like {reason}. It is treated as an identifier."
                if reason
                else f"Column '{name}' looks like an identifier."
            )

        elif feature_type == "text":
            warnings.append(f"Column '{name}' has high cardinality.")

    # Count duplicate rows
    duplicates = int(df.duplicated().sum())

    if duplicates:
        warnings.append(f"The dataset contains {duplicates} duplicate rows.")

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
        dataset_hash=dataset_hash(df),
        warnings=warnings,
    )
