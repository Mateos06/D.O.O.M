"""Validate datasets and selected columns before analysis."""

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from doom.contracts import DoomValidationError


def validate_column_names(columns: Iterable[object]) -> None:
    """Reject duplicate column names."""
    names = [str(column) for column in columns]

    if len(names) != len(set(names)):
        raise DoomValidationError(
            "Duplicate column names detected.",
            "Give each column a unique name.",
        )


def validate_dataset(
    df: pd.DataFrame,
    *,
    target: str | None = None,
    features: Sequence[str] | None = None,
    numeric_columns: Sequence[str] = (),
    datetime_columns: Sequence[str] = (),
) -> None:
    """Validate dataset structure and columns required for analysis."""

    # Validate the dataset
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise DoomValidationError(
            "The dataset is empty or invalid.",
            "Upload a CSV file containing data.",
        )

    # Detect duplicate columns
    validate_column_names(df.columns)

    # Validate the selected target
    if target is not None and target not in df.columns:
        raise DoomValidationError(
            f"Target column '{target}' does not exist.",
            "Select a target from the available columns.",
        )

    # Determine which columns need validation
    selected = list(df.columns) if features is None else list(features)

    if not selected:
        raise DoomValidationError(
            "No features were selected.",
            "Select at least one existing column.",
        )

    required_columns = selected + list(numeric_columns) + list(datetime_columns)

    if target is not None:
        required_columns.append(target)

    # Validate column existence and missing values
    for column in dict.fromkeys(required_columns):
        if column not in df.columns:
            raise DoomValidationError(
                f"Column '{column}' does not exist.",
                "Select an existing dataset column.",
            )

        if df[column].isna().all():
            raise DoomValidationError(
                f"Column '{column}' contains only missing values.",
                "Fill in valid values or exclude this column.",
            )

    # Validate columns expected to contain numeric values
    for column in numeric_columns:
        values = df[column].dropna()
        converted = pd.to_numeric(values, errors="coerce")

        if (
            converted.isna().any()
            or pd.api.types.is_complex_dtype(converted)
            or not np.isfinite(converted.to_numpy(dtype=float)).all()
        ):
            raise DoomValidationError(
                f"Column '{column}' contains invalid numeric values.",
                "Replace invalid values with finite numbers.",
            )

        if not pd.api.types.is_numeric_dtype(values):
            raise DoomValidationError(
                f"Column '{column}' is not stored as numeric data.",
                "Convert this column to a numeric type before analysis.",
            )

    # Validate columns expected to contain dates
    for column in datetime_columns:
        values = df[column].dropna()

        if pd.api.types.is_datetime64_any_dtype(values):
            continue

        converted = pd.to_datetime(
            values.astype(str),
            format="ISO8601",
            errors="coerce",
        )

        if converted.isna().any():
            raise DoomValidationError(
                f"Column '{column}' contains invalid dates.",
                "Use valid dates in YYYY-MM-DD format.",
            )
