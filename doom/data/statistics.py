"""Statistical analysis and data quality warnings."""

import math

import numpy as np
import pandas as pd

from doom.contracts import (
    DoomValidationError,
    StatisticsResult,
    TaskPlan,
)
from doom.data.validator import validate_dataset

#: A feature this strongly correlated with the target probably contains the answer.
LEAKAGE_CORRELATION = 0.95
#: Columns with more distinct values than this are not compared value by value.
_MAX_MATCHED_VALUES = 50

_LEAKAGE_HINT = "If it is derived from the target or only known afterwards, leave it out."


def _is_number(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _matches_one_to_one(feature: pd.Series, target: pd.Series) -> bool:
    """True if every value of one column goes with exactly one value of the other."""
    pairs = pd.DataFrame({"feature": feature, "target": target}).dropna()
    n_target = pairs["target"].nunique()
    if not 2 <= n_target <= _MAX_MATCHED_VALUES or len(pairs) < 5 * n_target:
        return False
    return pairs["feature"].nunique() == n_target and len(pairs.drop_duplicates()) == n_target


def leakage_warnings(features: pd.DataFrame, target: pd.Series) -> list[str]:
    """Warn about feature columns that seem to give the target away.

    Three signs: a copy of the target, a near-perfect correlation with a numeric target,
    and the same labels under other names (0/1 next to "no"/"yes").
    """
    warnings = []
    finite_target = target.replace([np.inf, -np.inf], np.nan) if _is_number(target) else None

    for column in features.columns:
        feature = features[column]

        if feature.equals(target):
            warnings.append(
                f"Potential data leakage: '{column}' is identical to target '{target.name}'. "
                f"{_LEAKAGE_HINT}"
            )
            continue

        if finite_target is not None and _is_number(feature):
            correlation = feature.replace([np.inf, -np.inf], np.nan).corr(finite_target)
            if pd.notna(correlation) and abs(correlation) >= LEAKAGE_CORRELATION:
                warnings.append(
                    f"Potential data leakage: '{column}' has a strong correlation with "
                    f"'{target.name}' ({correlation:.3f}). {_LEAKAGE_HINT}"
                )
                continue

        if _matches_one_to_one(feature, target):
            warnings.append(
                f"Potential data leakage: '{column}' matches '{target.name}' value for value. "
                f"{_LEAKAGE_HINT}"
            )

    return warnings


def run_statistics(
    df: pd.DataFrame,
    plan: TaskPlan,
) -> StatisticsResult:
    """Compute descriptive statistics and data quality warnings."""

    if plan.task != "statistics":
        raise DoomValidationError(
            "Invalid task type.",
            "Select the statistical analysis task.",
        )

    # Describing every column: empty ones are reported, not a reason to refuse the rest
    empty_columns = []
    features = plan.features
    if features is None and isinstance(df, pd.DataFrame):
        empty_columns = [column for column in df.columns if df[column].isna().all()]
        if len(empty_columns) < df.shape[1]:
            features = [column for column in df.columns if column not in empty_columns]
        else:
            empty_columns = []

    # Validate dataset before statistical analysis
    validate_dataset(
        df,
        target=plan.target,
        features=features,
    )

    summary = {}
    correlations = {}
    warnings = []

    # Select columns for analysis
    selected = df[features] if features is not None else df

    # Select numeric columns
    numeric_df = selected.select_dtypes(include="number")

    # Treat infinite values as missing
    numeric_df = numeric_df.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    if numeric_df.shape[1] == 0:
        warnings.append("No numeric columns are available for statistical analysis.")

    # Descriptive statistics and outlier detection
    for column in numeric_df.columns:
        series = numeric_df[column].dropna()

        if series.empty:
            warnings.append(f"Column '{column}' contains no valid numeric values.")
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        outliers = (series < lower_bound) | (series > upper_bound)

        outlier_count = int(outliers.sum())

        values = {
            "count": series.count(),
            "mean": series.mean(),
            "median": series.median(),
            "variance": series.var(),
            "std": series.std(),
            "min": series.min(),
            "max": series.max(),
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "outlier_count": outlier_count,
        }

        # Keep finite statistics for JSON serialization
        summary[column] = {
            key: float(value)
            for key, value in values.items()
            if pd.notna(value) and math.isfinite(value)
        }

        if outlier_count > 0:
            warnings.append(f"Column '{column}' contains {outlier_count} potential outliers.")

    # Pearson correlation matrix
    correlation_matrix = numeric_df.corr(method="pearson")

    for column in correlation_matrix.columns:
        correlations[column] = {
            other: float(value)
            for other, value in correlation_matrix[column].items()
            if pd.notna(value) and math.isfinite(value)
        }

    # Duplicate row warnings
    duplicate_count = int(df.duplicated().sum())
    duplicate_ratio = duplicate_count / len(df)

    if duplicate_ratio > 0.01:
        warnings.append(
            f"The dataset contains {duplicate_count} duplicate rows ({duplicate_ratio:.2%})."
        )

    # Missing value warnings
    for column in df.columns:
        missing_count = int(df[column].isna().sum())

        if column in empty_columns:
            warnings.append(f"Column '{column}' has no values and was left out.")

        elif missing_count > 0:
            warnings.append(f"Column '{column}' contains {missing_count} missing values.")

    # Check for possible target leakage
    if plan.target is not None:
        others = selected.drop(columns=plan.target, errors="ignore")
        warnings.extend(leakage_warnings(others, df[plan.target]))

    return StatisticsResult(
        summary=summary,
        correlations=correlations,
        warnings=warnings,
    )
