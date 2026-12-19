"""Statistical analysis and data quality warnings."""

import math

import numpy as np
import pandas as pd

from doom.contracts import (
    DoomValidationError,
    StatisticsResult,
    TaskPlan,
)


def run_statistics(df: pd.DataFrame, plan: TaskPlan) -> StatisticsResult:
    """Compute descriptive statistics and data quality warnings."""

    if df.empty:
        raise DoomValidationError("The dataset is empty.", "Upload a dataset containing data.")

    if plan.task != "statistics":
        raise DoomValidationError("Invalid task type.", "Select the statistical analysis task.")

    if not df.columns.is_unique:
        raise DoomValidationError("Duplicate column names.", "Rename duplicate columns.")

    summary = {}
    correlations = {}
    warnings = []

    # Select columns for analysis
    if plan.features is not None:
        if any(column not in df.columns for column in plan.features):
            raise DoomValidationError(
                "Unknown feature columns.", "Select existing dataset columns."
            )

        selected = df[plan.features]
    else:
        selected = df

    # Select numeric columns
    numeric_df = selected.select_dtypes(include="number")

    # Treat infinite values as missing for statistical calculations
    numeric_df = numeric_df.replace([np.inf, -np.inf], np.nan)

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
            key: float(value) for key, value in values.items() if math.isfinite(value)
        }

        if outlier_count > 0:
            warnings.append(f"Column '{column}' contains {outlier_count} potential outliers.")

    # Pearson correlation matrix
    correlation_matrix = numeric_df.corr(method="pearson")

    for column in correlation_matrix.columns:
        correlations[column] = {
            other: float(value)
            for other, value in correlation_matrix[column].items()
            if math.isfinite(value)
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

        if missing_count > 0:
            warnings.append(f"Column '{column}' contains {missing_count} missing values.")

    # Check for possible target leakage
    if plan.target is not None:
        if plan.target not in df.columns:
            raise DoomValidationError(
                "Target column does not exist.", "Select an existing target column."
            )

        target = df[plan.target]

        for column in selected.columns:
            if column == plan.target:
                continue

            feature = df[column]

            if feature.equals(target):
                warnings.append(
                    f"Potential data leakage: '{column}' is identical to target '{plan.target}'."
                )

            elif pd.api.types.is_numeric_dtype(feature) and pd.api.types.is_numeric_dtype(target):
                correlation = feature.replace([np.inf, -np.inf], np.nan).corr(
                    target.replace([np.inf, -np.inf], np.nan)
                )

                if math.isfinite(correlation) and abs(correlation) >= 0.95:
                    warnings.append(
                        f"Potential data leakage: '{column}' "
                        f"has a strong correlation with '{plan.target}' "
                        f"({correlation:.3f})."
                    )

    return StatisticsResult(summary=summary, correlations=correlations, warnings=warnings)
