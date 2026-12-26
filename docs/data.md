# Data Intelligence

The data engine is responsible for CSV ingestion, profiling, validation, descriptive
statistics, exploratory charts and preprocessing. Its code lives in `doom/data/` and
`doom/visualization/eda_charts.py`; it is independent of Streamlit.

## Reproduce the analysis

Use Python 3.12. From the repository root:

```bash
python -m pip install -r requirements.txt
python datasets/benchmarks/download.py
```

Open [01_eda.ipynb](../notebooks/01_eda.ipynb) in a Python 3.12 notebook kernel with
the project dependencies. If the environment does not have notebook support, install
`ipykernel` and `nbformat` locally; these are notebook tools, not app runtime requirements.
Run every cell in order. The notebook reads the local benchmark files and calls the
same functions used by D.O.O.M. It also demonstrates preprocessing on a synthetic
mixed-type dataset. For source attribution, licenses and file preparation, see
[Benchmark datasets](../datasets/benchmarks/README.md).

## Engine interface

| Function | Responsibility |
| --- | --- |
| `load_csv(file, max_bytes=...)` | Read CSV bytes or a binary stream with size and shape validation. |
| `profile_dataset(df)` | Record dimensions, column roles, missing counts, unique counts, duplicates, warnings and a dataset hash. |
| `validate_dataset(df, ...)` | Check structure, selected columns, target and requested numeric/date types. |
| `run_statistics(df, plan)` | Return descriptive statistics, Pearson correlations and data-quality warnings. |
| `eda_figures(df, profile, result)` | Return named Plotly figures generated from the profile and statistics. |
| `build_preprocessor(schema, settings)` | Return an unfitted scikit-learn ColumnTransformer. |

## Input handling and data quality

- CSV delimiters: comma, semicolon and tab. UTF-8 (including BOM) is attempted
  first, then Windows-1252 and Latin-1. European decimal commas are converted
  when the semicolon/tab format and numeric evidence make the interpretation clear.
- Size, row and column limits are taken from project configuration. Empty files,
  binary uploads, inconsistent row widths and duplicate headers are rejected.
  User-fixable errors use `DoomValidationError(message, hint)`.
- Numeric, categorical, boolean, ISO date, identifier-like and high-cardinality text
  columns receive separate roles. Constant and fully missing columns are excluded
  from usable model inputs. Roles are heuristics, not a guarantee of semantic type.
- Missing values, exact duplicates, possible IQR outliers and possible target leakage
  are reported. Raw rows and outliers are not removed automatically.
- Numeric summaries omit missing/non-finite observations; undefined correlation
  entries are omitted rather than invented. Statistics may omit fully missing
  columns and warn when other columns remain available.

## Preprocessing

Numeric inputs support median or mean imputation and optional standard scaling.
Categorical/boolean inputs support most-frequent or a dedicated missing category
and one-hot encoding, ignoring unseen categories at transform time.
Identifier-like, text, date and excluded columns are not automatically transformed
by the standard factory. The target is not an input feature.

The factory returns an unfitted transformer. Fit supervised preprocessing on the
training partition only and within each cross-validation fold when comparing models;
the final holdout is not used to select the model. See [Methodology](methodology.md).
The notebook demonstrates training-only fitting, not model performance.

## Limitations

Pearson correlation is linear association, not causation. IQR flags are potential
outliers, not proof of data errors. Duplicate records can affect evaluation if they
cross a split. Delimiter detection and feature-role inference cannot recover the
meaning of every arbitrary CSV. Do not interpret an EDA chart or a clean validation
result as evidence that a predictive model generalizes.
