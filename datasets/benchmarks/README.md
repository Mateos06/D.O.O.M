# Benchmark datasets

This directory provides reproducible copies of the project's two benchmark datasets.

## Sources

- Wine classification: [UCI Wine dataset, DOI 10.24432/C5PC7J](https://doi.org/10.24432/C5PC7J).
- White Wine Quality regression: [UCI Wine Quality dataset, DOI 10.24432/C56S3T](https://doi.org/10.24432/C56S3T).

## Official URLs

- Wine: https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data
- Wine metadata: https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.names
- White Wine Quality:
  https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv
- Wine Quality metadata:
  https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality.names

The Wine Data Set and Wine Quality Data Set are associated with:

- Forina, M. et al. (1991). *PARVUS: An Extendible Package for Data Exploration,
  Classification and Correlation*. DOI: 10.24432/C5PC7J
- Cortez, P. et al. (2009). *Modeling wine preferences by data mining from physicochemical
  properties*. Decision Support Systems, 47(4), 547-553. DOI: 10.1016/j.dss.2009.05.016

The project uses both datasets under the [CC BY 4.0 license](https://creativecommons.org/licenses/by/4.0/).
Reuse should retain source attribution and document transformations.

## Downloaded files

- `wine.csv`: 178 rows. The downloader adds a header to the UCI file, with `class` in the first column followed by 13 numeric features.
- `winequality-white.csv`: 4,898 rows. The downloader preserves the semicolon delimiter, the `quality` target, and the original row order and duplicates.

## Installation

From the repository root:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python datasets/benchmarks/download.py
```

The script checks the expected column names, row counts and finite numeric values. It reuses valid local files and replaces invalid files only after a downloaded copy passes validation.
