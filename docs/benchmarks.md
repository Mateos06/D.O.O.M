# Model Intelligence benchmarks

These results use the public D.O.O.M. engines with the current stand-in supervised preprocessor. Rerun the notebook after [D-05](https://github.com/Mateos06/D.O.O.M/issues/15) is integrated before signing off on the final results.

## Reproduce the run

Install the pinned dependencies and download both datasets from the repository root using Python 3.12.

```bash
python -m pip install -r requirements.txt
python datasets/benchmarks/download.py
```

Run all cells in [the benchmark notebook](../notebooks/02_model_benchmarks.ipynb) with the same Python environment. The **D.O.O.M. engine benchmarks** section generates the tables below. The earlier **Reference comparison** section preserves the original benchmark protocol. Sources, licenses, and file preparation are in the [dataset guide](../datasets/benchmarks/README.md).

| Python | NumPy | pandas | SciPy | scikit-learn | Seed |
| --- | --- | --- | --- | --- | --- |
| 3.12.10 | 2.5.5 | 3.1.2 | 1.18.1 | 1.10.0 | 42 |

## Supervised setup

The engine makes an 80/20 train/holdout split and runs five shuffled CV folds on the training set. The split and folds are stratified for classification. Candidates and the Dummy use identical folds. The pipeline fits the imputer and scaler within each fold. The best mean CV score determines the selected model, then the selected model and Dummy are fitted on the training set and scored on the holdout.

| Dataset | Rows | Input features | Train rows | Holdout rows | Primary metric |
| --- | ---: | ---: | ---: | ---: | --- |
| Wine | 178 | 13 | 142 | 36 | Macro-F1 |
| White Wine (raw) | 4,898 | 11 | 3,918 | 980 | MAE |
| White Wine (deduplicated) | 3,961 | 11 | 3,168 | 793 | MAE |

## Training cross-validation

Scores are macro-F1 for Wine and MAE for White Wine. SD is the sample standard deviation across folds.

| Dataset | Model | CV mean | CV SD |
| --- | --- | ---: | ---: |
| Wine | `logistic_regression` | 0.979637 | 0.030503 |
| Wine | `decision_tree` | 0.905483 | 0.063625 |
| Wine | `dummy_most_frequent` | 0.190869 | 0.003882 |
| White Wine (raw) | `decision_tree` | 0.523229 | 0.016400 |
| White Wine (raw) | `linear_regression` | 0.585874 | 0.012529 |
| White Wine (raw) | `dummy_mean` | 0.672996 | 0.018494 |
| White Wine (deduplicated) | `linear_regression` | 0.574322 | 0.013895 |
| White Wine (deduplicated) | `dummy_mean` | 0.676832 | 0.024279 |
| White Wine (deduplicated) | `decision_tree` | 0.695394 | 0.016747 |

## Holdout results

| Dataset | Selected model | Metric | Selected score | Dummy score |
| --- | --- | --- | ---: | ---: |
| Wine | `logistic_regression` | `macro_f1` | 0.970962 | 0.186667 |
| Wine | `logistic_regression` | `accuracy` | 0.972222 | 0.388889 |
| Wine | `logistic_regression` | `macro_precision` | 0.977778 | 0.129630 |
| Wine | `logistic_regression` | `macro_recall` | 0.966667 | 0.333333 |
| White Wine (raw) | `decision_tree` | `mae` | 0.481633 | 0.674979 |
| White Wine (raw) | `decision_tree` | `rmse` | 0.811901 | 0.880650 |
| White Wine (raw) | `decision_tree` | `r2` | 0.148862 | -0.001382 |
| White Wine (deduplicated) | `linear_regression` | `mae` | 0.597365 | 0.695980 |
| White Wine (deduplicated) | `linear_regression` | `rmse` | 0.779187 | 0.905778 |
| White Wine (deduplicated) | `linear_regression` | `r2` | 0.259710 | -0.000375 |

The raw White Wine dataset contains 937 exact duplicate rows. Identical rows can cross the train/holdout boundary and inflate scores. The deduplicated run keeps the first occurrence of each exact row and makes a new split. Changing both the dataset and split prevents attributing the score difference to duplicate overlap alone.

The original notebook protocol gives Linear Regression a holdout MAE of **0.586267** on raw White Wine. The default engine also evaluates the Decision Tree and selects it by CV MAE for that dataset. The Wine classification results and White Wine Dummy reference scores agree with the original protocol at the reported precision.

## Wine clustering

K-Means uses all 13 standardized numeric features and excludes the cultivar label. All 178 rows are used for the clustering sweep. Silhouette and inertia are measured in the standardized feature space. PCA provides the separate two-dimensional projection.

| k | Silhouette | Inertia |
| ---: | ---: | ---: |
| 2 | 0.259317 | 1658.758852 |
| 3 | **0.284859** | 1277.928489 |
| 4 | 0.260170 | 1175.428333 |
| 5 | 0.201619 | 1109.512739 |
| 6 | 0.237167 | 1046.002333 |
| 7 | 0.203628 | 981.595233 |
| 8 | 0.157014 | 935.201211 |

**k = 3** has the highest silhouette. The first two components explain **36.20%** and **19.21%** of the variance, or **55.41%** combined. All seven silhouettes match the notebook's reference sweep at six decimal places.
