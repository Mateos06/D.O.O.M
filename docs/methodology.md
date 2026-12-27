# Model Intelligence methodology

The confirmed task plan records the target, eligible inputs, candidate models, primary metric, and seed before evaluation starts. The [benchmark report](benchmarks.md) lists the measured results and the environment used to reproduce them.

## Supervised evaluation

1. The engine selects the requested inputs and excludes the target, then creates a train/holdout split. Classification uses stratification and requires every class in both partitions.
2. The engine creates shuffled cross-validation folds from the training partition. Classification uses stratified folds and reduces the fold count when the smallest training class cannot support the request. Regression uses shuffled K-Fold. The Dummy and every candidate use the same fold indices.
3. Each fold fits its own pipeline. The shared data preprocessor imputes numeric inputs with the median, standardizes them, imputes categorical and boolean inputs with the most frequent value, and one-hot encodes them. Unseen categories can be transformed by the fitted pipeline.
4. Mean CV score on the primary metric determines the winner. The winner and Dummy are then fitted on the full training partition and scored on the same holdout. In a tie with the Dummy, the Dummy stays first. The engine derives feature ranges and category lists for the simulator from training rows.

An unspecified feature list means the columns the dataset profile accepts as inputs, minus the target, both in the app and when `run_experiment` is called directly. Identifier and row-number columns, constant or empty columns, free text and dates are left out. These column roles are read from all rows and use input values only; imputation, scaling and encoding are still fitted on training rows. The supervised pipeline also leaves out date inputs named in an explicit list, including date text stored with pandas 3 string dtypes.

When the selected model fails to beat the Dummy on the holdout primary metric, the app marks the analysis as a warning and states the baseline comparison in the explanation.

### Models and metrics

| Task | Candidates | Dummy | Default selection metric | Holdout diagnostics |
| --- | --- | --- | --- | --- |
| Classification | Logistic Regression, Decision Tree | Most frequent class | Macro-F1 | Accuracy, macro precision, macro recall, macro-F1, confusion matrix |
| Regression | Linear Regression, Decision Tree | Training target mean | MAE | MAE, RMSE, R², residuals |

Classification macro metrics weight each class equally. MAE and RMSE are minimized. Accuracy, macro metrics, and R² are maximized. RMSE gives larger errors extra weight. R² requires at least two observations, so a one-row holdout can report MAE and RMSE with an explicit R² warning. Residual plots show actual minus predicted values against predictions. The leaderboard shows the mean and sample standard deviation over folds.

### Interpretation and leakage limits

- Keep imputation, scaling, encoding, and model fitting inside the pipeline. Using holdout performance to choose a model or change the primary metric invalidates that holdout as a final estimate.
- The engine warns when an input seems to give the target away. On the training rows only, it looks for a copy of the target, a correlation of at least 0.95 in absolute value with a numeric target, and a column whose values match the target's one to one. It is a warning: the user decides whether the column is known at prediction time. Subtler leakage is not detected.
- Rows with no target value cannot be used for supervised learning. In the app they are left out before the split, with a warning and a count in the run metadata. Called directly, `run_experiment` refuses such data.
- A random row split can put duplicate or related observations on both sides. Duplicates can also cross CV folds within the training partition, biasing model selection as well as the final holdout score. The supervised engine warns when exact duplicates exceed 1%. Grouped or time-ordered datasets need an evaluation design that respects those relationships. The benchmarks report White Wine both as supplied and after exact de-duplication.
- Coefficients describe effects in the transformed feature space. Numeric inputs are standardized, and encoded categories appear as separate columns. Multiclass importance is the mean absolute coefficient across classes and expresses magnitude. Binary classification and regression retain signed coefficients. Tree impurity importance can favor variables with many possible splits. Both measures describe model behavior and support associative interpretation.
- What-if predictions use the returned fitted pipeline. Numeric inputs outside the training range are extrapolations, and unseen categories are handled by the encoder's unknown-category policy. The simulator compares model predictions under different inputs. Those predictions describe association.

On White Wine, the Decision Tree has the best raw-data CV MAE of **0.523229**. After de-duplication, its CV MAE is **0.695394**, exceeding the Dummy's **0.676832**. Linear Regression changes less, from **0.585874** to **0.574322**, and wins the deduplicated comparison. Removing duplicates also changes the dataset and split, so this comparison alone cannot isolate the effect of duplicate overlap.

For presentations, quote the deduplicated Linear Regression holdout result with its baseline and preparation policy. Its MAE is **0.597365** against **0.695980** for the Dummy, with R² **0.259710**. Present the raw Decision Tree MAE of **0.481633** alongside the duplicate warning and deduplicated comparison. The [benchmark report](benchmarks.md) records the full results.

## Clustering space

Clustering uses varying numeric features accepted by the shared dataset profile and excludes identifier columns and any target named in the plan. The app's planner also leaves label-like columns such as `class` out of proposed clustering inputs. Direct Python callers must name a known label as the target or explicitly exclude it from the feature list. A column whose values are too large to square (from about 1e154) is refused, because scaling and distances would overflow. The shared preprocessor median-imputes and standardizes these inputs across the dataset. K-Means runs with ten initializations for each k in the declared range. The seed comes from the plan. The engine chooses the valid k with the highest silhouette, breaking ties in favor of the smaller k, and records inertia for the elbow view.

Silhouette and inertia are calculated in the standardized feature space. Silhouette compares every pair of rows, so above 5,000 rows it is calculated on a random sample of 5,000 rows, seeded from the plan and the same for every k; K-Means and inertia still use all rows. The PCA view plots the first two components of the same standardized data. On Wine they explain **55.41%** of the variance combined. Cluster profiles summarize feature means in original units from the observed values assigned to each cluster. Clustering scores describe in-sample structure.

## Reproducibility

The benchmark notebook records the seed, dataset variant, model roster, fold counts, and library versions. The engine returns run metadata with each result. When preprocessing, datasets, or library versions change, rerun the notebook and update the corresponding report tables together.

## Optional Python API features

The default model roster and benchmark protocol remain the same. Enable the supervised options when calling `doom.ml.run_experiment` from Python.

```python
result = run_experiment(
    df,
    supervised_plan,
    include_random_forest=True,
    use_permutation_importance=True,
    tune_decision_tree=True,
)
```

- **Random Forest (S-01).** Adds a classifier or regressor for the current task. It uses the plan's seed and the same validation folds as the Dummy.
- **Permutation importance (S-02).** Measures the mean drop in the primary score after shuffling each raw input across the selected model's training CV validation folds. The calculation refits the pipeline within each fold and repeats each shuffle five times with the plan's seed. Correlated inputs can substitute for one another, which can reduce their individual importance.
- **Decision Tree grid search (S-04).** The plan must include a Decision Tree. The search considers depths of 3 and unlimited, and minimum leaf sizes of 1 and 3. Each outer comparison fold gets its own inner search with up to three folds. If the tuned tree wins, the search refits on the training partition before holdout scoring. Run metadata records the grid, inner fold count, and final winning settings when applicable.

For **hierarchical clustering (S-03)**, supply an unsupervised plan and a cluster count from its declared range.

```python
from doom.ml import run_hierarchical_clustering
from doom.visualization.model_charts import hierarchy_figure

result = run_hierarchical_clustering(df, clustering_plan, k=3)
figure = hierarchy_figure(result)
```

Ward linkage uses median-imputed and standardized numeric inputs. The dendrogram shows the merge distances, and the labels come from cutting the hierarchy at the requested k. Above 2,000 rows the engine fits to a seeded sample and returns the original row positions, so callers can match plotted leaves to the input.

The Assistant and saved experiment JSON continue to use the existing shared plan. Record the optional Python arguments alongside the plan when reproducing an API run.
