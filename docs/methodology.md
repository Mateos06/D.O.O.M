# Model Intelligence methodology

The confirmed task plan records the target, eligible inputs, candidate models, primary metric, and seed before evaluation starts. The [benchmark report](benchmarks.md) lists the measured results and the environment used to reproduce them.

## Supervised evaluation

1. The engine selects the requested inputs and excludes the target, then creates a train/holdout split. Classification uses stratification and requires every class in both partitions.
2. The engine creates shuffled cross-validation folds from the training partition. Classification uses stratified folds and reduces the fold count when the smallest training class cannot support the request. Regression uses shuffled K-Fold. The Dummy and every candidate use the same fold indices.
3. Each fold fits its own pipeline. The shared data preprocessor imputes numeric inputs with the median, standardizes them, imputes categorical and boolean inputs with the most frequent value, and one-hot encodes them. Unseen categories can be transformed by the fitted pipeline.
4. Mean CV score on the primary metric determines the winner. The winner and Dummy are then fitted on the full training partition and scored on the same holdout. In a tie with the Dummy, the Dummy stays first. The engine derives feature ranges and category lists for the simulator from training rows.

### Models and metrics

| Task | Candidates | Dummy | Default selection metric | Holdout diagnostics |
| --- | --- | --- | --- | --- |
| Classification | Logistic Regression, Decision Tree | Most frequent class | Macro-F1 | Accuracy, macro precision, macro recall, macro-F1, confusion matrix |
| Regression | Linear Regression, Decision Tree | Training target mean | MAE | MAE, RMSE, R², residuals |

Classification macro metrics weight each class equally. MAE and RMSE are minimized. Accuracy, macro metrics, and R² are maximized. RMSE gives larger errors extra weight. R² requires at least two observations, so a one-row holdout can report MAE and RMSE with an explicit R² warning. Residual plots show actual minus predicted values against predictions. The leaderboard shows the mean and sample standard deviation over folds.

### Interpretation and leakage limits

- Keep imputation, scaling, encoding, and model fitting inside the pipeline. Using holdout performance to choose a model or change the primary metric invalidates that holdout as a final estimate.
- A random row split can put duplicate or related observations on both sides. The supervised engine warns when exact duplicates exceed 1%. Grouped or time-ordered datasets need an evaluation design that respects those relationships. The benchmarks report White Wine both as supplied and after exact de-duplication.
- Coefficients describe effects in the transformed feature space. Numeric inputs are standardized, and encoded categories appear as separate columns. In multiclass models the current signed average can cancel class-specific coefficients. Tree impurity importance can favor variables with many possible splits. Both measures describe model behavior and support associative interpretation.
- What-if predictions use the returned fitted pipeline. Numeric inputs outside the training range are extrapolations, and unseen categories are handled by the encoder's unknown-category policy. The simulator compares model predictions under different inputs. Those predictions describe association.

## Clustering space

Clustering uses varying numeric features accepted by the shared dataset profile and excludes the target and identifier columns. The shared preprocessor median-imputes and standardizes these inputs across the dataset. K-Means runs with ten initializations for each k in the declared range. The seed comes from the plan. The engine chooses the valid k with the highest silhouette, breaking ties in favor of the smaller k, and records inertia for the elbow view.

Silhouette and inertia are calculated in the standardized feature space. Silhouette compares every pair of rows, so above 5,000 rows it is calculated on a random sample of 5,000 rows, seeded from the plan and the same for every k; K-Means and inertia still use all rows. The two-dimensional PCA projection displays the same rows and preserves the variance explained by the displayed components. Cluster profiles summarize feature means in original units from the observed values assigned to each cluster. Clustering scores describe in-sample structure.

## Reproducibility

The benchmark notebook records the seed, dataset variant, model roster, fold counts, and library versions. The engine returns run metadata with each result. When preprocessing, datasets, or library versions change, rerun the notebook and update the corresponding report tables together.
