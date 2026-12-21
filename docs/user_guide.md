# User guide

This guide walks through one analysis from a CSV file to a downloadable report. To install
and start the app, see [How to run](../README.md#how-to-run).

## What D.O.O.M. can do

| You ask for… | D.O.O.M. runs | You get |
|---|---|---|
| A description of the data ("summarise", "distribution", "correlation") | Statistics | Summary statistics, correlations, data-quality warnings |
| A category predicted ("predict the class", "which type") | Classification: Logistic Regression and a Decision Tree | Scores against a baseline, confusion matrix, feature importance, what-if |
| A number predicted ("predict the price", "how much") | Regression: Linear Regression and a Decision Tree | Scores against a baseline, residual plot, feature importance, what-if |
| Groups ("segment", "cluster", "similar") | Clustering: scaling, PCA and K-Means | Best number of groups, a 2D map of the groups, group profiles |

Every prediction run includes a **Dummy baseline**: a model that always guesses the most
common class or the average value. A real model is only worth using if it beats it, and
the results say so plainly when it doesn't.

You don't need an API key. Without a language model, the assistant uses fixed rules to
read your question, and you can always set up the analysis by hand.

## 1. Load a dataset

Open **Dataset** in the sidebar, choose a CSV file and click **Load dataset**. Files can
be up to 50 MB, 200,000 rows and 300 columns. Commas, semicolons and tabs are detected
automatically, as are UTF-8 and Windows (Western European) text. In files separated by
semicolons or tabs, numbers written with a decimal comma (`12,50` or `1.234,5`) are read as
numbers. A file that can't be read (empty, binary, rows of different lengths, repeated
column names) shows a message and a hint instead.

Once loaded, the page shows the number of rows, columns and duplicate rows, and four tabs:

| Tab | Shows |
|---|---|
| Data preview | The first 50 rows |
| Column profile | Each column's type, missing values and number of distinct values |
| Feature groups | How each column was classified: numeric, categorical, boolean, date, ID-like, text or left out |
| Data quality | Warnings such as duplicate rows and constant, ID-like (including row numbers saved with the file) or high-cardinality columns |

Read the warnings; they often explain a result later. To switch files, use **Replace
dataset** at the top of the page. Loading a different file clears the plan and every
result from the previous one.

## Optional: explore the data first

**Data analysis** describes the dataset without asking a question. Click **Run
statistical analysis**, then **Generate visualizations**. The tabs show:

- **Distributions**: a histogram and a box plot for the numeric column you pick.
- **Statistics**: count, mean, median, variance, standard deviation, minimum, maximum,
  quartiles and the number of potential outliers for each numeric column.
- **Correlations**: a heatmap of how numeric columns move together. Correlation is
  association, not cause and effect.
- **Data quality**: the warnings (duplicates, missing values, potential outliers) and a
  chart of missing values per column. Outliers are flagged, never removed.

This run is separate from the Assistant: it doesn't replace the Assistant's result, and
**Reports** doesn't include it. For a statistics report, ask the Assistant to describe the
data.

**Preprocessing** shows how the data will be prepared for models: how missing numbers
and categories are filled in, whether numbers are scaled, and which columns to use.
**Validate configuration** checks your choices. For now the settings are saved as a
draft only; prediction runs from the Assistant use fixed defaults (median for missing
numbers, the most common value for missing categories, one-hot encoding).

## 2. Ask a question

Open **Assistant** and write what you want to know, for example:

- *Predict the wine class based on its chemical properties.*
- *Predict the quality of a wine.*
- *Are there natural groups of wines?*
- *Describe the distribution of alcohol.*

Click **Draft a plan**. The assistant proposes a task, the column to predict and the input
columns. It asks you instead of guessing when:

- the question could mean more than one task;
- the column to predict is a whole number with few values (like a 3–9 score): it could be
  treated as categories or as a number, and you choose under **Analysis**. Words such as
  "score" or "how much" (a number) or "classify" or "category" (categories) in the
  question settle it;
- the column you named doesn't exist, or looks like an ID or free text.

For clustering, columns that look like labels (named `class`, `target`, `label` and
similar) are left out, so the groups don't just echo the answer. A note says which ones,
and you can add them back.

You can also skip the question and fill in the plan yourself.

## 3. Check and confirm the plan

The plan form shows:

| Field | What it means |
|---|---|
| Analysis | Statistics, classification, regression or clustering |
| Column to predict | The target (prediction tasks only) |
| Input columns | The columns the models learn from. ID-like, text, date and constant columns are left out by default |
| Candidate models | The models to compare. The baseline is always added |
| Primary metric | How models are ranked. It is fixed before the run, so it can't be picked to flatter the result |
| Validation settings | Test-set share (default 20%), number of cross-validation folds (default 5), random seed (default 42), and for clustering the range of group counts to try (default 2–8) |

Click **Confirm and run**. The result appears below the form with a short summary, any
warnings and its limitations. Two warnings deserve a second look:

- **Potential data leakage**: an input column is nearly the same as the column to predict
  (a copy, a near-perfect correlation or the same labels under other names). If it is
  derived from the answer, or only known afterwards, remove it from **Input columns** and
  run again; otherwise the scores are too good to be true.
- **Rows with no value** for the column to predict: they are left out of training and
  testing, and the warning says how many.

## 4. Read the results

- **Model arena** (classification and regression): the selected model's test-set scores
  next to the baseline's, the cross-validation leaderboard, and diagnostic charts (a
  confusion matrix for classification, residuals for regression). Feature importance
  shows which inputs the model leans on. For a linear model with more than two classes
  it is the mean absolute coefficient: how strongly a feature separates the classes, not
  in which direction. Either way it is association, not cause and effect.
- **Cluster explorer** (clustering): the chosen number of groups (**Selected k**) and its
  silhouette score, the columns used, the groups on a 2D PCA map, how the silhouette and
  inertia change with the number of groups, and each group's average values.

How the numbers are produced: [methodology.md](methodology.md).

## 5. Try what-if scenarios

**What-if** (classification and regression) starts from a typical row: the median of each
number and the most common value of each category. Change any inputs and compare the
model's prediction for your scenario with the typical row. For classification you also
see the class probabilities.

- A warning appears when an input is outside the range the model was trained on;
  predictions there are unreliable.
- These are the model's predictions, not proof that changing an input would cause the
  change in the real world.
- **Reset to the typical row** puts every input back.

## 6. Download the report

**Reports** shows the summary and limitations and offers two downloads:

- **Download HTML report**: the full report with interactive charts. It contains the
  dataset profile, the confirmed plan, the scores against the baseline, the charts,
  warnings, limitations and the settings needed to reproduce the run (dataset hash, seed,
  split and library versions). It works offline.
  [`sample_report.html`](sample_report.html) is a real example, generated from the Wine
  benchmark.
- **Download PDF report**: a printable copy with the same numbers and tables and two
  summary charts (the cross-validation leaderboard, or silhouette by number of groups).
  The other charts are only in the HTML report. Text is set in DejaVu Sans, so column
  names in Greek, Cyrillic and most other scripts print correctly.

If the analysis failed, the page shows why and how to fix it instead of a report.

If a language model is configured, a switch on this page rewords the summary. The new
wording is used only if every number in it is unchanged.

## 7. Save an experiment and come back to it

On **Reports**, **Download experiment (JSON)** saves the confirmed plan and its results.
The file holds no trained model and none of your data rows, only the dataset's
fingerprint, size and column names.

To pick up the work later, load the same CSV on **Dataset**, open **Load a saved
experiment** on **Assistant**, choose the file and click **Load and re-run**. D.O.O.M.
checks that it is the same dataset, runs the saved plan again with the same seed and tells
you whether the numbers reproduced exactly. The plan form shows the saved settings, so you
can change one and run again. What-if and the reports then work as usual. A
file from a different dataset, an older format or one that was edited by hand is rejected
with an explanation. The file is read as plain data and never run as code.

## Optional: use a language model

With a language model, the assistant reads freer questions. Install
`requirements-llm.txt`, copy `.env.example` to `.env`, set `DOOM_LLM_PROVIDER=anthropic`
and sign in with `ant auth login` (or set `ANTHROPIC_API_KEY`). The sidebar shows which
assistant is active.

The model receives column names, types and summary numbers only, never the rows of your
file.

## When something goes wrong

Problems you can fix, like an empty file, a missing column or a class with too few rows,
show a message and a hint on what to change. If the app itself hits a bug, it shows a
short message; the details are in the terminal that runs the app, so include them when you
report it.
