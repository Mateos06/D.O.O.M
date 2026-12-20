# User guide

This guide walks through one analysis from a CSV file to a downloadable report. To install
and start the app, see [How to run](../README.md#how-to-run).

## What D.O.O.M. can do

| You ask for… | D.O.O.M. runs | You get |
|---|---|---|
| A description of the data ("summarise", "distribution", "correlation") | Statistics | Summary statistics, correlations, data-quality warnings |
| A category predicted ("predict the class", "which type") | Classification: Logistic Regression and a Decision Tree | Scores against a baseline, confusion matrix, feature importance, what-if |
| A number predicted ("predict the price", "estimate quality") | Regression: Linear Regression and a Decision Tree | Scores against a baseline, residual plot, feature importance, what-if |
| Groups ("segment", "cluster", "similar") | Clustering: scaling, PCA and K-Means | Best number of groups, a 2D map of the groups, group profiles |

Every prediction run includes a **Dummy baseline**: a model that always guesses the most
common class or the average value. A real model is only worth using if it beats it, and
the results say so plainly when it doesn't.

You don't need an API key. Without a language model, the assistant uses fixed rules to
read your question, and you can always set up the analysis by hand.

## 1. Load a dataset

Open **Dataset** in the sidebar and upload a CSV file (up to 50 MB, 200,000 rows and
300 columns). Commas, semicolons and tabs are detected automatically, as are UTF-8 and
Latin-1 text.

The page shows a preview and a profile: column types, missing values, duplicate rows, and
columns that look like IDs or are constant. Read the warnings; they often explain a result
later.

> The Dataset page is being finished (issue D-07). Until it lands, the app can't load a
> CSV; every other page works once a dataset is loaded.

Loading a different file clears the plan and every result from the previous one.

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
  treated as categories or as a number, and you choose. Words like "estimate" or
  "classify" in the question settle it;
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

Click **Confirm and run**. The result appears below the form with a short summary and its
limitations.

## 4. Read the results

- **Model arena** (classification and regression): the selected model's test-set scores
  next to the baseline's, the cross-validation leaderboard, and diagnostic charts.
  Feature importance shows which inputs the model leans on. It is association, not cause
  and effect.
- **Cluster explorer** (clustering): the chosen number of groups and its silhouette score,
  the groups on a 2D PCA map, how the score changes with the number of groups, and each
  group's average values.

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

**Reports** shows the summary and limitations and offers **Download HTML report**. The
report contains the dataset profile, the confirmed plan, the scores against the baseline,
the charts, warnings, limitations and the settings needed to reproduce the run (dataset
hash, seed, split and library versions). It works offline. To get a PDF, open it in a
browser and print to PDF.

If a language model is configured, a switch on this page rewords the summary. The new
wording is used only if every number in it is unchanged.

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
