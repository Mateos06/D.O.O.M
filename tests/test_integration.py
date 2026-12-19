"""Exercise the real CSV-to-report workflow without an LLM (X-04)."""

import pytest

from doom.agent.llm import get_llm
from doom.agent.orchestrator import execute_plan
from doom.agent.planner import interpret_question, proposed_features
from doom.contracts import ClusteringResult, ExperimentResult, TaskPlan
from doom.data import load_csv, profile_dataset
from doom.reporting.generator import generate_report
from doom.visualization.model_charts import clustering_figures, experiment_figures


@pytest.mark.parametrize(
    ("fixture", "sep", "question", "task", "target"),
    [
        (
            "wine_df",
            ",",
            "Predict the wine class based on its chemical properties.",
            "classification",
            "class",
        ),
        ("customers_df", ";", "Estimate monthly spend", "regression", "monthly_spend"),
        ("wine_df", ",", "Cluster the wines into segments", "unsupervised", "class"),
    ],
)
def test_csv_to_report_without_llm(request, monkeypatch, fixture, sep, question, task, target):
    monkeypatch.setenv("DOOM_LLM_PROVIDER", "none")
    monkeypatch.setenv("DOOM_SEED", "42")
    llm, problem = get_llm()
    assert llm is None and problem is None

    source = request.getfixturevalue(fixture)
    csv = source.to_csv(index=False, sep=sep).encode()
    df = load_csv(csv, max_bytes=1_000_000)
    profile = profile_dataset(df)
    assert profile.n_rows == len(source)

    proposal = interpret_question(question, profile, llm)
    assert proposal.source == "rules"
    assert proposal.plan is not None
    assert proposal.ready_to_confirm
    assert proposal.plan.task == task
    assert proposal.plan.target == (None if task == "unsupervised" else target)
    if task == "unsupervised":
        # Use the planner's own plan: it must leave the label column out by itself.
        plan = proposal.plan.model_copy(update={"confirmed": True})
    else:
        plan = TaskPlan(
            **proposal.plan.model_dump(exclude={"target", "features", "confirmed"}),
            target=target,
            features=proposed_features(profile, target),
            confirmed=True,
        )
    analysis = execute_plan(df, plan, profile)
    result = analysis.results
    assert analysis.status in {"ok", "warning"}, analysis.error

    if task == "unsupervised":
        assert isinstance(result, ClusteringResult)
        assert result.k == 3
        assert target not in result.features_used
        figures = clustering_figures(result)
    else:
        assert isinstance(result, ExperimentResult)
        assert result.baseline is not None
        assert result.fitted_pipeline is not None
        assert target not in result.feature_names
        assert result.metric in result.holdout_metrics
        figures = experiment_figures(result)

    html = generate_report(analysis, figures=figures).decode("utf-8")
    assert profile.dataset_hash in html
    assert all(f"<h2>{title}</h2>" in html for title, _ in figures)
    assert html.count('class="plotly-graph-div"') == len(figures)
