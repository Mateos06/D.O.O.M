"""Intent rules, planner, LLM layer and saved experiments (issues A-02, A-03, S-05)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from doom.agent import experiments, intent
from doom.agent.experiments import (
    FORMAT_VERSION,
    compare,
    load_experiment,
    rerun_experiment,
    restore_experiment,
    save_experiment,
)
from doom.agent.llm import AnthropicClient, LLMError, get_llm
from doom.agent.orchestrator import execute_plan
from doom.agent.planner import interpret_question, proposed_features
from doom.config import Settings
from doom.contracts import DoomValidationError, StatisticsResult, TaskPlan
from tests.conftest import make_profile

# (question, profile fixture, expected outcome, expected target)
# Outcomes: a task name = ready-to-confirm plan; "ambiguous" = plan + a question for the
# user; "ask" = no plan, the user must choose.
CASES = [
    ("Predict the wine class based on its chemical properties.", "wine", "classification", "class"),
    ("Which class does a wine belong to?", "wine", "classification", "class"),
    ("Describe the dataset", "wine", "statistics", None),
    (
        "Show me the distribution of alcohol and the correlation between features",
        "wine",
        "statistics",
        None,
    ),
    ("Are there natural groups of wines?", "wine", "unsupervised", None),
    ("Cluster the wines into segments", "wine", "unsupervised", None),
    ("Can you classify wines by their chemistry?", "wine", "ask", None),
    ("Estimate proline from the other measurements", "wine", "regression", "proline"),
    ("Predict alcohol content", "wine", "regression", "alcohol"),
    ("What are the summary statistics?", "wine", "statistics", None),
    ("Find hidden structure with PCA", "wine", "unsupervised", None),
    ("Is there missing data or outliers?", "wine", "statistics", None),
    ("How does color_intensity relate to hue?", "wine", "statistics", None),
    ("Predict the quality of the wine", "quality", "ambiguous", "quality"),
    ("Predict the quality score from the chemistry", "quality", "regression", "quality"),
    ("Classify wines into quality levels", "quality", "classification", "quality"),
    ("How much alcohol does a wine have given its density?", "quality", "ask", None),
    ("Group wines with similar chemistry", "quality", "unsupervised", None),
    ("Summarise residual sugar", "quality", "statistics", None),
    ("What drives quality? Build a model", "quality", "ambiguous", "quality"),
    ("Predict whether a customer churned", "customers", "classification", "churned"),
    ("Predict churned using customer_id and age", "customers", "classification", "churned"),
    ("Estimate monthly spend", "customers", "regression", "monthly_spend"),
    ("Predict customer_id", "customers", "ask", None),
    ("Forecast income", "customers", "regression", "income"),
    ("Segment our customers", "customers", "unsupervised", None),
    ("Which plan will a customer choose?", "customers", "classification", "plan"),
    ("Predict signup_date", "customers", "ask", None),
    ("Tell me something", "customers", "ask", None),
    ("Predict age from income and plan", "customers", "regression", "age"),
    ("What is the average income per plan?", "customers", "statistics", None),
    ("", "customers", "ask", None),
    ("Predict something", "customers", "ask", None),
    ("Will this customer churn?", "customers", "ask", None),
]


def _outcome(proposal) -> tuple[str, str | None]:
    if proposal.plan is None:
        return "ask", None
    if proposal.questions:
        return "ambiguous", proposal.plan.target
    return proposal.plan.task, proposal.plan.target


@pytest.mark.parametrize(("question", "which", "expected", "target"), CASES)
def test_question_set(question, which, expected, target, request):
    profile = request.getfixturevalue(f"{which}_profile")
    got = _outcome(interpret_question(question, profile))
    assert got == (expected, target)


def test_question_set_is_large_enough():
    assert len(CASES) >= 30
    assert {c[2] for c in CASES} >= {
        "statistics",
        "classification",
        "regression",
        "unsupervised",
        "ask",
        "ambiguous",
    }


def test_plans_are_drafts(wine_profile):
    p = interpret_question("Predict the wine class", wine_profile)
    assert p.plan is not None and p.plan.confirmed is False
    assert p.plan.models == ["logistic_regression", "decision_tree"]
    assert p.plan.metric == "macro_f1"


def test_ask_offers_candidates(wine_profile):
    p = interpret_question("Can you classify wines by their chemistry?", wine_profile)
    assert p.target_candidates[0] == "class"


def test_invalid_targets(customers_profile):
    assert intent.target_kind(customers_profile, "customer_id") == "invalid"
    assert intent.target_kind(customers_profile, "signup_date") == "invalid"
    assert intent.target_kind(customers_profile, "no_such_column") == "invalid"


def test_proposed_features_exclude_target_and_ids(customers_profile):
    feats = proposed_features(customers_profile, "churned")
    assert "churned" not in feats and "customer_id" not in feats
    assert "signup_date" not in feats and "income" in feats


# --- LLM path ------------------------------------------------------------------------------


class FakeLLM:
    name = "fake"

    def __init__(self, answer=None, error=False):
        self.answer, self.error, self.calls = answer, error, []

    def complete_json(self, system, user, schema):
        self.calls.append(user)
        if self.error:
            raise LLMError("boom")
        return self.answer


def test_llm_used_only_when_rules_fail(wine_profile):
    llm = FakeLLM({"task": "classification", "target": "class", "reason": "x"})
    interpret_question("Predict the wine class", wine_profile, llm)
    assert llm.calls == []  # rules settled it


def test_llm_fills_gap(customers_profile):
    llm = FakeLLM({"task": "classification", "target": "churned", "reason": "churn means it"})
    p = interpret_question("Will this customer churn?", customers_profile, llm)
    assert p.source == "llm" and p.plan.task == "classification" and p.plan.target == "churned"
    assert not p.plan.confirmed


def test_llm_invented_target_rejected(customers_profile):
    llm = FakeLLM({"task": "classification", "target": "will_churn", "reason": "x"})
    p = interpret_question("Will this customer churn?", customers_profile, llm)
    assert p.plan is None and "doesn't exist" in p.notes[0]


def test_llm_failure_falls_back(customers_profile):
    p = interpret_question("Will this customer churn?", customers_profile, FakeLLM(error=True))
    assert p.plan is None and p.questions


def test_llm_prompt_has_no_rows(customers_df, customers_profile):
    llm = FakeLLM({"task": "unclear", "target": None, "reason": ""})
    interpret_question("Will this customer churn?", customers_profile, llm)
    prompt = llm.calls[0]
    assert "C0001" not in prompt and str(customers_df["income"].iloc[0]) not in prompt


def test_get_llm_defaults_off():
    assert get_llm(Settings()) == (None, None)


def test_get_llm_unknown_provider():
    client, problem = get_llm(Settings(llm_provider="nope"))
    assert client is None and "Unknown" in problem


def _fake_anthropic(text=None, stop="end_turn", raises=None):
    def create(**kwargs):
        create.kwargs = kwargs
        if raises:
            raise raises
        content = [SimpleNamespace(type="text", text=text)] if text is not None else []
        return SimpleNamespace(stop_reason=stop, content=content)

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create))), create


def test_anthropic_adapter_parses_json():
    client, create = _fake_anthropic('{"task": "statistics"}')
    llm = AnthropicClient(client=client)
    assert llm.complete_json("s", "u", {"type": "object"}) == {"task": "statistics"}
    assert create.kwargs["model"] == "claude-opus-5-5"
    assert create.kwargs["output_config"]["format"]["type"] == "json_schema"
    assert create.kwargs["fallbacks"] == "default"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text": '{"a": 1}', "stop": "refusal"},
        {"text": "not json"},
        {"text": "[1, 2]"},
        {"text": None},
        {"raises": RuntimeError("network down")},
    ],
)
def test_anthropic_adapter_errors(kwargs):
    client, _ = _fake_anthropic(**kwargs)
    with pytest.raises(LLMError):
        AnthropicClient(client=client).complete_json("s", "u", {})


# --- Clustering leaves label-like columns out (regression: `class` was clustered) -----------


def test_label_like_columns_match_whole_words_only(wine_profile, customers_profile):
    assert intent.label_like_columns(wine_profile) == ["class"]
    # "churned" and "plan" are not label words; "y" must not match words like "year".
    assert intent.label_like_columns(customers_profile) == []


def test_clustering_plan_leaves_out_the_label_column(wine_profile):
    proposal = interpret_question("Are there natural groups of wines?", wine_profile)
    plan = proposal.plan
    assert plan.task == "unsupervised" and plan.target is None
    assert plan.features is not None and "class" not in plan.features
    assert len(plan.features) == 13
    assert any("'class'" in note for note in proposal.notes)
    assert proposal.ready_to_confirm


def test_clustering_plan_leaves_out_a_column_the_question_names(customers_profile):
    proposal = interpret_question("Segment our customers by monthly_spend", customers_profile)
    assert proposal.plan.task == "unsupervised"
    assert "monthly_spend" not in proposal.plan.features
    assert any("'monthly_spend'" in note for note in proposal.notes)


def test_clustering_plan_without_labels_keeps_all_features(customers_profile):
    proposal = interpret_question("Segment our customers", customers_profile)
    assert proposal.plan.features is None
    assert proposal.notes == []


def test_proposed_features_for_clustering(wine_profile):
    assert "class" in proposed_features(wine_profile, None)
    assert "class" not in proposed_features(wine_profile, None, "unsupervised")


def test_proposed_features_keeps_labels_if_nothing_else_is_left():
    import pandas as pd

    from tests.conftest import make_profile

    profile = make_profile(pd.DataFrame({"label": [1, 2, 3], "target": [3, 1, 2]}))
    assert proposed_features(profile, None, "unsupervised") == ["label", "target"]


# ---------------------------------------------------------------------------
# S-05: save and reload experiments
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def wine_runs(wine_df, wine_profile):
    """Real engine runs on Wine: classification and clustering (label left out)."""
    feats = [c for c in wine_df.columns if c != "class"]
    plans = {
        "classification": TaskPlan(task="classification", target="class", confirmed=True),
        "unsupervised": TaskPlan(task="unsupervised", features=feats, confirmed=True),
    }
    return {task: execute_plan(wine_df, plan, wine_profile) for task, plan in plans.items()}


def _raw(analysis) -> dict:
    return json.loads(save_experiment(analysis))


def _bytes(raw: dict) -> bytes:
    return json.dumps(raw).encode("utf-8")


def test_save_load_round_trip(wine_runs):
    analysis = wine_runs["classification"]
    assert analysis.status != "error", analysis.error
    data = save_experiment(analysis)
    raw = json.loads(data)
    assert raw["format"] == FORMAT_VERSION
    assert raw["dataset_hash"] == analysis.profile.dataset_hash
    assert (raw["n_rows"], raw["n_cols"]) == (178, 14)
    assert "fitted_pipeline" not in raw["analysis"]["results"]
    saved = load_experiment(data)
    assert saved.plan == analysis.plan
    assert saved.analysis.model_dump() == analysis.model_dump()
    assert saved.analysis.results.fitted_pipeline is None


def test_save_load_round_trip_clustering(wine_runs):
    analysis = wine_runs["unsupervised"]
    saved = load_experiment(save_experiment(analysis))
    assert saved.analysis.model_dump() == analysis.model_dump()
    assert saved.analysis.results.k == analysis.results.k  # int keys survive JSON


def test_round_trip_keeps_nan(wine_df, wine_profile):
    stats = StatisticsResult(summary={"alcohol": {"mean": 13.0, "skew": float("nan")}})
    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"statistics": lambda d, p: stats})
    saved = load_experiment(save_experiment(analysis))
    skew = saved.analysis.results.summary["alcohol"]["skew"]
    assert skew != skew  # NaN, not null and not a validation error


def test_save_refuses_failed_analysis(wine_df, wine_profile):
    plan = TaskPlan(task="classification", target="class", confirmed=True)
    failed = execute_plan(wine_df, plan, wine_profile, engines={"classification": lambda d, p: 1})
    assert failed.status == "error"
    with pytest.raises(DoomValidationError):
        save_experiment(failed)


@pytest.mark.parametrize(
    "data",
    [
        b"not json at all {",
        b"\xff\xfe\x00binary",
        b"[1, 2, 3]",
        b'{"format": "doom-experiment/1"}',
    ],
    ids=["bad-json", "not-utf8", "not-an-object", "missing-fields"],
)
def test_load_rejects_invalid_files(data):
    with pytest.raises(DoomValidationError) as exc:
        load_experiment(data)
    assert exc.value.hint


def test_load_rejects_wrong_version(wine_runs):
    raw = _raw(wine_runs["classification"])
    raw["format"] = "doom-experiment/99"
    with pytest.raises(DoomValidationError, match="Unsupported experiment format"):
        load_experiment(_bytes(raw))


def test_load_rejects_tampered_schema(wine_runs):
    raw = _raw(wine_runs["classification"])
    raw["analysis"]["results"]["holdout_metrics"]["macro_f1"] = "excellent"
    with pytest.raises(DoomValidationError, match="damaged or was edited"):
        load_experiment(_bytes(raw))
    raw = _raw(wine_runs["classification"])
    raw["analysis"]["results"]["run_this"] = "import os"
    with pytest.raises(DoomValidationError, match="damaged or was edited"):
        load_experiment(_bytes(raw))
    raw = _raw(wine_runs["classification"])
    raw["dataset_hash"] = "0" * 16  # no longer matches the saved profile
    with pytest.raises(DoomValidationError, match="damaged or was edited"):
        load_experiment(_bytes(raw))


def test_load_rejects_unconfirmed_plan(wine_runs):
    raw = _raw(wine_runs["classification"])
    raw["plan"]["confirmed"] = False
    raw["analysis"]["plan"]["confirmed"] = False
    with pytest.raises(DoomValidationError, match="never confirmed"):
        load_experiment(_bytes(raw))


def test_load_rejects_oversized_file(wine_runs):
    data = save_experiment(wine_runs["classification"])
    with pytest.raises(DoomValidationError, match="MB"):
        load_experiment(data, max_bytes=len(data) - 1)
    with pytest.raises(DoomValidationError, match="MB"):
        load_experiment(b" " * (experiments.MAX_EXPERIMENT_BYTES + 1))


def test_rerun_refuses_other_dataset(wine_runs, wine_df):
    saved = load_experiment(save_experiment(wine_runs["classification"]))
    other = wine_df.head(150)
    with pytest.raises(DoomValidationError, match="not the one") as exc:
        rerun_experiment(saved, other, make_profile(other))
    assert "178 rows" in exc.value.hint


@pytest.mark.parametrize("task", ["classification", "unsupervised"])
def test_rerun_reproduces_saved_metric_exactly(wine_runs, wine_df, wine_profile, task):
    analysis = wine_runs[task]
    restored = restore_experiment(save_experiment(analysis), wine_df, wine_profile)
    check = restored.check
    assert check.reproduced and check.identical_results, check
    assert check.difference == 0.0
    if task == "classification":
        assert check.metric == "macro_f1"
        assert check.saved_value == analysis.results.holdout_metrics["macro_f1"]
        assert restored.analysis.results.fitted_pipeline is not None  # usable by what-if
    else:
        assert check.metric == "silhouette"
        assert check.saved_value == analysis.results.silhouette_by_k[analysis.results.k]
    assert check.message.startswith("Reproduced exactly")


def test_compare_reports_a_difference(wine_runs, wine_df, wine_profile):
    raw = _raw(wine_runs["classification"])
    raw["analysis"]["results"]["holdout_metrics"]["macro_f1"] = 0.5
    saved = load_experiment(_bytes(raw))
    check = compare(saved, rerun_experiment(saved, wine_df, wine_profile))
    assert not check.reproduced and not check.identical_results
    assert check.saved_value == 0.5
    assert check.difference == pytest.approx(check.rerun_value - 0.5)
    assert check.message.startswith("Not reproduced")


def test_restore_statistics_reproduces(wine_df, wine_profile):
    from doom.data import run_statistics

    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"statistics": run_statistics})
    restored = restore_experiment(save_experiment(analysis), wine_df, wine_profile)
    assert restored.check.reproduced and restored.check.metric == "summary statistics"


def test_experiments_module_never_unpickles_or_evaluates():
    import ast

    tree = ast.parse(Path(experiments.__file__).read_text(encoding="utf-8"))
    imported = {
        alias.name.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.Import | ast.ImportFrom)
        for alias in node.names
    } | {
        node.module.split(".")[0]
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    called = {
        node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert not imported & {"pickle", "joblib", "dill", "cloudpickle", "marshal", "shelve"}
    assert not called & {"eval", "exec", "compile", "__import__"}


def test_restored_experiment_offers_its_plan_as_a_draft(wine_df, wine_profile):
    """The saved plan comes back unconfirmed, so a UI can show it for editing."""
    plan = TaskPlan(task="classification", target="class", cv_folds=3, confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile)
    restored = restore_experiment(save_experiment(analysis), wine_df, wine_profile)
    draft = restored.proposal.plan
    assert draft is not None and draft.confirmed is False
    assert draft.model_copy(update={"confirmed": True}) == plan
    assert restored.proposal.ready_to_confirm
    assert restored.analysis.plan.confirmed  # the re-run itself used the confirmed plan


@pytest.mark.parametrize(
    ("metric", "text"),
    [
        ("accuracy", "an accuracy"),
        ("r2", "an R²"),
        ("macro_f1", "a macro-F1"),
        ("mae", "a mean absolute error (MAE)"),
    ],
)
def test_metric_with_article(metric, text):
    """Regression: the summary said 'it scored a accuracy of 92.6%'."""
    from doom.agent.explanations import metric_with_article

    assert metric_with_article(metric) == text


def test_suggested_targets_match_label_words_whole():
    """'year' and 'yield_kg' start with "y" but aren't labels; 'classes' and 'y' are."""
    from doom.agent.intent import suggest_targets
    from doom.data import profile_dataset

    crops = pd.DataFrame(
        {
            "year": range(2000, 2030),
            "yield_kg": [1.5 * i for i in range(30)],
            "rainfall": [float(i % 7) for i in range(30)],
            "price": [2.0 * i for i in range(30)],
        }
    )
    assert suggest_targets(profile_dataset(crops)) == ["price", "rainfall", "yield_kg"]
    labelled = pd.DataFrame(
        {"x": range(30), "classes": [i % 3 for i in range(30)], "y": [0, 1] * 15}
    )
    assert suggest_targets(profile_dataset(labelled))[:2] == ["classes", "y"]


@pytest.mark.parametrize(
    ("question", "target"),
    [
        ("Predict the цена", "цена"),
        ("Predict вес from the other columns", "вес"),
        ("Predict të_ardhurat", "të_ardhurat"),
        ("Estimate the çmimi", "çmimi"),
    ],
)
def test_questions_find_columns_named_in_any_alphabet(question, target):
    from doom.data import profile_dataset

    df = pd.DataFrame(
        {
            "цена": [float(i) for i in range(40)],
            "вес": [i * 1.5 for i in range(40)],
            "të_ardhurat": [i * 2.5 for i in range(40)],
            "çmimi": [i * 0.5 for i in range(40)],
            "qyteti": ["a", "b"] * 20,
        }
    )
    proposal = interpret_question(question, profile_dataset(df))
    assert proposal.plan is not None and proposal.plan.target == target
