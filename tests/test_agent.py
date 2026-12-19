"""Intent rules, planner and LLM layer (issues A-02, A-03)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from doom.agent import intent
from doom.agent.llm import AnthropicClient, LLMError, get_llm
from doom.agent.planner import interpret_question, proposed_features
from doom.config import Settings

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
