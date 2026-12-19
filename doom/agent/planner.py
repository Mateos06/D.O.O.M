"""Turn a question into a *draft* TaskPlan the user confirms (KB §3, §6).

Order of attempts:
1. Deterministic rules (``doom.agent.intent``).
2. If the rules can't settle the task or target, and an LLM is configured, ask it for
   ``{task, target}`` only, then validate the answer against the profile.
3. Otherwise return what we have plus questions for the user (the manual selector).

The draft is never executed here: ``execute_plan`` refuses unconfirmed plans.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from doom.agent import intent
from doom.agent.llm import LLMClient, LLMError
from doom.config import get_settings
from doom.contracts import DatasetProfile, TaskPlan


class PlanProposal(BaseModel):
    """A draft plan plus what still needs the user's decision."""

    plan: TaskPlan | None = None
    questions: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    target_candidates: list[str] = Field(default_factory=list)
    source: Literal["rules", "llm", "manual"] = "rules"

    @property
    def ready_to_confirm(self) -> bool:
        return self.plan is not None and not self.questions


_LLM_SYSTEM = (
    "You map a data-analysis question to one task for a CSV analysis tool. "
    "Tasks: statistics (describe or summarise data), classification (predict a category), "
    "regression (predict a number), unsupervised (find groups or structure), "
    "unclear (cannot tell). For classification and regression, the target must be one of "
    "the listed column names, spelled exactly; otherwise use null. Never invent columns."
)
_LLM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "task": {
            "type": "string",
            "enum": ["statistics", "classification", "regression", "unsupervised", "unclear"],
        },
        "target": {"type": ["string", "null"]},
        "reason": {"type": "string"},
    },
    "required": ["task", "target", "reason"],
    "additionalProperties": False,
}


def proposed_features(
    profile: DatasetProfile, target: str | None, task: str | None = None
) -> list[str]:
    """Columns the system proposes as inputs: usable features minus the target.

    For clustering, label-like columns (``class``, ``target``, ...) are left out too,
    unless that would leave nothing to cluster.
    """
    usable = [c for c in profile.feature_schema.usable_features() if c != target]
    if task == "unsupervised":
        labels = set(intent.label_like_columns(profile))
        kept = [c for c in usable if c not in labels]
        if kept:
            return kept
    return usable


def _llm_prompt(question: str, profile: DatasetProfile) -> str:
    # Metadata only: names, types and unique counts. Never rows.
    cols = "\n".join(
        f"- {c} (dtype {profile.dtypes.get(c, '?')}, {profile.n_unique.get(c, '?')} unique)"
        for c in profile.columns
    )
    return f"Columns:\n{cols}\n\nQuestion: {question}"


def _make_plan(task: str, target: str | None, question: str, source: str, seed: int) -> TaskPlan:
    return TaskPlan(
        task=task,  # type: ignore[arg-type]
        target=target if task in ("classification", "regression") else None,
        question=question,
        source=source,  # type: ignore[arg-type]
        random_state=seed,
    )


def _ask_llm(
    question: str, profile: DatasetProfile, llm: LLMClient, seed: int
) -> PlanProposal | None:
    try:
        ans = llm.complete_json(_LLM_SYSTEM, _llm_prompt(question, profile), _LLM_SCHEMA)
    except LLMError:
        return None
    task, target = ans.get("task"), ans.get("target")
    if task not in ("statistics", "classification", "regression", "unsupervised"):
        return None
    note = f"Suggested by {llm.name}: {ans.get('reason', '').strip()}".strip()
    if task in ("classification", "regression"):
        if target not in profile.columns:
            return PlanProposal(
                questions=["Which column should be predicted?"],
                notes=[
                    f"The language model named a column that doesn't exist ({target!r}); "
                    "it was ignored."
                ],
                target_candidates=intent.suggest_targets(profile),
                source="llm",
            )
        kind = intent.target_kind(profile, target, task)
        if kind == "invalid":
            return PlanProposal(
                questions=[
                    f"'{target}' can't be predicted (ID, text or constant column). "
                    "Which column should be predicted?"
                ],
                target_candidates=intent.suggest_targets(profile),
                source="llm",
            )
    try:
        plan = _make_plan(task, target, question, "llm", seed)
    except ValidationError:
        return None
    return PlanProposal(plan=plan, notes=[note], source="llm")


def _clustering_proposal(
    question: str, profile: DatasetProfile, named: str | None, seed: int
) -> PlanProposal:
    """A clustering plan that leaves label-like columns (and a column the question named)
    out of the features, and says which ones."""
    features = proposed_features(profile, None, "unsupervised")
    if named in features and len(features) > 1:
        features = [c for c in features if c != named]
    usable = profile.feature_schema.usable_features()
    left_out = [c for c in profile.columns if c in usable and c not in features]
    plan = _make_plan("unsupervised", None, question, "rules", seed)
    notes: list[str] = []
    if left_out:
        plan = plan.model_copy(update={"features": features})
        names = ", ".join(f"'{c}'" for c in left_out)
        notes.append(
            f"Left out of the clustering: {names}. "
            + ("It looks" if len(left_out) == 1 else "They look")
            + " like a label, and clustering on the answer would make the groups echo it. "
            "Add it back under Input columns if you want it included."
        )
    return PlanProposal(plan=plan, notes=notes, source="rules")


def interpret_question(
    question: str, profile: DatasetProfile, llm: LLMClient | None = None
) -> PlanProposal:
    """Draft a TaskPlan for ``question``. The result always needs the user's confirmation."""
    seed = get_settings().seed
    question = (question or "").strip()
    if not question:
        return PlanProposal(
            questions=["What would you like to know about this dataset?"],
            target_candidates=intent.suggest_targets(profile),
            source="manual",
        )

    it = intent.recognise(question, profile)

    # Unsupervised and statistics need no target.
    if it.modality == "unsupervised":
        return _clustering_proposal(question, profile, it.target, seed)
    if it.modality == "statistics":
        return PlanProposal(
            plan=_make_plan("statistics", None, question, "rules", seed), source="rules"
        )

    # Predictive (or unclear but a column was named).
    if it.modality == "predictive" or it.target:
        if it.target:
            kind = intent.target_kind(profile, it.target, it.task_hint)
            if kind in ("classification", "regression"):
                plan = _make_plan(kind, it.target, question, "rules", seed)
                return PlanProposal(plan=plan, source="rules")
            if kind == "ambiguous":
                plan = _make_plan("regression", it.target, question, "rules", seed)
                n = profile.n_unique.get(it.target)
                return PlanProposal(
                    plan=plan,
                    questions=[
                        f"'{it.target}' is a whole number with only {n} distinct "
                        "values. Treat it as a number to estimate (regression) or as "
                        "categories to predict (classification)?"
                    ],
                    source="rules",
                )
            # invalid target named
            return PlanProposal(
                questions=[
                    f"'{it.target}' can't be predicted (ID, text, date or constant "
                    "column). Which column should be predicted?"
                ],
                target_candidates=intent.suggest_targets(profile),
                source="rules",
            )
        if len(it.target_candidates) > 1:
            return PlanProposal(
                questions=[
                    "Your question mentions several columns. Which one should be predicted?"
                ],
                target_candidates=it.target_candidates,
                source="rules",
            )

    # Rules couldn't settle it: try the LLM if there is one.
    if llm is not None:
        proposal = _ask_llm(question, profile, llm, seed)
        if proposal is not None:
            return proposal

    if it.modality == "predictive":
        return PlanProposal(
            questions=["Which column should be predicted?"],
            target_candidates=intent.suggest_targets(profile),
            source="rules",
        )
    return PlanProposal(
        questions=[
            "I couldn't tell what kind of analysis you want. Pick one: describe the "
            "data, predict a column, or find groups."
        ],
        target_candidates=intent.suggest_targets(profile),
        source="manual",
    )
