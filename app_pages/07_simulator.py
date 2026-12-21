"""What-if page: change inputs, see how the model's prediction moves (owner: Blevis, A-06)."""

import pandas as pd
import streamlit as st

from doom.contracts import DoomValidationError, ExperimentResult
from doom.decision.simulator import CAUSAL_CAVEAT, default_base_row, simulate
from ui import nav, state
from ui.common import need_dataset, show_error


def _shown(value, digits: int = 5, sign: str = "") -> str:
    """A prediction as text: numbers rounded for reading, class labels as they are."""
    if isinstance(value, float):
        whole = abs(value) >= 10 ** (digits - 1)  # "12,346", never "1.23e+04"
        return f"{value:{sign},.0f}" if whole else f"{value:{sign},.{digits}g}"
    return str(value)


st.title("What-if")
if not need_dataset():
    st.stop()

analysis = state.get("analysis")
result = analysis.results if analysis else None
if not isinstance(result, ExperimentResult) or result.fitted_pipeline is None:
    st.info(
        "Run a classification or regression analysis first. The what-if tool uses the "
        "model trained there."
    )
    nav.link("assistant", "Go to Assistant")
    st.stop()

df = state.get("df")
features = result.feature_names or analysis.plan.features or []
if not features:
    st.error("The trained model didn't report its input columns, so it can't be simulated.")
    st.stop()

if state.get("sim_base") is None:
    st.session_state["sim_base"] = default_base_row(df, features)
base = state.get("sim_base")

st.write(
    f"Start from a typical row (medians and most common values), change some inputs, "
    f"and compare the predicted **{analysis.plan.target}**."
)
st.button("Reset to the typical row", on_click=state.new_sim_form)

changes = {}
cols = st.columns(3)
for i, f in enumerate(features):
    col = cols[i % 3]
    value = base[f]
    cats = result.feature_categories.get(f)
    if cats:
        options = list(cats)
        changes[f] = col.selectbox(
            f,
            options,
            index=options.index(str(value)) if str(value) in options else 0,
            key=state.sim_key(f),
        )
    elif isinstance(value, bool):
        changes[f] = col.checkbox(f, value=value, key=state.sim_key(f))
    elif isinstance(value, (int, float)):
        lo, hi = result.feature_ranges.get(f, (None, None))
        changes[f] = col.number_input(
            f,
            value=float(value),
            key=state.sim_key(f),
            format="%g",
            help=f"Training range: {lo:g} to {hi:g}" if lo is not None else None,
        )
    else:
        changes[f] = col.text_input(
            f, value="" if value is None else str(value), key=state.sim_key(f)
        )

try:
    pred = simulate(
        result.fitted_pipeline,
        base,
        changes,
        feature_names=features,
        feature_ranges=result.feature_ranges,
        feature_categories=result.feature_categories,
    )
except DoomValidationError as exc:
    show_error(exc)
    st.stop()

st.subheader("Prediction")
m1, m2 = st.columns(2)
m1.metric("Typical row", _shown(pred.base_prediction))
delta = _shown(pred.difference, 3, "+") if pred.difference else None  # no arrow for "+0"
m2.metric("Your scenario", _shown(pred.simulated_prediction), delta=delta)
if pred.changed_features:
    st.caption("Changed: " + ", ".join(pred.changed_features))

if pred.base_probabilities and pred.simulated_probabilities:
    probs = pd.DataFrame(
        {"Typical row": pred.base_probabilities, "Your scenario": pred.simulated_probabilities}
    )
    st.bar_chart(probs, stack=False, horizontal=True)

for w in pred.warnings:
    st.warning(w)
st.info(CAUSAL_CAVEAT)
