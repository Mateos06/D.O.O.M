"""Small UI helpers shared by pages."""

from __future__ import annotations

import streamlit as st
from pydantic import ValidationError

from doom.contracts import DoomValidationError
from ui import nav


def show_error(exc: DoomValidationError) -> None:
    st.error(exc.message)
    if exc.hint:
        st.caption(exc.hint)


def invalid_plan_message(exc: ValidationError) -> str:
    """Pydantic's errors as one readable sentence, without its "Value error, " prefix."""
    parts = []
    for err in exc.errors():
        msg = str(err.get("msg", "")).removeprefix("Value error, ")
        field = ".".join(str(x) for x in err.get("loc", ()))
        parts.append(f"{field}: {msg}" if field else msg)
    return "; ".join(parts)


def show_unexpected_error() -> None:
    """Message for a bug: the traceback goes to the server log, never to the page."""
    st.error("Something went wrong on this page. It's a bug in D.O.O.M., not your data.")
    st.caption(
        "Try again, or go back a step. If it keeps happening, report it with the steps "
        "that led here; the details are in the terminal that runs the app."
    )


def need_dataset() -> bool:
    """Show a pointer to the Dataset page and return False if no dataset is loaded."""
    if st.session_state.get("profile") is None:
        st.info("Load a dataset first.")
        nav.link("dataset", "Go to Dataset")
        return False
    return True
