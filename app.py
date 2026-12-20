"""D.O.O.M. Streamlit entry point: page setup and navigation (owner: Blevis, A-01, A-09).

Run with:  python -m streamlit run app.py
"""

import logging

import streamlit as st

from doom.contracts import DoomValidationError
from ui import nav as ui_nav
from ui import state
from ui.common import show_error, show_unexpected_error

st.set_page_config(page_title="D.O.O.M.", page_icon=":material/analytics:", layout="wide")

nav = st.navigation(ui_nav.build())
with st.sidebar:
    st.caption(state.llm_status())

# Safety net for every page (A-09). Streamlit's own stop and rerun signals are
# BaseExceptions, so they pass through untouched.
try:
    nav.run()
except DoomValidationError as exc:
    show_error(exc)
except Exception:
    logging.getLogger("doom").exception("Unhandled error on page %s", nav.title)
    show_unexpected_error()
