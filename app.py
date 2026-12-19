"""D.O.O.M. Streamlit entry point: page setup and navigation (owner: Blevis, A-01).

Run with:  python -m streamlit run app.py
"""

import streamlit as st

from ui import nav as ui_nav
from ui import state

st.set_page_config(page_title="D.O.O.M.", page_icon=":material/analytics:", layout="wide")

nav = st.navigation(ui_nav.build())
with st.sidebar:
    st.caption(state.llm_status())
nav.run()
