"""D.O.O.M. Streamlit entry point: page setup and navigation (owner: Blevis, A-01).

Run with:  python -m streamlit run app.py
"""

import streamlit as st

from ui import state

st.set_page_config(page_title="D.O.O.M.", page_icon=":material/analytics:", layout="wide")

pages = {
    "Start": [
        st.Page("pages/00_overview.py", title="Overview", icon=":material/home:", default=True),
        st.Page("pages/06_assistant.py", title="Assistant", icon=":material/chat:"),
    ],
    "Data": [
        st.Page("pages/01_dataset.py", title="Dataset", icon=":material/upload:"),
        st.Page("pages/02_analysis.py", title="Data analysis", icon=":material/query_stats:"),
        st.Page("pages/03_preprocessing.py", title="Preprocessing", icon=":material/tune:"),
    ],
    "Models": [
        st.Page("pages/04_model_arena.py", title="Model arena", icon=":material/leaderboard:"),
        st.Page("pages/05_clusters.py", title="Cluster explorer", icon=":material/scatter_plot:"),
    ],
    "Decide": [
        st.Page("pages/07_simulator.py", title="What-if", icon=":material/science:"),
        st.Page("pages/08_reports.py", title="Reports", icon=":material/description:"),
    ],
}

nav = st.navigation(pages)
with st.sidebar:
    st.caption(state.llm_status())
nav.run()
