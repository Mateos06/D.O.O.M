"""Dataset page: upload, preview and dataset profiling."""

import streamlit as st

from doom.config import get_settings
from doom.contracts import DoomValidationError
from doom.data.loader import load_and_profile
from ui import nav, state
from ui.common import show_error

st.html(
    """
    <style>

    [data-testid="stMain"] {
        background: #090F0C;
        background-image: radial-gradient(
            ellipse at 50% 0%,
            #163322 0%,
            transparent 45%
        );
        color: #CCD5CE;
    }

    [data-testid="stMain"] .block-container {
    max-width: 1450px;
    padding-top: 5rem;
    padding-bottom: 3rem;
}

    [data-testid="stMain"] h1,
    [data-testid="stMain"] h2,
    [data-testid="stMain"] h3 {
        color: #E2EBE4;
        font-weight: 600;
    }

    [data-testid="stMain"] p {
        color: #CCD5CE;
    }

    .doom-brand {
        color: #E2EBE4;
        font-size: 26px;
        font-weight: 600;
        letter-spacing: 9px;
    }

    .doom-subtitle {
        color: #4DDA85;
        font-size: 11px;
        letter-spacing: 3px;
        margin-bottom: 16px;
    }

    .doom-divider {
        height: 1px;
        background: #294B36;
        margin-bottom: 28px;
    }

    .doom-hero {
        text-align: center;
        padding: 24px 12px;
    }

    .doom-hero h1 {
        font-size: 34px;
        margin-bottom: 12px;
    }

    .doom-hero p {
        color: #91AE99;
        font-size: 15px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            135deg,
            #17281D,
            #101A13
        );
        border: 1px solid #294B36;
        border-left: 3px solid #4DDA85;
        border-radius: 4px;
        padding: 22px;
    }

    [data-testid="stMetricLabel"] {
        color: #91AE99;
    }

    [data-testid="stMetricValue"] {
        color: #4DDA85;
        font-weight: 600;
    }

    [data-testid="stFileUploaderDropzone"] {
        background-color: #101D15;
        border: 1px dashed #4DDA85;
        border-radius: 6px;
        padding: 30px;
        min-height: 130px;
    }

    [data-testid="stMain"] button[kind="primary"] {
        background-color: #4DDA85;
        color: #090F0C;
        border: 1px solid #4DDA85;
        font-weight: 700;
        border-radius: 4px;
        min-height: 44px;
    }

    [data-testid="stMain"] button[kind="primary"]:hover {
        background-color: #83E9AC;
        color: #090F0C;
    }

    [data-testid="stMain"] button[kind="primary"]:disabled {
        background-color: #17281D;
        color: #71907B;
        border-color: #294B36;
    }

    [data-testid="stMain"] [data-testid="stDataFrame"] {
        border: 1px solid #294B36;
        border-radius: 4px;
    }

    [data-testid="stMain"] hr {
        border-color: #294B36;
    }

    [data-testid="stMain"]
    button[role="tab"][aria-selected="true"] {
        color: #4DDA85;
    }

    </style>

    <div class="doom-brand">D O O M</div>
    <div class="doom-subtitle">DATA INTELLIGENCE</div>
    <div class="doom-divider"></div>
    """
)


settings = get_settings()


def render_upload() -> None:
    """Display the upload widget and load the selected dataset."""

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        max_upload_size=settings.max_upload_mb,
        key="doom_dataset_upload",
        label_visibility="collapsed",
    )

    if st.button(
        "Load dataset",
        type="primary",
        width="stretch",
        disabled=uploaded_file is None,
        key="doom_load_dataset",
    ):
        try:
            with st.spinner("Processing dataset..."):
                df, profile = load_and_profile(
                    uploaded_file,
                    max_bytes=settings.max_upload_mb * 1024 * 1024,
                )

                previous_profile = state.get("profile")
                state.set_dataset(df, profile)

                if (
                    previous_profile is None
                    or previous_profile.dataset_hash != profile.dataset_hash
                ):
                    for key in (
                        "doom_eda_analysis",
                        "doom_eda_figures",
                        "doom_eda_chart_analysis",
                        "doom_eda_source",
                        "doom_preprocessing_draft",
                    ):
                        st.session_state.pop(key, None)

        except DoomValidationError as exc:
            show_error(exc)

        else:
            st.rerun()


df = state.get("df")
profile = state.get("profile")


# Empty state
if df is None or profile is None:
    left, center, right = st.columns([1, 1.8, 1])

    with center:
        st.markdown(
            """
            <div class="doom-hero">
                <h1>Import your dataset</h1>
                <p>
                    Load a CSV file to begin exploring your data.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.container(border=True):
            render_upload()

            st.caption(f"CSV files · Maximum {settings.max_upload_mb} MB")

    st.stop()


# Active dataset workspace
title_col, upload_col = st.columns([3, 1])

with title_col:
    st.title("Dataset")
    st.caption("Active dataset · Ready for analysis")

with upload_col, st.expander("Replace dataset"):
    render_upload()


# Dataset metrics
col1, col2, col3 = st.columns(3)

col1.metric("Observations", f"{profile.n_rows:,}")
col2.metric("Columns", profile.n_cols)
col3.metric("Duplicates", f"{profile.duplicates:,}")


st.divider()


# Dataset exploration
preview_tab, columns_tab, schema_tab, quality_tab = st.tabs(
    [
        "Data preview",
        "Column profile",
        "Feature groups",
        "Data quality",
    ]
)


with preview_tab:
    st.dataframe(
        df.head(50),
        hide_index=True,
        width="stretch",
        height=380,
    )

    st.caption("Showing up to 50 rows.")


with columns_tab:
    column_information = [
        {
            "Column": column,
            "Data type": profile.dtypes[column],
            "Missing values": profile.missing[column],
            "Unique values": profile.n_unique[column],
        }
        for column in profile.columns
    ]

    st.dataframe(
        column_information,
        hide_index=True,
        width="stretch",
        height=380,
    )


with schema_tab:
    groups = profile.feature_schema.model_dump()

    for feature_type, columns in groups.items():
        if columns:
            with st.container(border=True):
                st.markdown(f"**{feature_type.replace('_', ' ').title()}**")
                st.write(", ".join(columns))


with quality_tab:
    if profile.warnings:
        for warning in profile.warnings:
            st.warning(warning)
    else:
        st.success("No data quality warnings detected.")


st.divider()

nav.link("analysis", "Continue to Data analysis")
