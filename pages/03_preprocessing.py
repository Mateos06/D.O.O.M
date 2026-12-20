"""Preprocessing page: feature selection and preprocessing settings."""

import streamlit as st

from doom.contracts import (
    DoomValidationError,
    PreprocessSettings,
)
from doom.data import build_preprocessor
from ui import nav, state
from ui.common import need_dataset, show_error

# D.O.O.M. visual identity
st.html(
    """
    <style>
    [data-testid="stMain"] {
        background: radial-gradient(
            ellipse at 65% 0%,
            #152D20 0%,
            #0D140F 55%
        );
    }

    [data-testid="stMain"] .block-container {
        max-width: 1450px;
        padding-top: 5rem;
    }

    .doom-brand {
        font-size: 30px;
        font-weight: 700;
        letter-spacing: 12px;
        color: #E0EBE3;
    }

    .doom-subtitle {
        font-size: 11px;
        letter-spacing: 5px;
        color: #4DDA85;
        margin-top: 8px;
    }

    .doom-divider {
        height: 1px;
        background: #294536;
        margin-top: 20px;
        margin-bottom: 30px;
    }

    [data-testid="stMetric"] {
        background: linear-gradient(
            145deg,
            #1B3023,
            #121D16
        );
        border: 1px solid #315942;
        border-radius: 10px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #E0EBE3;
        font-weight: 600;
    }

    [data-testid="stMetricLabel"] {
        color: #8AB49A;
    }

    [data-testid="stCheckbox"] {
        background: #16241C;
        border: 1px solid #294536;
        border-radius: 7px;
        padding: 10px;
        margin-bottom: 6px;
    }

    [data-testid="stCheckbox"]:hover {
        background: #20382A;
        border-color: #4DDA85;
    }
    </style>

    <div class="doom-brand">D O O M</div>
    <div class="doom-subtitle">DATA INTELLIGENCE</div>
    <div class="doom-divider"></div>
    """
)

st.title("Preprocessing")

st.caption("Configure how your data is prepared for machine learning.")

# Check whether a dataset is available
if not need_dataset():
    st.stop()

profile = state.get("profile")
schema = profile.feature_schema
dataset_hash = profile.dataset_hash

# Feature overview
col1, col2, col3 = st.columns(3)

col1.metric(
    "Numerical features",
    len(schema.numeric),
)

col2.metric(
    "Categorical features",
    len(schema.categorical),
)

col3.metric(
    "Boolean features",
    len(schema.boolean),
)

st.divider()

# Load a previously validated configuration
draft = state.get("doom_preprocessing_draft")

# Discard configurations belonging to another dataset
if draft is not None and draft["dataset_hash"] != dataset_hash:
    st.session_state.pop("doom_preprocessing_draft", None)
    draft = None

default_settings = draft["settings"] if draft else PreprocessSettings()

default_schema = draft["schema"] if draft else schema

# Preprocessing configuration
with st.form(f"doom_preprocessing_{dataset_hash}"):
    left, right = st.columns(2)

    # Numerical preprocessing
    with left, st.container(border=True):
        st.subheader("Numerical features")

        numeric_impute = st.selectbox(
            "Missing value strategy",
            ["median", "mean"],
            index=["median", "mean"].index(default_settings.numeric_impute),
            format_func=str.capitalize,
            key=f"numeric_impute_{dataset_hash}",
        )

        scale = st.toggle(
            "Standard scaling",
            value=default_settings.scale,
            key=f"scale_{dataset_hash}",
        )

        st.caption("Standard scaling uses the training data's mean and standard deviation.")

    # Categorical preprocessing
    with right, st.container(border=True):
        st.subheader("Categorical features")

        categorical_impute = st.selectbox(
            "Categorical missing values",
            ["missing", "most_frequent"],
            index=["missing", "most_frequent"].index(default_settings.categorical_impute),
            format_func=lambda value: {
                "missing": "Missing category",
                "most_frequent": "Most frequent",
            }[value],
            key=f"categorical_impute_{dataset_hash}",
        )

        st.write("One-hot encoding")

        st.caption("Unknown categories are handled automatically.")

    st.divider()

    # Feature selection
    st.subheader("Feature selection")

    st.caption("Check or uncheck the features you want to include.")

    selected_features = {}

    feature_groups = [
        ("Numerical columns", "numeric", schema.numeric),
        ("Categorical columns", "categorical", schema.categorical),
        ("Boolean columns", "boolean", schema.boolean),
    ]

    for title, group, available in feature_groups:
        selected_features[group] = []

        # Hide empty feature groups
        if not available:
            continue

        with st.container(border=True):
            st.markdown(f"**{title}**")

            columns = st.columns(3)

            defaults = getattr(default_schema, group)

            for index, feature in enumerate(available):
                checked = columns[index % 3].checkbox(
                    feature,
                    value=feature in defaults,
                    key=f"feature_{dataset_hash}_{group}_{index}",
                )

                if checked:
                    selected_features[group].append(feature)

    numeric_features = selected_features["numeric"]
    categorical_features = selected_features["categorical"]
    boolean_features = selected_features["boolean"]

    submitted = st.form_submit_button(
        "Validate configuration",
        width="stretch",
        type="primary",
    )

# Validate the preprocessing configuration
if submitted:
    settings = PreprocessSettings(
        numeric_impute=numeric_impute,
        categorical_impute=categorical_impute,
        scale=scale,
    )

    selected_schema = schema.model_copy(
        update={
            "numeric": numeric_features,
            "categorical": categorical_features,
            "boolean": boolean_features,
            "excluded": [
                *schema.excluded,
                *[column for column in schema.numeric if column not in numeric_features],
                *[column for column in schema.categorical if column not in categorical_features],
                *[column for column in schema.boolean if column not in boolean_features],
            ],
        }
    )

    try:
        build_preprocessor(
            selected_schema,
            settings,
        )

    except DoomValidationError as exc:
        show_error(exc)

    else:
        draft = {
            "dataset_hash": dataset_hash,
            "settings": settings,
            "schema": selected_schema,
        }

        st.session_state["doom_preprocessing_draft"] = draft

        st.success("Preprocessing configuration validated successfully.")

st.divider()

# Automatically excluded features
with st.expander("Automatically excluded columns"):
    st.write(
        "ID-like columns:",
        schema.id_like or "None",
    )

    st.write(
        "Text columns:",
        schema.text or "None",
    )

    st.write(
        "Datetime columns:",
        schema.datetime or "None",
    )

    st.write(
        "Other excluded columns:",
        schema.excluded or "None",
    )

# Display the last validated configuration
if draft is not None:
    st.subheader("Validated configuration")

    validated_settings = draft["settings"]
    validated_schema = draft["schema"]

    with st.container(border=True):
        config1, config2, config3 = st.columns(3)

        config1.metric(
            "Selected features",
            len(validated_schema.usable_features()),
        )

        config2.metric(
            "Numeric imputation",
            validated_settings.numeric_impute.capitalize(),
        )

        config3.metric(
            "Standard scaling",
            "Enabled" if validated_settings.scale else "Disabled",
        )

        st.write("**Selected columns**")

        for feature in validated_schema.usable_features():
            st.write(f"- {feature}")

        with st.expander("Configuration details"):
            st.json(validated_settings.model_dump())

    st.info(
        "This configuration is saved as a draft. "
        "It is not yet applied automatically to model experiments."
    )

st.caption(
    "Preprocessing transformations must be fitted on training "
    "data only. The original dataset remains unchanged."
)

st.divider()

nav.link("analysis", "Back to data analysis")
nav.link("assistant", "Continue to Assistant")
