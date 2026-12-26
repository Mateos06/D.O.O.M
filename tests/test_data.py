"""Unit tests for the Data Intelligence Engine."""

import pandas as pd
import pytest

from doom.config import Settings
from doom.contracts import DoomValidationError, TaskPlan
from doom.data import (
    leakage_warnings,
    load_csv,
    profile_dataset,
    run_statistics,
    validate_dataset,
)


def test_comma_delimiter():
    """Test comma-separated CSV files."""
    data = b"Age,Salary\n20,800\n25,1200"

    df = load_csv(data, max_bytes=1024)

    assert df.shape == (2, 2)
    assert list(df.columns) == ["Age", "Salary"]


def test_semicolon_delimiter():
    """Test semicolon-separated CSV files."""
    data = b"Age;Salary\n20;800\n25;1200"

    df = load_csv(data, max_bytes=1024)

    assert df.shape == (2, 2)
    assert df["Salary"].tolist() == [800, 1200]


def test_tab_delimiter():
    """Test tab-separated CSV files."""
    data = b"Age\tSalary\n20\t800\n25\t1200"

    df = load_csv(data, max_bytes=1024)

    assert df.shape == (2, 2)


def test_latin1_encoding():
    """Test Latin-1 encoded files."""
    data = "Name,City\nReina,Tiranë".encode("latin-1")

    df = load_csv(data, max_bytes=1024)

    assert df.loc[0, "City"] == "Tiranë"


def test_empty_file():
    """Reject empty CSV files."""
    with pytest.raises(DoomValidationError):
        load_csv(b"", max_bytes=1024)


def test_binary_file():
    """Reject binary files."""
    with pytest.raises(DoomValidationError):
        load_csv(b"\x00\x01\x02\xff", max_bytes=1024)


def test_file_size():
    """Reject files that exceed the size limit."""
    data = b"Age,Salary\n20,800"

    with pytest.raises(DoomValidationError):
        load_csv(data, max_bytes=5)


def test_invalid_structure():
    """Reject rows with inconsistent column counts."""
    data = b"Age,Salary\n20,800,100"

    with pytest.raises(DoomValidationError):
        load_csv(data, max_bytes=1024)


def test_invalid_structure_names_the_line():
    """The error says which line is wrong; quoted line breaks count as file lines."""
    with pytest.raises(DoomValidationError, match="Line 3 has 3 values, but the header has 2"):
        load_csv(b"a,b\n1,2\n3,4,5\n6,7", max_bytes=1024)
    with pytest.raises(DoomValidationError, match="Line 6 has 1 value, but"):
        load_csv(b'a,b\n1,2\n\n"x\ny",3\n4\n', max_bytes=1024)


@pytest.mark.parametrize("byte", [b"\x00", b"\x07", b"\x0b", b"\x0c", b"\x1b", b"\x1f"])
def test_control_bytes_anywhere_mean_binary(byte):
    """A control byte (other than tab, LF, CR) anywhere in the file marks it as binary."""
    with pytest.raises(DoomValidationError, match="Binary file"):
        load_csv(b"a,b\n1,2\n" * 100 + byte + b"\n3,4", max_bytes=10_000)


def test_tabs_and_crlf_are_text():
    assert load_csv(b"a\tb\r\n1\t2\r\n", max_bytes=1024).shape == (1, 2)


def test_wine_dataset(wine_df):
    """Load the UCI Wine dataset from a CSV."""
    data = wine_df.to_csv(index=False).encode("utf-8")

    df = load_csv(data, max_bytes=1024 * 1024)

    pd.testing.assert_frame_equal(df, wine_df, check_dtype=False)


def test_row_limit(monkeypatch):
    """Reject CSV files with too many rows."""

    monkeypatch.setattr("doom.data.loader.get_settings", lambda: Settings(max_rows=2))

    data = b"Age\n20\n25\n30"

    with pytest.raises(DoomValidationError):
        load_csv(data, max_bytes=1024)


def test_column_limit(monkeypatch):
    """Reject CSV files with too many columns."""

    monkeypatch.setattr("doom.data.loader.get_settings", lambda: Settings(max_cols=2))

    data = b"Age,Salary,ID\n20,800,1"

    with pytest.raises(DoomValidationError):
        load_csv(data, max_bytes=1024)


def test_limit_messages_name_the_limit(monkeypatch):
    """A-09: a limit error says what the limit is."""
    with pytest.raises(DoomValidationError, match="5 bytes limit"):
        load_csv(b"Age,Salary\n20,800", max_bytes=5)

    monkeypatch.setattr("doom.data.loader.get_settings", lambda: Settings(max_rows=2))
    with pytest.raises(DoomValidationError, match="more than 2 rows"):
        load_csv(b"Age\n20\n25\n30", max_bytes=1024)

    monkeypatch.setattr("doom.data.loader.get_settings", lambda: Settings(max_cols=2))
    with pytest.raises(DoomValidationError, match="3 columns; the limit is 2"):
        load_csv(b"Age,Salary,ID\n20,800,1", max_bytes=1024)


def test_upload_limit_from_environment(monkeypatch):
    """A-09: DOOM_MAX_UPLOAD_MB caps the file size even when the caller allows more."""
    monkeypatch.setenv("DOOM_MAX_UPLOAD_MB", "1")
    data = b"a,b\n" + b"1,2\n" * 300_000  # about 1.2 MB
    with pytest.raises(DoomValidationError, match="1 MB limit") as err:
        load_csv(data, max_bytes=50 * 1024 * 1024)
    assert err.value.hint


def test_profile_metadata():
    """Test dataset dimensions, missing values and duplicates."""

    df = pd.DataFrame(
        {"Age": [20, None, 25, 25], "City": ["Tirana", "Shkodra", "Tirana", "Tirana"]}
    )

    profile = profile_dataset(df)

    assert profile.n_rows == 4
    assert profile.n_cols == 2
    assert profile.columns == ["Age", "City"]
    assert profile.missing["Age"] == 1
    assert profile.n_unique["Age"] == 2
    assert profile.n_unique["City"] == 2
    assert profile.duplicates == 1


def test_feature_schema():
    """Test detection of feature types."""

    df = pd.DataFrame(
        {
            "student_id": [101, 102, 103],
            "Age": [20, 21, 22],
            "City": ["Tirana", "Shkodra", "Durres"],
            "Active": [True, False, True],
            "Date": ["2026-01-01", "2026-01-02", "2026-01-03"],
            "Constant": [5, 5, 5],
            "Empty": [None, None, None],
        }
    )

    schema = profile_dataset(df).feature_schema

    assert schema.id_like == ["student_id"]
    assert schema.numeric == ["Age"]
    assert schema.categorical == ["City"]
    assert schema.boolean == ["Active"]
    assert schema.datetime == ["Date"]
    assert schema.excluded == ["Constant", "Empty"]


def test_row_counters_are_identifiers():
    """A saved index or record number numbers the rows; it is no measurement.

    Every whole number from 0 or 1 to the row count, once and in any order, or unique
    whole numbers in a header-less "Unnamed: N" column, is treated as an identifier.
    """
    import numpy as np

    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame(
        {
            "Unnamed: 0": rng.permutation(np.arange(0, 3 * n, 3)),  # filtered, then saved
            "customer_code": rng.permutation(n),  # 0 .. 39, shuffled
            "record": range(1, n + 1),  # 1 .. 40
            "year": range(2000, 2000 + n),  # consecutive but not from 0 or 1
            "x": rng.normal(size=n),
        }
    )

    profile = profile_dataset(df)

    assert profile.feature_schema.id_like == ["Unnamed: 0", "customer_code", "record"]
    assert profile.feature_schema.numeric == ["year", "x"]
    assert (
        "Column 'customer_code' looks like a row number: each whole number from 0 to 39 "
        "appears once. It is treated as an identifier."
    ) in profile.warnings
    assert any(
        "'Unnamed: 0' looks like a row index saved with the file" in w for w in profile.warnings
    )


@pytest.mark.parametrize(
    "values",
    [
        list(range(19)),  # too few rows to tell
        [*range(39), 0],  # a repeated value
        [*range(39), None],  # a missing value
        [float(i) for i in range(40)],  # not whole-number data
        [*range(39), 40],  # a gap
    ],
)
def test_other_whole_number_columns_stay_numeric(values):
    df = pd.DataFrame({"n": values, "x": [0.5 * i for i in range(len(values))]})
    assert "n" in profile_dataset(df).feature_schema.numeric


def test_high_cardinality():
    """Test detection of high-cardinality text."""

    df = pd.DataFrame({"Description": [f"Description {i}" for i in range(30)]})

    profile = profile_dataset(df)

    assert profile.feature_schema.text == ["Description"]


def test_dataset_hash():
    """Test reproducibility of the dataset hash."""

    df = pd.DataFrame({"Age": [20, 21, 22]})
    original = df.copy(deep=True)

    profile1 = profile_dataset(df)
    profile2 = profile_dataset(df.copy())
    profile3 = profile_dataset(df.assign(Age=[20, 21, 30]))

    assert profile1.dataset_hash == profile2.dataset_hash
    assert profile1.dataset_hash != profile3.dataset_hash

    pd.testing.assert_frame_equal(df, original)


def test_invalid_profile():
    """Reject empty datasets and duplicate column names."""

    with pytest.raises(DoomValidationError):
        profile_dataset(pd.DataFrame())

    df = pd.DataFrame([[1, 2]], columns=["Age", "Age"])

    with pytest.raises(DoomValidationError):
        profile_dataset(df)


def test_descriptive_statistics():
    """Verify descriptive statistics against known values."""

    df = pd.DataFrame({"Age": [10, 20, 30, 40, 50]})

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert result.summary["Age"]["mean"] == 30
    assert result.summary["Age"]["median"] == 30
    assert result.summary["Age"]["variance"] == 250
    assert result.summary["Age"]["q1"] == 20
    assert result.summary["Age"]["q3"] == 40
    assert result.summary["Age"]["iqr"] == 20


def test_correlation():
    """Verify positive and negative correlations."""

    df = pd.DataFrame({"X": [1, 2, 3, 4], "Y": [2, 4, 6, 8], "Z": [4, 3, 2, 1]})

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert result.correlations["X"]["Y"] == pytest.approx(1)
    assert result.correlations["X"]["Z"] == pytest.approx(-1)


def test_outlier_detection():
    """Flag outliers without removing them."""

    df = pd.DataFrame({"Age": [1, 2, 3, 4, 100]})

    original = df.copy(deep=True)

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert result.summary["Age"]["outlier_count"] == 1

    assert any("outlier" in warning.lower() for warning in result.warnings)

    pd.testing.assert_frame_equal(df, original)


def test_duplicate_warning():
    """Warn when duplicates exceed one percent."""

    df = pd.DataFrame({"Age": [20, 20, 25]})

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert any("duplicate" in warning.lower() for warning in result.warnings)


def test_missing_warning():
    """Warn about missing values."""

    df = pd.DataFrame({"Age": [20, None, 30]})

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert result.summary["Age"]["count"] == 2

    assert any("missing" in warning.lower() for warning in result.warnings)


def test_leakage_warning():
    """Warn about potentially leaked target information."""

    df = pd.DataFrame({"target": [10, 20, 30, 40], "copy": [10, 20, 30, 40]})

    plan = TaskPlan(task="statistics", target="target")

    result = run_statistics(df, plan)

    assert any("leakage" in warning.lower() for warning in result.warnings)


def test_statistics_empty_dataset():
    """Reject empty datasets."""

    with pytest.raises(DoomValidationError):
        run_statistics(pd.DataFrame(), TaskPlan(task="statistics"))


def test_validation_valid_dataset():
    """Accept valid data containing partial missing values."""
    df = pd.DataFrame(
        {
            "Age": [20, None, 30],
            "City": ["Tirana", "Shkodra", "Durres"],
        }
    )

    original = df.copy(deep=True)

    validate_dataset(df)

    pd.testing.assert_frame_equal(df, original)


def test_validation_invalid_target():
    """Reject a target column that does not exist."""
    df = pd.DataFrame({"Age": [20, 25, 30]})

    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(df, target="Salary")

    assert "target" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_duplicate_columns():
    """Reject duplicate column names."""
    df = pd.DataFrame(
        [[20, 25]],
        columns=["Age", "Age"],
    )

    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(df)

    assert "duplicate" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_duplicate_csv_headers():
    """Reject duplicate CSV headers before pandas renames them."""
    data = b"Age,Age\n20,25\n30,35"

    with pytest.raises(DoomValidationError) as exc:
        load_csv(data, max_bytes=1024)

    assert "duplicate" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_all_missing_column():
    """Reject completely missing columns."""
    df = pd.DataFrame({"Age": [None, None, None]})

    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(df)

    assert "missing" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_unparseable_numeric():
    """Reject invalid values in numeric columns."""
    df = pd.DataFrame(
        {
            "Salary": [800, "invalid", 1200],
        }
    )

    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(
            df,
            numeric_columns=["Salary"],
        )

    assert "numeric" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_unparseable_date():
    """Reject invalid date values."""
    df = pd.DataFrame(
        {
            "Date": ["2026-01-01", "invalid-date"],
        }
    )

    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(
            df,
            datetime_columns=["Date"],
        )

    assert "date" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_empty_dataset():
    """Reject an empty dataset."""
    with pytest.raises(DoomValidationError) as exc:
        validate_dataset(pd.DataFrame())

    assert "empty" in exc.value.message.lower()
    assert exc.value.hint


def test_validation_selected_features():
    """Accept valid features when another column is empty."""
    df = pd.DataFrame(
        {
            "Age": [20, 25, 30],
            "Salary": [None, None, None],
        }
    )

    validate_dataset(df, features=["Age"])


def test_statistics_validation():
    """Reject all-missing features before statistical analysis."""
    df = pd.DataFrame(
        {
            "Age": [20, 25, 30],
            "Salary": [None, None, None],
        }
    )

    plan = TaskPlan(
        task="statistics",
        features=["Salary"],
    )

    with pytest.raises(DoomValidationError) as exc:
        run_statistics(df, plan)

    assert "missing" in exc.value.message.lower()
    assert exc.value.hint


def test_eda_histogram():
    """Verify histogram frequencies."""
    from doom.visualization.eda_charts import eda_figures

    df = pd.DataFrame({"Age": [20, 25, 30, 35, 40]})
    profile = profile_dataset(df)
    result = run_statistics(df, TaskPlan(task="statistics"))
    figures = dict(eda_figures(df, profile, result))

    assert sum(figures["Histogram: Age"].data[0].y) == 5


def test_eda_box_plot():
    """Verify quartiles and whiskers."""
    from doom.visualization.eda_charts import eda_figures

    df = pd.DataFrame({"Age": [1, 2, 3, 4, 100]})
    profile = profile_dataset(df)
    result = run_statistics(df, TaskPlan(task="statistics"))
    figures = dict(eda_figures(df, profile, result))

    box = figures["Box plot: Age"].data[0]

    assert box.q1[0] == 2
    assert box.median[0] == 3
    assert box.q3[0] == 4
    assert box.lowerfence[0] == 1
    assert box.upperfence[0] == 4


def test_eda_missingness():
    """Verify missing values and percentages."""
    from doom.visualization.eda_charts import eda_figures

    df = pd.DataFrame({"Age": [20, None, 30, 35]})
    profile = profile_dataset(df)
    result = run_statistics(df, TaskPlan(task="statistics"))
    figures = dict(eda_figures(df, profile, result))

    missing = figures["Missing values"].data[0]

    assert missing.x[0] == 1
    assert missing.customdata[0] == 25


def test_eda_correlation_heatmap():
    """Verify known correlation values."""
    from doom.visualization.eda_charts import eda_figures

    df = pd.DataFrame(
        {
            "X": [1, 2, 3, 4],
            "Y": [4, 3, 2, 1],
        }
    )

    profile = profile_dataset(df)
    result = run_statistics(df, TaskPlan(task="statistics"))
    figures = dict(eda_figures(df, profile, result))

    heatmap = figures["Correlation heatmap"].data[0]

    assert heatmap.z[0][0] == pytest.approx(1)
    assert heatmap.z[0][1] == pytest.approx(-1)
    assert heatmap.zmin == -1
    assert heatmap.zmax == 1


def test_eda_categorical_dataset():
    """Handle datasets without numeric columns."""
    from doom.visualization.eda_charts import eda_figures

    df = pd.DataFrame(
        {
            "City": ["Tirana", "Shkodra", "Durres"],
        }
    )

    profile = profile_dataset(df)
    result = run_statistics(df, TaskPlan(task="statistics"))
    figures = eda_figures(df, profile, result)

    assert len(figures) == 1
    assert figures[0][0] == "Missing values"


def test_eda_wine_dataset(wine_df):
    """Generate charts for the Wine dataset."""
    from doom.visualization.eda_charts import eda_figures

    profile = profile_dataset(wine_df)
    result = run_statistics(wine_df, TaskPlan(task="statistics"))

    figures = eda_figures(wine_df, profile, result)

    assert len(figures) == 30

    for title, figure in figures:
        assert title
        assert figure.to_html(full_html=False)


def test_eda_report_integration(monkeypatch):
    """Verify chart storage and HTML report integration."""
    from doom.agent.orchestrator import execute_plan
    from doom.reporting.generator import generate_report
    from doom.visualization.eda_charts import eda_figures
    from ui import state

    df = pd.DataFrame({"Age": [20, 25, 30, 35, 40]})
    profile = profile_dataset(df)

    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(df, plan, profile)

    assert analysis.status == "ok"

    figures = eda_figures(df, profile, analysis.results)

    session = {}
    monkeypatch.setattr(state.st, "session_state", session)

    for title, figure in figures:
        state.add_figure(title, figure)

    assert len(session["figures"]) == 4

    report = generate_report(
        analysis,
        figures=session["figures"],
    ).decode("utf-8")

    assert report.count('class="plotly-graph-div"') == 4

    for title, _ in figures:
        assert title in report


def test_data_analysis_page(wine_df, wine_classifier):
    """Generate EDA without replacing the Assistant model, charts or what-if row."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from doom.agent.orchestrator import execute_plan
    from doom.data import profile_dataset
    from tests.conftest import make_experiment

    profile = profile_dataset(wine_df)
    pipe, features = wine_classifier
    plan = TaskPlan(task="classification", target="class", confirmed=True)
    model_result = make_experiment(
        fitted_pipeline=pipe,
        feature_names=list(features.columns),
    )
    assistant_analysis = execute_plan(
        wine_df,
        plan,
        profile,
        engines={"classification": lambda df, p: model_result},
    )
    assert assistant_analysis.status in ("ok", "warning")

    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30)

    app.session_state["df"] = wine_df
    app.session_state["profile"] = profile
    app.session_state["plan"] = plan
    app.session_state["analysis"] = assistant_analysis
    app.session_state["figures"] = [("Assistant chart", "preserved")]
    app.session_state["sim_base"] = {"alcohol": 13.0}

    app.run()
    app.switch_page("app_pages/02_analysis.py").run()

    assert not app.exception
    app.button(key="doom_run_statistics").click().run()
    assert not app.exception

    analysis = app.session_state["doom_eda_analysis"]
    assert analysis.task == "statistics"
    assert analysis.status in ("ok", "warning")
    assert analysis.results is not None

    app.button(key="doom_generate_charts").click().run()
    assert not app.exception

    figures = dict(app.session_state["doom_eda_figures"])
    assert "Missing values" in figures
    assert "Correlation heatmap" in figures
    assert any(title.startswith("Histogram:") for title in figures)
    assert any(title.startswith("Box plot:") for title in figures)

    assert app.session_state["plan"] == plan
    assert app.session_state["analysis"].task == "classification"
    assert app.session_state["analysis"].results.fitted_pipeline is pipe
    assert app.session_state["figures"] == [("Assistant chart", "preserved")]
    assert app.session_state["sim_base"] == {"alcohol": 13.0}


def test_replacing_csv_clears_local_eda(wine_df):
    """Replacing a CSV removes the independent EDA and preprocessing draft."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from doom.data import profile_dataset

    profile = profile_dataset(wine_df)
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    app = AppTest.from_file(app_path, default_timeout=30)
    app.session_state["df"] = wine_df
    app.session_state["profile"] = profile

    keys = (
        "doom_eda_analysis",
        "doom_eda_figures",
        "doom_eda_chart_analysis",
        "doom_eda_source",
        "doom_preprocessing_draft",
    )
    for key in keys:
        app.session_state[key] = "old dataset"

    app.run()
    app.switch_page("app_pages/01_dataset.py").run()
    app.file_uploader(key="doom_dataset_upload").upload(
        "new.csv", b"Age,Salary\n20,800\n30,1200", "text/csv"
    ).run()
    app.button(key="doom_load_dataset").click().run()

    assert not app.exception
    assert not app.error
    assert app.session_state["profile"].columns == ["Age", "Salary"]
    for key in keys:
        assert key not in app.session_state


def test_dataset_change_clears_results(monkeypatch):
    """Verify that replacing a dataset clears downstream results."""
    from doom.data import load_csv, profile_dataset
    from ui import state

    session = {}

    monkeypatch.setattr(state.st, "session_state", session)

    first_df = load_csv(
        b"Age,Salary\n20,800\n25,1200",
        max_bytes=1024,
    )

    first_profile = profile_dataset(first_df)

    state.set_dataset(first_df, first_profile)

    # Simulate existing downstream results
    for stage in ("proposal", "plan", "analysis", "figures", "sim_base"):
        session[stage] = object()

    second_df = load_csv(
        b"Age,Salary\n30,1500\n40,2000",
        max_bytes=1024,
    )

    second_profile = profile_dataset(second_df)

    state.set_dataset(second_df, second_profile)

    assert session["df"].equals(second_df)
    assert session["profile"] == second_profile

    for stage in ("proposal", "plan", "analysis", "figures", "sim_base"):
        assert stage not in session


def test_decimal_comma_columns_load_as_numbers():
    """A European Excel export: ";" between columns and "," as the decimal sign."""
    data = (
        b"item;price;weight;stock;code\n"
        b"a;12,50;1.234,5;3;1,250\n"
        b"b;-0,99;950;4;2,500\n"
        b"c;;12,25;5;3,750\n"
    )

    df = load_csv(data, max_bytes=1024)

    assert df["price"].tolist()[:2] == [12.5, -0.99]
    assert pd.isna(df["price"][2])
    assert df["weight"].tolist() == [1234.5, 950.0, 12.25]
    # "1,250" alone is ambiguous; the other columns show the comma is the decimal sign.
    assert df["code"].tolist() == [1.25, 2.5, 3.75]
    assert df["stock"].tolist() == [3, 4, 5]
    assert df["item"].tolist() == ["a", "b", "c"]


@pytest.mark.parametrize(
    "data",
    [
        b"a;n\n1;1,250\n2;2,500\n",  # 1.25 or 1250: don't guess
        b"a;n\n1;1,5\n2;about 2,5\n",  # not all numbers
        b'a,n\n1,"1,5"\n2,"2,5"\n',  # comma-separated file
    ],
)
def test_unclear_commas_stay_text(data):
    df = load_csv(data, max_bytes=1024)

    assert not pd.api.types.is_numeric_dtype(df["n"])


def test_windows_encoding_keeps_euro_sign_and_quotes():
    df = load_csv("name,price €\nCafé ’x’,3\n".encode("cp1252"), max_bytes=1024)

    assert list(df.columns) == ["name", "price €"]
    assert df["name"][0] == "Café ’x’"


def test_an_empty_column_does_not_block_the_statistics():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "notes": [float("nan")] * 3})

    result = run_statistics(df, TaskPlan(task="statistics"))

    assert result.summary["a"]["mean"] == 2.0
    assert "notes" not in result.summary and "notes" not in result.correlations
    assert result.warnings == ["Column 'notes' has no values and was left out."]

    # Asking for that column by name, or having nothing else, is still an error.
    with pytest.raises(DoomValidationError, match="only missing"):
        run_statistics(df, TaskPlan(task="statistics", features=["notes"]))
    with pytest.raises(DoomValidationError, match="only missing"):
        run_statistics(df[["notes"]], TaskPlan(task="statistics"))


def test_leakage_warnings_catch_copies_correlations_and_relabelled_targets():
    target = pd.Series([0, 1, 0, 1, 1, 0, 1, 0, 1, 0] * 3, name="won")
    noise = pd.Series([5, 1, 4, 4, 2, 8, 6, 3, 7, 9] * 3)
    features = pd.DataFrame(
        {
            "copy": target,
            "score": target * 10 + 3,
            "label": target.map({0: "no", 1: "yes"}),
            "flag": target.astype(bool),
            "noise": noise,
            "row_label": [f"r{i}" for i in range(30)],
        }
    )

    warnings = leakage_warnings(features, target)

    assert [w.split("'")[1] for w in warnings] == ["copy", "score", "label", "flag"]
    assert "identical" in warnings[0] and "strong correlation" in warnings[1]
    assert "value for value" in warnings[2]


def test_leakage_warnings_need_enough_rows_to_judge_labels():
    target = pd.Series(["a", "b", "a", "b"], name="y")

    assert leakage_warnings(pd.DataFrame({"x": ["p", "q", "p", "q"]}), target) == []


@pytest.mark.parametrize(
    "raw, columns, missing, means, categorical, excluded",
    [
        pytest.param(
            b"Age,City\n20,Tirana\n,Shkodra\n40,\n",
            ["Age", "City"],
            {"Age": 1, "City": 1},
            {"Age": 30.0},
            ["City"],
            [],
            id="missing-values",
        ),
        pytest.param(
            b"City,Color\nTirana,Red\nShkodra,Blue\nTirana,Green\n",
            ["City", "Color"],
            {"City": 0, "Color": 0},
            {},
            ["City", "Color"],
            [],
            id="categorical-only",
        ),
        pytest.param(
            b"Temperature\n10\n20\n30\n",
            ["Temperature"],
            {"Temperature": 0},
            {"Temperature": 20.0},
            [],
            [],
            id="single-column",
        ),
        pytest.param(
            b"Value,Status\n7,Fixed\n7,Fixed\n7,Fixed\n",
            ["Value", "Status"],
            {"Value": 0, "Status": 0},
            {"Value": 7.0},
            [],
            ["Value", "Status"],
            id="all-constant-columns",
        ),
        pytest.param(
            "Moshë,Qytet\n20,Tiranë\n30,Shkodër\n40,Durrës\n".encode(),
            ["Moshë", "Qytet"],
            {"Moshë": 0, "Qytet": 0},
            {"Moshë": 30.0},
            ["Qytet"],
            [],
            id="unicode-headers",
        ),
        pytest.param(
            "Ville,Coût\nCafé,10\nParis,20\nLyon,30\n".encode("latin-1"),
            ["Ville", "Coût"],
            {"Ville": 0, "Coût": 0},
            {"Coût": 20.0},
            ["Ville"],
            [],
            id="latin1-encoding",
        ),
    ],
)
def test_edge_case_data_pipeline(raw, columns, missing, means, categorical, excluded):
    """Verify the complete data analysis pipeline on unusual CSV inputs."""
    from doom.visualization.eda_charts import eda_figures

    df = load_csv(raw, max_bytes=4096)
    original = df.copy(deep=True)

    assert df.shape == (3, len(columns))
    assert list(df.columns) == columns

    profile = profile_dataset(df)

    assert profile.columns == columns
    assert profile.missing == missing
    assert profile.feature_schema.categorical == categorical
    assert profile.feature_schema.excluded == excluded

    validate_dataset(df)

    result = run_statistics(
        df,
        TaskPlan(task="statistics"),
    )

    assert set(result.summary) == set(means)

    for column, expected_mean in means.items():
        assert result.summary[column]["mean"] == pytest.approx(expected_mean)

        assert result.summary[column]["count"] == (profile.n_rows - missing[column])

    if not means:
        assert not result.correlations
        assert any("No numeric columns" in w for w in result.warnings)

    if excluded:
        assert all(not values for values in result.correlations.values())

    figures = dict(eda_figures(df, profile, result))

    assert "Missing values" in figures

    assert list(figures["Missing values"].data[0].x) == [missing[column] for column in columns]

    for column in means:
        assert f"Histogram: {column}" in figures
        assert f"Box plot: {column}" in figures

        histogram = figures[f"Histogram: {column}"]

        assert sum(histogram.data[0].y) == (profile.n_rows - missing[column])

    for figure in figures.values():
        assert figure.to_json()

    assert result.model_dump_json()

    pd.testing.assert_frame_equal(df, original)


def test_edge_case_header_only_csv():
    """Reject a CSV containing headers but no observations."""
    with pytest.raises(DoomValidationError) as error:
        load_csv(b"Age,Salary\n", max_bytes=4096)

    assert error.value.message
    assert error.value.hint


def test_edge_case_all_missing_csv():
    """Reject an entirely missing dataset with a user-friendly error."""
    df = load_csv(
        b"Age,Salary\n,\n,\n",
        max_bytes=4096,
    )

    profile = profile_dataset(df)

    assert profile.feature_schema.excluded == ["Age", "Salary"]
    assert profile.missing == {"Age": 2, "Salary": 2}

    with pytest.raises(DoomValidationError) as error:
        run_statistics(df, TaskPlan(task="statistics"))

    assert "missing" in error.value.message.lower()
    assert error.value.hint
