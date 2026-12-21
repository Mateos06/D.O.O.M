"""PDF report (S-06): same content and numbers as the HTML report, user text escaped.

The tests read the text ReportLab is given (the "story" of flowables), so no PDF text
extractor is needed; one test per analysis type also renders the real PDF bytes.
"""

from __future__ import annotations

import sys

import pandas as pd
import pytest
from reportlab.graphics.shapes import Drawing
from reportlab.platypus import Paragraph, Table

from doom.agent.orchestrator import execute_plan
from doom.contracts import (
    ClusteringResult,
    DoomValidationError,
    RunMetadata,
    TaskPlan,
)
from doom.data import run_statistics
from doom.reporting.generator import generate_report, report_context
from doom.reporting.pdf import build_story
from tests.conftest import make_experiment, make_profile

QUESTION = "Predict the <b>wine</b> class"


def _analysis(df, profile, result, task="classification"):
    plan = TaskPlan(
        task=task,
        target="class" if task in ("classification", "regression") else None,
        question=QUESTION,
        confirmed=True,
    )
    return execute_plan(df, plan, profile, engines={task: lambda d, p: result})


def _clustering() -> ClusteringResult:
    return ClusteringResult(
        k=3,
        k_range=(2, 4),
        silhouette_by_k={2: 0.259, 3: 0.285, 4: 0.260},
        inertia_by_k={2: 1658.8, 3: 1277.9, 4: 1175.4},
        labels=[0, 1, 2, 2],
        pca_projection=[(0, 0)] * 4,
        explained_variance=[0.36, 0.19],
        cluster_profiles={},
        features_used=["alcohol", "proline"],
        run_metadata=RunMetadata(dataset_hash="h", random_state=42),
    )


def _flowables(items):
    for f in items:
        if isinstance(f, Table):
            for row in f._cellvalues:
                yield from _flowables(row)
        elif hasattr(f, "_content"):  # KeepTogether
            yield from _flowables(f._content)
        else:
            yield f


def _story(analysis) -> list:
    return list(_flowables(build_story(report_context(analysis))))


def _text(analysis) -> str:
    """The plain text of every paragraph and table cell, as the reader sees it."""
    return "\n".join(f.getPlainText() for f in _story(analysis) if isinstance(f, Paragraph))


def test_pdf_classification_has_the_html_numbers(wine_df, wine_profile):
    analysis = _analysis(wine_df, wine_profile, make_experiment())
    pdf = generate_report(analysis, "pdf")
    assert pdf.startswith(b"%PDF") and pdf.rstrip().endswith(b"%%EOF")
    text = _text(analysis)
    # Holdout vs baseline, formatted like the HTML (fmt): accuracy as a percentage.
    assert "macro-F1 (primary)" in text and "0.950" in text and "0.187" in text
    assert "94.0%" in text and "38.9%" in text
    # Leaderboard, selection, importance, reproducibility, limitations.
    assert "Logistic Regression (selected)" in text and "0.960" in text and "0.020" in text
    assert "Feature importance (coefficient)" in text and "0.8000" in text
    assert "-0.6000" in text
    assert "scikit-learn 1.10.0" in text and "abc123" in text
    assert "Limitations" in text and "Summary" in text
    html = generate_report(analysis, figures=[]).decode()
    for number in ("0.950", "0.187", "94.0%", "38.9%", "0.960", "0.8000"):
        assert number in html
    # A native chart of the leaderboard, with the baseline in it.
    charts = [f for f in _story(analysis) if isinstance(f, Drawing)]
    assert len(charts) == 1
    bars = charts[0].contents[0]
    assert list(bars.data[0]) == [0.96, 0.90, 0.19]
    assert "Baseline" in bars.categoryAxis.categoryNames


def test_pdf_cv_spread_uses_the_metrics_format():
    """With accuracy as the metric, the leaderboard reads 96.0% and 2.0%, not 0.020."""
    from doom.contracts import AnalysisResult

    df = pd.DataFrame({"x": [1, 2], "class": [0, 1]})
    analysis = AnalysisResult(
        task="classification",
        profile=make_profile(df),
        plan=TaskPlan(task="classification", target="class", metric="accuracy", confirmed=True),
        results=make_experiment().model_copy(update={"metric": "accuracy"}),
    )
    lines = _text(analysis).splitlines()
    assert "2.0%" in lines and "4.0%" in lines and "0.020" not in lines


def test_pdf_regression(wine_df, wine_profile):
    analysis = _analysis(wine_df, wine_profile, make_experiment("regression"), "regression")
    assert generate_report(analysis, "pdf").startswith(b"%PDF")
    text = _text(analysis)
    assert "mean absolute error (MAE) (primary) (lower is better)" in text
    assert "0.550" in text and "0.675" in text and "0.881" in text


def test_pdf_regression_negative_scores_draw(wine_df, wine_profile):
    """R² can be negative; the chart axis must still include it."""
    result = make_experiment("regression")
    for s in result.leaderboard:
        s.cv_mean = -abs(s.cv_mean)
    analysis = _analysis(wine_df, wine_profile, result, "regression")
    assert generate_report(analysis, "pdf").startswith(b"%PDF")


def test_pdf_clustering(wine_df, wine_profile):
    analysis = _analysis(wine_df, wine_profile, _clustering(), "unsupervised")
    assert generate_report(analysis, "pdf").startswith(b"%PDF")
    text = _text(analysis)
    assert "3 (chosen)" in text and "0.285" in text and "1277.9" in text
    assert "k range" in text and "2\u20138" in text  # the plan's declared range
    assert "Features used: alcohol, proline" in text
    chart = next(f for f in _story(analysis) if isinstance(f, Drawing)).contents[0]
    assert list(chart.data[0]) == [0.259, 0.285, 0.260]


def test_pdf_statistics(wine_df, wine_profile):
    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(wine_df, plan, wine_profile, engines={"statistics": run_statistics})
    assert analysis.status != "error", analysis.error
    assert generate_report(analysis, "pdf").startswith(b"%PDF")
    text = _text(analysis)
    mean = analysis.results.summary["alcohol"]["mean"]
    assert "Summary statistics" in text and f"{mean:.4g}" in text
    assert "interactive charts" in text.lower()


def test_pdf_error_analysis(wine_df, wine_profile):
    plan = TaskPlan(task="statistics", confirmed=False)
    analysis = execute_plan(wine_df, plan, wine_profile)
    assert analysis.status == "error"
    assert generate_report(analysis, "pdf").startswith(b"%PDF")
    assert "could not run" in _text(analysis)


def test_pdf_escapes_user_text():
    """Column names and the question are shown as text, never read as ReportLab markup."""
    name = "<b>wine</b> & co"
    df = pd.DataFrame({name: [1.0, 2.0, 3.0, 4.0, 5.0], "x": [2.0, 1.0, 4.0, 3.0, 6.0]})
    profile = make_profile(df)
    plan = TaskPlan(task="statistics", question=QUESTION, confirmed=True)
    analysis = execute_plan(df, plan, profile, engines={"statistics": run_statistics})
    assert analysis.status != "error", analysis.error
    assert generate_report(analysis, "pdf").startswith(b"%PDF")
    story = _story(analysis)
    text = "\n".join(f.getPlainText() for f in story if isinstance(f, Paragraph))
    assert name in text and QUESTION in text  # shown literally
    raw = "\n".join(f.text for f in story if isinstance(f, Paragraph))
    assert "&lt;b&gt;wine&lt;/b&gt; &amp; co" in raw and "<b>wine</b>" not in raw


def test_pdf_without_reportlab_explains(monkeypatch, wine_df, wine_profile):
    monkeypatch.delitem(sys.modules, "doom.reporting.pdf", raising=False)
    monkeypatch.setitem(sys.modules, "reportlab.graphics.charts.barcharts", None)
    analysis = _analysis(wine_df, wine_profile, make_experiment())
    with pytest.raises(DoomValidationError, match="ReportLab") as info:
        generate_report(analysis, "pdf")
    assert "requirements.txt" in info.value.hint
    assert generate_report(analysis).startswith(b"<!DOCTYPE html>")  # HTML still works


def test_pdf_shows_non_latin_column_names():
    """Regression: Helvetica has no Greek or Cyrillic, so such names showed as boxes."""
    from reportlab.pdfbase import pdfmetrics

    from doom.reporting.pdf import FONT, FONT_BOLD

    names = ["Ωμέγα", "вино", "çelësi_ë"]
    df = pd.DataFrame({n: [1.0, 2.0, 3.0, 4.0, 5.0 + i] for i, n in enumerate(names)})
    profile = make_profile(df)
    plan = TaskPlan(task="statistics", confirmed=True)
    analysis = execute_plan(df, plan, profile, engines={"statistics": run_statistics})
    pdf = generate_report(analysis, "pdf")
    assert pdf.startswith(b"%PDF")
    assert b"+DejaVuSans" in pdf and b"+DejaVuSans-Bold" in pdf  # embedded, subset
    paragraphs = [f for f in _story(analysis) if isinstance(f, Paragraph)]
    assert {f.style.fontName for f in paragraphs} <= {FONT, FONT_BOLD}
    for font in (FONT, FONT_BOLD):
        glyphs = pdfmetrics.getFont(font).face.charToGlyph
        assert all(ord(ch) in glyphs for name in names for ch in name), font
    assert all(name in _text(analysis) for name in names)


def test_pdf_statistics_numbers_fit_narrow_columns():
    from doom.reporting.pdf import _stat

    assert _stat(None) == ""
    assert _stat(99170.0) == "99,170"
    assert _stat(-12345.6) == "-12,346"
    assert _stat(2.33614) == "2.336"
    assert _stat(1234567.0) == "1.235e+06"
