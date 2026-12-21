"""PDF version of the report (S-06), built with ReportLab.

It shows the same sections and the same numbers as the HTML report, formatted with the
same helpers, from the context :func:`doom.reporting.generator.report_context` builds.
Every user-provided string (column names, the question, warnings) is escaped before it
reaches a ReportLab ``Paragraph``, which would otherwise read it as markup.

Text is set in DejaVu Sans, bundled in ``fonts/`` with its licence, so column names in
Greek, Cyrillic, Albanian and most other non-Latin scripts show as letters, not boxes.
ReportLab's built-in Helvetica only covers Latin-1.

Charts are drawn natively from the result object (the cross-validation leaderboard and the
silhouette by k), so no browser or image-export dependency is needed. The interactive
Plotly charts stay in the HTML report, and the PDF says so.

The generator imports this module only when a PDF is asked for, so the rest of the app
works without ReportLab installed.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from reportlab.graphics.charts.barcharts import HorizontalBarChart, VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from doom.agent.explanations import fmt, metric_name, model_name

_ACCENT = "#00463c"
_MUTED = "#51635e"
_LINE = "#d9e3e0"
_SOFT = "#f2f7f5"
_BASELINE = "#9aa8a4"
_CHART_NOTE = "The interactive charts are in the HTML report."
_FONT_DIR = Path(__file__).resolve().parent / "fonts"
FONT, FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"


@cache
def _register_fonts() -> None:
    """Register the bundled Unicode fonts with ReportLab (once per process)."""
    pdfmetrics.registerFont(TTFont(FONT, str(_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
    pdfmetrics.registerFontFamily(
        FONT, normal=FONT, bold=FONT_BOLD, italic=FONT, boldItalic=FONT_BOLD
    )


def _text(value: Any) -> str:
    """Escape a value for a ReportLab Paragraph, which parses <, > and & as markup."""
    return escape(str(value))


class _Builder:
    """Turns the report context into a list of ReportLab flowables (the "story")."""

    def __init__(self) -> None:
        _register_fonts()
        self.width = A4[0] - 36 * mm
        base = getSampleStyleSheet()

        def style(name: str, **kw: Any) -> ParagraphStyle:
            kw.setdefault("fontName", FONT_BOLD if name in ("title", "h2") else FONT)
            return ParagraphStyle(name, **kw)

        self.styles = {
            "title": style("title", parent=base["Title"], textColor=colors.HexColor(_ACCENT)),
            "h2": style(
                "h2",
                parent=base["Heading2"],
                textColor=colors.HexColor(_ACCENT),
                spaceBefore=10,
            ),
            "body": style("body", parent=base["BodyText"], fontSize=9.5, leading=13),
            "note": style(
                "note",
                parent=base["BodyText"],
                fontSize=8,
                leading=10.5,
                textColor=colors.HexColor(_MUTED),
            ),
            "cell": style("cell", parent=base["BodyText"], fontSize=8.5, leading=10.5),
            "cellb": style(
                "cellb",
                parent=base["BodyText"],
                fontSize=8.5,
                leading=10.5,
                fontName=FONT_BOLD,
            ),
            "small": style("small", parent=base["BodyText"], fontSize=6.5, leading=8),
            "smallb": style(
                "smallb",
                parent=base["BodyText"],
                fontSize=6.5,
                leading=8,
                fontName=FONT_BOLD,
            ),
        }
        self.story: list[Any] = []

    # -- primitives -------------------------------------------------------------------

    def para(self, markup: str, style: str = "body") -> None:
        """Add a paragraph. ``markup`` must already be escaped."""
        self.story.append(Paragraph(markup, self.styles[style]))

    def heading(self, text: str) -> None:
        self.para(_text(text), "h2")

    def bullets(self, items: list[str]) -> None:
        for item in items:
            self.para(f"&bull; {_text(item)}")

    def table(
        self,
        rows: list[list[str]],
        *,
        header: bool = True,
        bold_rows: tuple[int, ...] = (),
        muted_rows: tuple[int, ...] = (),
        col_widths: list[float] | None = None,
        small: bool = False,
    ) -> None:
        """A table of plain strings; every cell is escaped and wrapped in a Paragraph."""
        body, bold = ("small", "smallb") if small else ("cell", "cellb")
        cells = [
            [
                Paragraph(
                    _text(c), self.styles[bold if (header and i == 0) or i in bold_rows else body]
                )
                for c in row
            ]
            for i, row in enumerate(rows)
        ]
        t = Table(cells, colWidths=col_widths, repeatRows=1 if header else 0)
        commands: list[tuple[Any, ...]] = [
            ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(_LINE)),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]
        if small:
            commands.append(("LEFTPADDING", (0, 0), (-1, -1), 2))
            commands.append(("RIGHTPADDING", (0, 0), (-1, -1), 2))
        if header:
            commands.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(_SOFT)))
        for i in muted_rows:
            commands.append(("TEXTCOLOR", (0, i), (-1, i), colors.HexColor(_MUTED)))
        t.setStyle(TableStyle(commands))
        self.story.append(t)

    def label_table(self, rows: list[tuple[str, str]]) -> None:
        """Two columns: a bold label and a value."""
        cells = [
            [
                Paragraph(_text(k), self.styles["cellb"]),
                Paragraph(_text(v), self.styles["cell"]),
            ]
            for k, v in rows
        ]
        t = Table(cells, colWidths=[40 * mm, self.width - 40 * mm])
        t.setStyle(
            TableStyle(
                [
                    ("LINEBELOW", (0, 0), (-1, -1), 0.5, colors.HexColor(_LINE)),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor(_SOFT)),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ]
            )
        )
        self.story.append(t)

    def gap(self, height_mm: float = 2) -> None:
        self.story.append(Spacer(1, height_mm * mm))

    # -- charts -----------------------------------------------------------------------

    def bar_chart(
        self,
        title: str,
        labels: list[str],
        values: list[float],
        bar_colors: list[str],
        label: Callable[[float], str],
        *,
        horizontal: bool,
    ) -> None:
        """A bar chart drawn from the given numbers, one colour per bar."""
        n = len(values)
        height = (22 + 9 * n) * mm if horizontal else 70 * mm
        drawing = Drawing(self.width, height)
        chart = HorizontalBarChart() if horizontal else VerticalBarChart()
        left = 62 * mm if horizontal else 18 * mm
        chart.x, chart.y = left, 12 * mm
        chart.width = self.width - left - 18 * mm
        chart.height = height - 22 * mm
        chart.data = [values]
        chart.categoryAxis.categoryNames = labels
        chart.categoryAxis.labels.fontName = FONT
        chart.valueAxis.labels.fontName = FONT
        chart.barLabels.fontName = FONT
        chart.categoryAxis.labels.fontSize = 8
        if horizontal:
            chart.categoryAxis.reverseDirection = True  # first item on top, like the table
        chart.valueAxis.labels.fontSize = 7
        low = min([0.0, *values])
        high = max([0.0, *values])
        chart.valueAxis.valueMin = low
        chart.valueAxis.valueMax = high + (high - low) * 0.15 or 1.0
        chart.barLabelFormat = label
        chart.barLabels.fontSize = 7
        chart.barLabels.boxAnchor = "w" if horizontal else "s"
        chart.barLabels.dx = 3 if horizontal else 0
        chart.barLabels.dy = 0 if horizontal else 3
        chart.bars.strokeColor = None
        for i, c in enumerate(bar_colors):
            chart.bars[(0, i)].fillColor = colors.HexColor(c)
        drawing.add(chart)
        drawing.add(String(0, height - 6 * mm, title, fontName=FONT_BOLD, fontSize=9))
        self.story.append(KeepTogether([drawing]))


def build_story(context: dict[str, Any]) -> list[Any]:
    """The report's flowables, in the same order as the HTML template."""
    b = _Builder()
    a, p, plan = context["a"], context["p"], context["plan"]
    experiment, clustering = context["experiment"], context["clustering"]
    statistics, run_metadata = context["statistics"], context["run_metadata"]

    b.para("D.O.O.M. analysis report", "title")
    sub = _text(a.task.capitalize())
    if plan.target:
        sub += f" \u00b7 target <b>{_text(plan.target)}</b>"
    b.para(f"{sub} \u00b7 generated {_text(context['generated'])}")
    status = f"<b>{_text(a.status.upper())}</b>"
    if plan.question:
        status += f" Question: \u201c{_text(plan.question)}\u201d"
    b.para(status)

    if a.status == "error":
        b.heading("The analysis could not run")
        b.para(_text(a.error))
        if a.error_hint:
            b.para(_text(a.error_hint), "note")

    if context["explanations"]:
        b.heading("Summary")
        for para in context["explanations"]:
            b.para(_text(para))

    b.heading("Dataset")
    b.label_table(
        [
            ("Rows", f"{p.n_rows:,}"),
            ("Columns", str(p.n_cols)),
            ("Missing values", f"{sum(p.missing.values()):,}"),
            ("Duplicate rows", f"{p.duplicates:,}"),
            ("Dataset hash", p.dataset_hash),
        ]
    )
    if p.warnings:
        b.gap()
        b.para("<b>Data-quality warnings</b>")
        b.bullets(p.warnings)

    b.heading("Plan")
    rows: list[tuple[str, str]] = [("Task", plan.task)]
    if plan.target:
        rows.append(("Target", plan.target))
    rows.append(
        (
            "Features",
            ", ".join(plan.features)
            if plan.features
            else "All usable columns except the target and ID-like columns",
        )
    )
    if plan.models:
        rows.append(
            (
                "Candidate models",
                ", ".join(model_name(m) for m in plan.models) + " (plus the baseline)",
            )
        )
    if plan.metric:
        rows.append(("Primary metric", f"{metric_name(plan.metric)} (fixed before running)"))
    if a.task in ("classification", "regression"):
        rows.append(
            (
                "Validation",
                f"{round(plan.test_size * 100)}% held-out test set, {plan.cv_folds}-fold "
                "cross-validation on the training data",
            )
        )
    if a.task == "unsupervised":
        rows.append(("k range", f"{plan.k_range[0]}\u2013{plan.k_range[1]}"))
    rows.append(("Random seed", str(plan.random_state)))
    rows.append(("Planned by", f"{plan.source}, confirmed by the user"))
    b.label_table(rows)

    if experiment:
        _experiment_sections(b, context, experiment)
    if clustering:
        _clustering_sections(b, clustering)
    if statistics and statistics.summary:
        _statistics_section(b, statistics)

    if a.results is not None:
        b.gap(3)
        b.para(_text(_CHART_NOTE), "note")

    if a.results and a.results.warnings:
        b.heading("Warnings")
        b.bullets(a.results.warnings)
    if a.limitations:
        b.heading("Limitations")
        b.bullets(a.limitations)

    if run_metadata:
        b.heading("Reproducibility")
        rm = run_metadata
        rows = [("Dataset hash", rm.dataset_hash), ("Random seed", str(rm.random_state))]
        if rm.test_size:
            rows.append(("Test size", str(rm.test_size)))
        if rm.cv_folds:
            rows.append(("CV folds", str(rm.cv_folds)))
        if rm.preprocessing:
            rows.append(
                (
                    "Preprocessing",
                    ", ".join(f"{k}={v}" for k, v in sorted(rm.preprocessing.items())),
                )
            )
        for name, params in sorted(rm.model_params.items()):
            rows.append((model_name(name), str(params)))
        if rm.library_versions:
            rows.append(
                ("Libraries", ", ".join(f"{k} {v}" for k, v in sorted(rm.library_versions.items())))
            )
        rows.append(("Run at", str(rm.timestamp)))
        b.label_table(rows)

    b.gap(4)
    b.para(
        f"Generated by D.O.O.M. {_text(context['version'])}. Model predictions describe "
        "associations in this dataset, not cause and effect.",
        "note",
    )
    return b.story


def _experiment_sections(b: _Builder, context: dict[str, Any], experiment: Any) -> None:
    b.heading("Test-set results vs. baseline")
    rows = [["Metric", model_name(experiment.selected_model), "Baseline"]]
    bold: list[int] = []
    for i, row in enumerate(context["metric_rows"], start=1):
        name = metric_name(row["name"])
        if row["primary"]:
            name += " (primary)"
            bold.append(i)
        if row["lower_better"]:
            name += " (lower is better)"
        base = row["baseline"]
        rows.append(
            [name, fmt(row["model"], row["name"]), "-" if base is None else fmt(base, row["name"])]
        )
    b.table(rows, bold_rows=tuple(bold))
    b.para("The test set was used once, for the selected model only.", "note")

    b.heading("Cross-validation leaderboard")
    rows = [["Model", f"Mean {metric_name(experiment.metric)}", "Std"]]
    bold, muted = [], []
    for i, s in enumerate(experiment.leaderboard, start=1):
        label = model_name(s.name)
        if s.name == experiment.selected_model:
            label += " (selected)"
            bold.append(i)
        if s.is_baseline:
            muted.append(i)
        rows.append([label, fmt(s.cv_mean, experiment.metric), fmt(s.cv_std, experiment.metric)])
    b.table(rows, bold_rows=tuple(bold), muted_rows=tuple(muted))
    b.gap()
    b.bar_chart(
        f"Mean cross-validation {metric_name(experiment.metric)} (grey: baseline)",
        ["Baseline" if s.is_baseline else model_name(s.name) for s in experiment.leaderboard],
        [s.cv_mean for s in experiment.leaderboard],
        [_BASELINE if s.is_baseline else _ACCENT for s in experiment.leaderboard],
        lambda v: fmt(v, experiment.metric),
        horizontal=True,
    )

    if context["importance"]:
        label = context["importance_label"]
        b.heading(f"Feature importance ({label.lower()})")
        b.table([["Feature", label]] + [[name, f"{v:.4f}"] for name, v in context["importance"]])


def _clustering_sections(b: _Builder, clustering: Any) -> None:
    b.heading("Clustering")
    rows = [["k", "Silhouette", "Inertia"]]
    bold: list[int] = []
    ks = sorted(clustering.silhouette_by_k)
    for i, k in enumerate(ks, start=1):
        label = str(k)
        if k == clustering.k:
            label += " (chosen)"
            bold.append(i)
        rows.append(
            [
                label,
                f"{clustering.silhouette_by_k[k]:.3f}",
                f"{clustering.inertia_by_k.get(k, 0):.1f}",
            ]
        )
    b.table(rows, bold_rows=tuple(bold))
    b.para(f"Features used: {_text(', '.join(clustering.features_used))}", "note")
    b.gap()
    b.bar_chart(
        "Silhouette by k (dark: chosen k)",
        [str(k) for k in ks],
        [clustering.silhouette_by_k[k] for k in ks],
        [_ACCENT if k == clustering.k else _BASELINE for k in ks],
        lambda v: f"{v:.3f}",
        horizontal=False,
    )


def _stat(value: float | None) -> str:
    """A statistic short enough for the narrow columns: 99,170 rather than 9.917e+04."""
    if value is None:
        return ""
    if 1e4 <= abs(value) < 1e6:
        return f"{value:,.0f}"
    return f"{value:.4g}"


def _statistics_section(b: _Builder, statistics: Any) -> None:
    b.heading("Summary statistics")
    stat_names = list(next(iter(statistics.summary.values())).keys())
    # Spaces, not underscores, so a long header wraps between words.
    rows = [["Column", *(name.replace("_", " ") for name in stat_names)]]
    for col, stats in statistics.summary.items():
        rows.append([col, *(_stat(stats.get(s)) for s in stat_names)])
    first = 30 * mm
    rest = (b.width - first) / max(len(stat_names), 1)
    b.table(rows, col_widths=[first] + [rest] * len(stat_names), small=True)


def render_pdf(context: dict[str, Any]) -> bytes:
    """Render the report context to PDF bytes."""
    buffer = BytesIO()
    a = context["a"]
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=f"D.O.O.M. report - {a.task}",
        author="D.O.O.M.",
    )

    def footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(FONT, 7.5)
        canvas.setFillColor(colors.HexColor(_MUTED))
        canvas.drawRightString(A4[0] - 18 * mm, 9 * mm, f"D.O.O.M. report - page {doc.page}")
        canvas.restoreState()

    doc.build(build_story(context), onFirstPage=footer, onLaterPages=footer)
    return buffer.getvalue()
