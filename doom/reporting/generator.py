"""Downloadable report: configuration, results vs baseline, charts, limitations, metadata.

HTML is the default and needs nothing beyond Jinja2. User-provided values (column names,
the question) are escaped by Jinja's autoescape. The PDF (S-06) carries the same content
and numbers, built with ReportLab in :mod:`doom.reporting.pdf`.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape

from doom import __version__
from doom.agent.explanations import (
    explain,
    fmt,
    importance_label,
    metric_name,
    model_name,
    ranked_importance,
)
from doom.contracts import (
    LOWER_IS_BETTER,
    METRICS,
    AnalysisResult,
    ClusteringResult,
    DoomValidationError,
    ExperimentResult,
    StatisticsResult,
)

_TEMPLATES = Path(__file__).parent / "templates"
_env = Environment(
    loader=FileSystemLoader(_TEMPLATES),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)
_env.filters["metric_name"] = metric_name
_env.filters["model_name"] = model_name
_env.filters["fmt"] = fmt


def default_figures(
    analysis: AnalysisResult, data: pd.DataFrame | None = None
) -> list[tuple[str, Any]]:
    """The charts for ``analysis``, built from its result object.

    The report builds these itself, so it has its charts whichever pages the user opened.
    Statistics charts (histograms, box plots) need the analysed ``data``; without it a
    statistics report has no charts.
    """
    r = analysis.results
    if isinstance(r, ExperimentResult):
        from doom.visualization.model_charts import experiment_figures

        return experiment_figures(r)
    if isinstance(r, ClusteringResult):
        from doom.visualization.model_charts import clustering_figures

        return clustering_figures(r)
    if isinstance(r, StatisticsResult) and data is not None:
        missing = [c for c in r.summary if c not in data.columns]
        if missing:
            raise DoomValidationError(
                "The data doesn't match this analysis.",
                "Run the analysis again on the current dataset.",
            )
        from doom.visualization.eda_charts import eda_figures

        return eda_figures(data, analysis.profile, r)
    return []


def _figures_html(figures: list[tuple[str, Any]] | None) -> list[tuple[str, str]]:
    """Render Plotly figures to HTML snippets. Plotly.js is inlined once so the report
    works offline."""
    out: list[tuple[str, str]] = []
    for i, (title, fig) in enumerate(figures or []):
        html = fig.to_html(
            full_html=False,
            include_plotlyjs=(i == 0),
            config={"displaylogo": False, "responsive": True},
        )
        out.append((title, html))
    return out


def generate_report(
    analysis: AnalysisResult,
    fmt: Literal["html", "pdf"] = "html",  # noqa: A002 - matches the contract
    figures: list[tuple[str, Any]] | None = None,
    explanations: list[str] | None = None,
    data: pd.DataFrame | None = None,
) -> bytes:
    """Return the report file's bytes.

    ``figures`` are ``(title, plotly Figure)`` pairs. ``None`` (the default) builds them
    from the result with :func:`default_figures`; pass ``[]`` for a report without charts.
    ``data`` is the analysed DataFrame; statistics reports need it for their charts. It is
    used only to draw charts, which hold aggregates (bin counts, quartiles), not rows.
    ``explanations`` defaults to the template explanations for ``analysis``.
    The PDF ignores ``figures`` and ``data``: it draws its own charts from the result.
    """
    if fmt not in ("html", "pdf"):
        raise DoomValidationError(f"Unknown report format {fmt!r}.", "Use 'html' or 'pdf'.")

    context = report_context(analysis, explanations)
    if fmt == "pdf":
        return _render_pdf(context)

    html = _env.get_template("report.html.j2").render(
        **context,
        figures=_figures_html(default_figures(analysis, data) if figures is None else figures),
    )
    return html.encode("utf-8")


def _render_pdf(context: dict[str, Any]) -> bytes:
    try:
        from doom.reporting.pdf import render_pdf
    except ImportError as exc:
        if not (exc.name or "").startswith("reportlab"):
            raise
        raise DoomValidationError(
            "PDF reports need the ReportLab package, which isn't installed.",
            "Run: python -m pip install -r requirements.txt, or download the HTML report.",
        ) from exc
    return render_pdf(context)


def _stat_names(statistics: StatisticsResult) -> list[str]:
    """Every statistic any column has, in order.

    A column can lack some (one value has no spread), so the first column isn't enough.
    """
    longest_first = sorted(statistics.summary.values(), key=len, reverse=True)
    return list(dict.fromkeys(name for stats in longest_first for name in stats))


def report_context(
    analysis: AnalysisResult, explanations: list[str] | None = None
) -> dict[str, Any]:
    """What every report format shows, taken from the result object only."""
    r = analysis.results
    experiment = r if isinstance(r, ExperimentResult) else None
    clustering = r if isinstance(r, ClusteringResult) else None
    statistics = r if isinstance(r, StatisticsResult) else None

    metric_rows: list[dict[str, Any]] = []
    if experiment:
        for m in METRICS[experiment.task]:
            if m in experiment.holdout_metrics:
                metric_rows.append(
                    {
                        "name": m,
                        "model": experiment.holdout_metrics[m],
                        "baseline": experiment.baseline_holdout_metrics.get(m),
                        "primary": m == experiment.metric,
                        "lower_better": m in LOWER_IS_BETTER,
                    }
                )

    importance = None
    if experiment and experiment.feature_importance:
        importance = ranked_importance(experiment)[:10]

    return {
        "a": analysis,
        "p": analysis.profile,
        "plan": analysis.plan,
        "experiment": experiment,
        "clustering": clustering,
        "statistics": statistics,
        "stat_names": _stat_names(statistics) if statistics else [],
        "metric_rows": metric_rows,
        "importance": importance,
        "importance_label": importance_label(experiment) if experiment else None,
        "explanations": explanations if explanations is not None else explain(analysis),
        "run_metadata": getattr(r, "run_metadata", None),
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "version": __version__,
    }
