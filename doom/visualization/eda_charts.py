"""Plotly charts for exploratory data analysis."""

from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from doom.contracts import DatasetProfile, StatisticsResult

# D.O.O.M. visual identity
_BACKGROUND = "#101713"
_SURFACE = "#202A24"
_GREEN = "#315942"
_RED = "#98243E"
_SILVER = "#CCD5CE"
_GOLD = "#C4A474"
_GRID = "#35473B"


def _apply_theme(
    figure: go.Figure,
    title: str,
    height: int = 530,
) -> go.Figure:
    """Apply the D.O.O.M. visual identity to a chart."""

    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor=_BACKGROUND,
        plot_bgcolor=_SURFACE,
        font={
            "family": "Arial",
            "size": 13,
            "color": _SILVER,
        },
        title={
            "text": title,
            "font": {
                "size": 22,
                "color": _SILVER,
            },
            "x": 0.035,
        },
        height=height,
        margin={
            "l": 70,
            "r": 40,
            "t": 95,
            "b": 70,
        },
        hoverlabel={
            "bgcolor": _SURFACE,
            "font_color": _SILVER,
            "bordercolor": _GOLD,
        },
    )

    figure.update_xaxes(
        gridcolor=_GRID,
        zeroline=False,
        automargin=True,
    )

    figure.update_yaxes(
        gridcolor=_GRID,
        zeroline=False,
        automargin=True,
    )

    return figure


def _histogram(
    values: np.ndarray,
    column: str,
) -> go.Figure:
    """Create a histogram with adaptive bin counts."""

    bins = max(
        1,
        min(
            40,
            len(np.unique(values)),
            int(np.ceil(np.sqrt(values.size))),
        ),
    )

    counts, edges = np.histogram(values, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2

    intervals = np.column_stack((edges[:-1], edges[1:])).tolist()

    figure = go.Figure(
        go.Bar(
            x=centers.tolist(),
            y=counts.tolist(),
            width=np.diff(edges).tolist(),
            customdata=intervals,
            marker={
                "color": _RED,
                "line": {
                    "color": "#BF5369",
                    "width": 0.8,
                },
            },
            hovertemplate=(
                "Interval: %{customdata[0]:.3g} - "
                "%{customdata[1]:.3g}<br>"
                "Frequency: %{y}<extra></extra>"
            ),
        )
    )

    mean = float(values.mean())

    figure.add_vline(
        x=mean,
        line_color=_GOLD,
        line_width=2,
        line_dash="dash",
        annotation_text=f"Mean: {mean:.2f}",
        annotation_font_color=_GOLD,
        annotation_position="top right",
    )

    figure.update_layout(
        xaxis_title=escape(column),
        yaxis_title="Frequency",
        bargap=0,
    )

    figure.update_xaxes(showgrid=False)

    figure.update_yaxes(
        rangemode="tozero",
        tickformat=",d",
    )

    if counts.max() <= 10:
        figure.update_yaxes(dtick=1)

    title = f"Distribution of {escape(column)}<br><sup>{values.size:,} valid observations</sup>"

    return _apply_theme(figure, title)


def _box_plot(
    values: np.ndarray,
    column: str,
    summary: dict[str, float],
) -> go.Figure:
    """Create a box plot using quartiles and IQR whiskers."""

    q1 = summary["q1"]
    q3 = summary["q3"]
    median = summary["median"]

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    inside = values[(values >= lower_bound) & (values <= upper_bound)]

    figure = go.Figure(
        go.Box(
            name=escape(column),
            q1=[q1],
            median=[median],
            q3=[q3],
            lowerfence=[float(inside.min())],
            upperfence=[float(inside.max())],
            boxpoints=False,
            fillcolor=_GREEN,
            line={
                "color": _GOLD,
                "width": 2,
            },
        )
    )

    figure.update_layout(
        yaxis_title=escape(column),
        showlegend=False,
    )

    figure.update_xaxes(showgrid=False)

    outliers = int(summary["outlier_count"])

    title = (
        f"Box plot: {escape(column)}"
        f"<br><sup>Potential outliers: {outliers} "
        "(individual points not shown)</sup>"
    )

    return _apply_theme(figure, title)


def _missingness(profile: DatasetProfile) -> go.Figure:
    """Create a missing values chart."""

    columns = profile.columns

    counts = [profile.missing.get(column, 0) for column in columns]

    percentages = [count / profile.n_rows * 100 if profile.n_rows else 0.0 for count in counts]

    figure = go.Figure(
        go.Bar(
            x=counts,
            y=[escape(column) for column in columns],
            orientation="h",
            customdata=percentages,
            marker_color=_RED,
            hovertemplate=(
                "%{y}<br>Missing: %{x}<br>Percentage: %{customdata:.2f}%<extra></extra>"
            ),
        )
    )

    figure.update_layout(
        xaxis_title="Missing values",
        yaxis={"autorange": "reversed"},
    )

    figure.update_xaxes(
        rangemode="tozero",
        tickformat=",d",
    )

    if not any(counts):
        figure.add_annotation(
            text="No missing values detected",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font={
                "color": "#91AE99",
                "size": 17,
            },
        )

    return _apply_theme(
        figure,
        "Missing values by column",
        height=max(430, min(1200, len(columns) * 35 + 150)),
    )


def _correlation_heatmap(
    result: StatisticsResult,
) -> go.Figure:
    """Create a high-contrast Pearson correlation heatmap."""

    columns = list(result.correlations)

    labels = [escape(column.replace("_", " ").title()) for column in columns]

    matrix = [[result.correlations[column].get(other) for other in columns] for column in columns]

    figure = go.Figure(
        go.Heatmap(
            x=labels,
            y=labels,
            z=matrix,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[
                [0.00, "#A51E43"],
                [0.25, "#97415B"],
                [0.425, "#66505B"],
                [0.50, "#41484D"],
                [0.575, "#4A675A"],
                [0.75, "#327D61"],
                [1.00, "#16865B"],
            ],
            xgap=2,
            ygap=2,
            texttemplate=("%{z:.2f}" if len(columns) <= 15 else None),
            textfont={
                "color": "#FFFFFF",
                "size": 12,
            },
            colorbar={
                "title": "Correlation",
                "tickvals": [
                    -1,
                    -0.75,
                    -0.5,
                    -0.25,
                    0,
                    0.25,
                    0.5,
                    0.75,
                    1,
                ],
                "thickness": 20,
                "outlinewidth": 0,
            },
            hoverongaps=False,
            hovertemplate=("%{x} / %{y}<br>Pearson correlation: %{z:.3f}<extra></extra>"),
        )
    )

    figure.update_layout(
        xaxis={
            "tickangle": -45,
            "showgrid": False,
        },
        yaxis={
            "autorange": "reversed",
            "showgrid": False,
        },
    )

    figure = _apply_theme(
        figure,
        "<b>Pearson correlation matrix</b>",
        height=max(580, min(1100, len(columns) * 40 + 200)),
    )

    figure.update_xaxes(showgrid=False)
    figure.update_yaxes(showgrid=False)

    return figure


def eda_figures(
    df: pd.DataFrame,
    profile: DatasetProfile,
    result: StatisticsResult,
) -> list[tuple[str, go.Figure]]:
    """Return D.O.O.M. styled exploratory data analysis figures."""

    figures = []

    for column, summary in result.summary.items():
        values = df[column].dropna().to_numpy(dtype=float)
        values = values[np.isfinite(values)]

        if values.size == 0:
            continue

        figures.append(
            (
                f"Histogram: {column}",
                _histogram(values, column),
            )
        )

        figures.append(
            (
                f"Box plot: {column}",
                _box_plot(values, column, summary),
            )
        )

    figures.append(
        (
            "Missing values",
            _missingness(profile),
        )
    )

    if result.correlations:
        figures.append(
            (
                "Correlation heatmap",
                _correlation_heatmap(result),
            )
        )

    return figures
