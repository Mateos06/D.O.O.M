"""Plotly figures built from Model Intelligence results."""

from __future__ import annotations

from collections import defaultdict
from html import escape
from textwrap import wrap

import plotly.graph_objects as go

from doom.agent.explanations import importance_caveat, importance_label, metric_name, model_name
from doom.contracts import LOWER_IS_BETTER, ClusteringResult, ExperimentResult

_MODEL_COLOR = "#2563a6"
_BASELINE_COLOR = "#a45d12"
#: Scatter plots with more points than this draw with WebGL. SVG markers (go.Scatter)
#: make the browser crawl with tens of thousands of points, in the app and the report.
WEBGL_POINTS = 5_000


def _scatter(n_points: int) -> type[go.Scatter] | type[go.Scattergl]:
    return go.Scattergl if n_points > WEBGL_POINTS else go.Scatter


def experiment_figures(result: ExperimentResult) -> list[tuple[str, go.Figure]]:
    """Return report-ready figures for the available supervised diagnostics."""
    metric = metric_name(result.metric)
    direction = "lower is better" if result.metric in LOWER_IS_BETTER else "higher is better"
    leaderboard = go.Figure(
        go.Bar(
            x=[score.cv_mean for score in result.leaderboard],
            y=[
                "Dummy baseline" if score.is_baseline else model_name(score.name)
                for score in result.leaderboard
            ],
            error_x={"type": "data", "array": [score.cv_std for score in result.leaderboard]},
            customdata=[score.cv_std for score in result.leaderboard],
            hovertemplate="%{y}<br>Mean: %{x:.3f}<br>Fold SD: %{customdata:.3f}<extra></extra>",
            marker_color=[
                _BASELINE_COLOR if score.is_baseline else _MODEL_COLOR
                for score in result.leaderboard
            ],
            orientation="h",
        )
    )
    leaderboard.update_layout(
        template="plotly_white",
        xaxis_title=f"Mean CV {metric} ({direction})",
        yaxis={"autorange": "reversed", "automargin": True},
    )
    figures = [("Cross-validation leaderboard", leaderboard)]

    if result.task == "classification" and (matrix := result.chart_data.get("confusion_matrix")):
        labels = [escape(label) for label in matrix["labels"]]
        confusion = go.Figure(
            go.Heatmap(
                x=labels,
                y=labels,
                z=matrix["counts"],
                texttemplate="%{z}",
                colorscale="Blues",
                colorbar_title="Rows",
                hovertemplate="Actual %{y}<br>Predicted %{x}<br>Rows %{z}<extra></extra>",
            )
        )
        confusion.update_layout(
            template="plotly_white",
            xaxis={"title": "Predicted class", "type": "category"},
            yaxis={"title": "Actual class", "type": "category", "autorange": "reversed"},
        )
        figures.append(("Holdout confusion matrix", confusion))

    if result.task == "regression" and (residuals := result.chart_data.get("residuals")):
        residual_plot = go.Figure(
            _scatter(len(residuals["predicted"]))(
                x=residuals["predicted"],
                y=residuals["residual"],
                mode="markers",
                marker={"color": _MODEL_COLOR, "opacity": 0.6},
            )
        )
        residual_plot.add_hline(y=0, line_dash="dash", line_color="#64748b")
        residual_plot.update_layout(
            template="plotly_white", xaxis_title="Predicted value", yaxis_title="Actual − predicted"
        )
        figures.append(("Holdout residuals", residual_plot))

    if result.feature_importance:
        figures.append(("Feature importance", _importance_figure(result)))
    return figures


def _importance_figure(result: ExperimentResult) -> go.Figure:
    importance = result.feature_importance or {}
    highest = sorted(importance.items(), key=lambda item: abs(item[1]), reverse=True)[:10]
    caveat = importance_caveat(result)
    note = f"{caveat} Feature importance measures association, not causation.".strip()
    figure = go.Figure(
        go.Bar(
            x=[value for _, value in highest],
            y=[escape(name) for name, _ in highest],
            marker_color=_MODEL_COLOR,
            orientation="h",
        )
    )
    figure.update_layout(
        template="plotly_white",
        xaxis_title=importance_label(result),
        yaxis={"autorange": "reversed", "automargin": True},
        margin={"b": 130},
    )
    figure.add_annotation(
        x=0,
        y=0,
        yshift=-56,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="top",
        text="<br>".join(wrap(note, width=54)),
        align="left",
        showarrow=False,
    )
    return figure


def clustering_figures(result: ClusteringResult) -> list[tuple[str, go.Figure]]:
    """Return the PCA projection and the two K-Means sweep figures."""
    points: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for label, point in zip(result.labels, result.pca_projection, strict=True):
        points[label].append(point)

    projection = go.Figure()
    trace = _scatter(len(result.labels))
    for label, coordinates in sorted(points.items()):
        projection.add_trace(
            trace(
                x=[x for x, _ in coordinates],
                y=[y for _, y in coordinates],
                mode="markers",
                name=f"Cluster {label}",
            )
        )
    axis_titles = [
        f"PC {index + 1} ({variance:.1%} explained)"
        for index, variance in enumerate(result.explained_variance[:2])
    ]
    projection.update_layout(
        template="plotly_white",
        xaxis_title=axis_titles[0] if axis_titles else "PC 1",
        yaxis_title=axis_titles[1] if len(axis_titles) > 1 else "PC 2",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
    )
    return [
        ("PCA cluster projection", projection),
        ("Silhouette by k", _cluster_sweep(result.silhouette_by_k, result.k, "Silhouette score")),
        ("Inertia by k", _cluster_sweep(result.inertia_by_k, result.k, "Inertia")),
    ]


def _cluster_sweep(scores: dict[int, float], selected_k: int, metric: str) -> go.Figure:
    counts = sorted(scores)
    figure = go.Figure(
        go.Scatter(
            x=counts,
            y=[scores[k] for k in counts],
            mode="lines+markers",
            line={"color": _MODEL_COLOR},
            marker={"size": [12 if k == selected_k else 6 for k in counts]},
        )
    )
    figure.update_layout(
        template="plotly_white",
        xaxis={"title": "Number of clusters (k)", "tickmode": "array", "tickvals": counts},
        yaxis_title=metric,
    )
    return figure
