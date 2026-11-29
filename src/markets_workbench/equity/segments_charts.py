"""Charts for the segment DCF (:mod:`markets_workbench.equity.segments`).

Two figures in the style of :mod:`markets_workbench.equity.implied_charts`: revenue stacked
by business over the explicit years, and the value per share each business contributes.
Pure: a frame in, a Plotly figure out.
"""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl

from markets_workbench import chart_theme
from markets_workbench.equity import segments as sg


def _color(index: int, theme: chart_theme.ChartTheme) -> str:
    return theme.series[index % len(theme.series)]


def revenue_figure(
    segment_projection: pl.DataFrame,
    *,
    title: str = "Revenue by business",
    theme: chart_theme.ChartTheme = chart_theme.LIGHT,
) -> go.Figure:
    """Revenue of each business in each explicit year, stacked, in billions of dollars."""
    fig = go.Figure()
    labels = segment_projection.get_column("label").unique(maintain_order=True).to_list()
    for index, label in enumerate(labels):
        rows = segment_projection.filter(pl.col("label") == label)
        fig.add_bar(
            name=label,
            x=rows.get_column("year").to_list(),
            y=[value / 1e9 for value in rows.get_column("revenue")],
            marker_color=_color(index, theme),
            hovertemplate=f"{label}, year %{{x}}: $%{{y:,.1f}}B<extra></extra>",
        )
    fig.update_layout(barmode="stack", legend=dict(orientation="h", y=-0.2))
    fig.update_xaxes(title_text="Year", dtick=1)
    fig.update_yaxes(title_text="Revenue ($B)", tickprefix="$", ticksuffix="B")
    return chart_theme.layout(fig, title=title, height=420, theme=theme)


def value_figure(
    by_segment: pl.DataFrame,
    *,
    price: float | None = None,
    title: str = "Value per share by business",
    theme: chart_theme.ChartTheme = chart_theme.LIGHT,
) -> go.Figure:
    """The value per share each business contributes, with the net claims as the last bar.

    The bars sum to the value per share; ``price`` adds a dashed line at the share price.
    """
    labels = by_segment.get_column("label").to_list()
    values = by_segment.get_column("per_share").to_list()
    is_claims = [name == sg.NET_CLAIMS for name in by_segment.get_column("segment")]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=[
                theme.negative if claims else _color(index, theme)
                for index, claims in enumerate(is_claims)
            ],
            text=[f"{'-' if value < 0 else ''}${abs(value):,.2f}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{text} a share<extra></extra>",
        )
    )
    total = sum(values)
    fig.add_hline(
        y=total,
        line=dict(color=theme.text, dash="dot", width=1),
        annotation_text=f"Value per share ${total:,.2f}",
        annotation_position="top left",
    )
    if price is not None:
        fig.add_hline(
            y=price,
            line=dict(color=theme.market, dash="dash", width=1.5),
            annotation_text=f"Price ${price:,.2f}",
            annotation_position="top right",
        )
    fig.update_yaxes(title_text="Dollars per share", tickprefix="$")
    return chart_theme.layout(fig, title=title, height=420, theme=theme)
