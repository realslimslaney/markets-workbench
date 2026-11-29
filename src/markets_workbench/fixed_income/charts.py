"""Bond charts over an existing analysis, with explicit quote units.

Each figure takes a :class:`~markets_workbench.chart_theme.ChartTheme`; the default,
:data:`~markets_workbench.chart_theme.LIGHT`, is the reference palette of exported figures.
"""

from __future__ import annotations

import plotly.graph_objects as go

from markets_workbench.chart_theme import LIGHT, ChartTheme
from markets_workbench.chart_theme import layout as _layout
from markets_workbench.fixed_income import bond
from markets_workbench.fixed_income.bond_config import BondRun


def price_yield(result: BondRun, *, theme: ChartTheme = LIGHT) -> go.Figure:
    """Maturity clean quote per 100 against annual street yield, with the current quote."""
    center = result.measures.ytm
    width = max(0.04, abs(center) * 0.5)
    low = max(-result.config.terms.bond.frequency + 0.001, center - width)
    high = center + width
    yields = [low + (high - low) * i / 80 for i in range(81)]
    prices = [
        bond.price_from_yield(result.config.terms.bond, y, result.settlement).clean for y in yields
    ]
    figure = go.Figure(
        go.Scatter(
            x=[100 * y for y in yields],
            y=prices,
            mode="lines",
            name="Promised maturity flows",
            line_color=theme.series[0],
        )
    )
    figure.add_trace(
        go.Scatter(
            x=[center * 100],
            y=[result.price.clean],
            mode="markers",
            name="Displayed quote",
            marker=dict(size=11, color=theme.series[1]),
        )
    )
    _layout(figure, title="Price and yield: promised maturity cash flows", height=350, theme=theme)
    figure.update_xaxes(title="Annual street yield (%)")
    figure.update_yaxes(title="Clean price per 100 face")
    return figure


def scenario_heatmap(result: BondRun, *, theme: ChartTheme = LIGHT) -> go.Figure:
    """Rate/spread axes in bp; color and hover show percentage horizon total return."""
    h = result.config.horizon
    cells = {
        (r["rate_shift_bp"], r["spread_shift_bp"]): r for r in result.scenarios.iter_rows(named=True)
    }
    values = [
        [
            None
            if cells[(rate, spread)]["total_return"] is None
            else 100 * cells[(rate, spread)]["total_return"]
            for spread in h.spread_shifts_bp
        ]
        for rate in h.rate_shifts_bp
    ]
    figure = go.Figure(
        go.Heatmap(
            x=h.spread_shifts_bp,
            y=h.rate_shifts_bp,
            z=values,
            colorscale=[[0, theme.series[1]], [0.5, theme.surface], [1, theme.series[0]]],
            zmid=0,
            colorbar=dict(title="Total return (%)"),
            hoverongaps=False,
            hovertemplate="Rate %{y:g} bp<br>Spread %{x:g} bp<br>Total return %{z:.2f}%<extra></extra>",
        )
    )
    _layout(figure, title="Horizon total return by rate and spread shift", height=350, theme=theme)
    figure.update_xaxes(title="Spread shift (bp)")
    figure.update_yaxes(title="Treasury rate shift (bp)")
    return figure
