"""Plotly figures for the reverse DCF (:mod:`markets_workbench.equity.implied`).

Three views, each answering one question:

- :func:`implied_growth_heatmap`: what revenue growth does the price need, across a grid
  of target margins and discount rates? Sequential single-hue fill, values printed in
  every cell, the base case outlined.
- :func:`scenario_ladder_figure`: where do named scenarios land against the market's
  value? One dot per scenario, market values as reference lines.
- :func:`revenue_path_figure`: what does each scenario's revenue path look like, year by
  year, against the path the market price implies? Shows the fade from the growth phase.
- :func:`scenario_distribution_figure`: how is the weight spread across the scenario
  values? One bar per scenario at its equity value, as tall as its weight, with the
  expected value and the market values as reference lines.

Three serve the commitments and the funding plan (:mod:`markets_workbench.equity.commitments`,
:mod:`markets_workbench.equity.funding`): :func:`commitments_figure` (committed compute
against need), :func:`funding_figure` (year-end cash over the equity and debt that fund
it) and :func:`shares_figure` (the share count from today to the horizon).

Two more serve the forward models (:mod:`markets_workbench.equity.valuation_config`):

- :func:`value_heatmap`: what is a share worth across a grid of two inputs? Per-share
  values printed in every cell, a diverging fill centered on the price when one is given.
- :func:`valuation_summary_figure`: where does each model's value per share land against
  the price? One dot per model on one dollar axis, the price as a reference line.

Every figure takes a keyword ``theme``. The default, :data:`LIGHT`
(:data:`markets_workbench.chart_theme.LIGHT`), is the reference palette that the implied
report draws from; the Streamlit workbench passes
:data:`markets_workbench.equity.terminal.CHARTS`.

The shared theme (:class:`~markets_workbench.chart_theme.ChartTheme`, :data:`LIGHT`, the
layout, the colorscale and :func:`money`) lives in :mod:`markets_workbench.chart_theme`; the
names it had here stay importable as aliases of the same objects.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import replace
from typing import Any

import plotly.graph_objects as go
import polars as pl

from markets_workbench import chart_theme
from markets_workbench.chart_theme import LIGHT, MAX_SERIES, ChartTheme, money
from markets_workbench.equity import implied as im

# Old names of the shared theme, kept as aliases of the chart_theme objects.
_SURFACE = chart_theme.SURFACE
_TEXT = chart_theme.TEXT
_TEXT_SECONDARY = chart_theme.TEXT_SECONDARY
_GRID = chart_theme.GRID
_BLUE_RAMP = chart_theme.BLUE_RAMP
_SERIES = chart_theme.SERIES
_MARKET = chart_theme.MARKET
_DIVERGING = chart_theme.DIVERGING
_layout = chart_theme.layout
_colorscale = chart_theme.colorscale
#: Most paths :func:`revenue_path_figure` draws: each slot once solid, once dashed.
MAX_PATHS = 2 * MAX_SERIES

_LABELS = {
    "cost_of_capital": "Cost of capital",
    "target_margin": "Target operating margin",
    "sales_to_capital": "Sales to capital",
    "high_growth": "Growth in the high-growth phase",
    "failure_probability": "Probability of failure",
    "revenue_cagr": "Implied 10-year revenue CAGR",
    "terminal_revenue": "Implied year-10 revenue",
    "wacc": "WACC",
    "terminal_growth": "Terminal growth",
    "revenue_growth": "Revenue growth",
    "ebit_margin": "EBIT margin",
    "exit_ev_ebitda": "Exit EV/EBITDA",
    "terminal_roic": "Terminal ROIC",
    "per_share": "Value per share",
}

#: Display names for the ``model`` column of ``ValuationRun.summary()``.
MODEL_LABELS = {
    "fcff_gordon": "FCFF, Gordon terminal value",
    "fcff_exit": "FCFF, exit multiple",
    "residual_income": "Residual income",
    "ddm": "Dividend discount",
    "peer_ev_ebitda": "Peers, EV/EBITDA",
    "peer_ev_sales": "Peers, EV/Sales",
    "peer_pe": "Peers, P/E",
    "peer_pb": "Peers, P/B",
    "scenario_target": "Scenario target",
}


def _label(field: str) -> str:
    return _LABELS.get(field, field.replace("_", " ").capitalize())


def field_label(field: str) -> str:
    """Display name for an input or output field, as the chart axes use it."""
    return _label(field)


def _pct(x: float | None, digits: int = 0) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"


def _axis_pct(x: float) -> str:
    """Axis label with as many decimals as the value needs (27.5%, not 28%)."""
    text = f"{x * 100:.2f}".rstrip("0").rstrip(".")
    return f"{text}%"


#: Inputs that are multiples, not rates. Fields in ``_MONEY_FIELDS`` are dollars; every
#: other field on a grid (wacc, terminal_growth, revenue_growth, ebit_margin and the other
#: rates) is a percentage.
_MULTIPLE_FIELDS = frozenset({"sales_to_capital", "exit_ev_ebitda"})
_MONEY_FIELDS = frozenset({"revenue"})


def is_multiple(field: str) -> bool:
    return field in _MULTIPLE_FIELDS


def format_axis(field: str, x: float) -> str:
    """Axis label for an input value: 1.5x for a multiple, $2.0B for money, 27.5% for a rate."""
    if is_multiple(field):
        text = f"{x:.2f}".rstrip("0").rstrip(".")
        return f"{text}x"
    if field in _MONEY_FIELDS:
        return money(x)
    return _axis_pct(x)


def format_value(field: str, x: float | None) -> str:
    """Cell label for a solved value: 1.50x for a multiple, 37% for a rate."""
    if x is None:
        return "n/a"
    return f"{x:.2f}x" if is_multiple(field) else _pct(x)


def implied_growth_heatmap(
    grid: pl.DataFrame,
    *,
    row_field: str,
    col_field: str,
    value: str = "revenue_cagr",
    base: tuple[float, float] | None = None,
    title: str = "Revenue growth the price implies",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Heatmap of the solved value (default: implied revenue CAGR) over two inputs.

    ``grid`` is :func:`markets_workbench.equity.implied.implied_grid` output. Unsolved cells
    stay blank. ``base`` is the ``(row, col)`` pair to outline as the base case.
    """
    rows = sorted(grid.get_column(row_field).unique().to_list())
    cols = sorted(grid.get_column(col_field).unique().to_list())
    lookup = {
        (r, c): (v, rev)
        for r, c, v, rev in grid.select(row_field, col_field, value, "terminal_revenue").rows()
    }
    z = [[lookup.get((r, c), (None, None))[0] for c in cols] for r in rows]
    text = [
        [
            ""
            if lookup.get((r, c), (None, None))[0] is None
            else f"{format_value(value, lookup[(r, c)][0])}<br><span style='font-size:10px'>{money(lookup[(r, c)][1])}</span>"
            for c in cols
        ]
        for r in rows
    ]
    custom = [[money(lookup.get((r, c), (None, None))[1]) for c in cols] for r in rows]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=[format_axis(col_field, c) for c in cols],
            y=[format_axis(row_field, r) for r in rows],
            text=text,
            texttemplate="%{text}",
            textfont=dict(color=theme.cell_text, size=11),
            customdata=custom,
            colorscale=_colorscale(theme.ramp),
            colorbar=dict(
                title=dict(text=_label(value), side="right"),
                tickformat=".2f" if is_multiple(value) else ".0%",
                ticksuffix="x" if is_multiple(value) else "",
            ),
            hovertemplate=(
                f"{_label(col_field)}: %{{x}}<br>{_label(row_field)}: %{{y}}"
                f"<br>{_label(value)}: %{{z:{'.2f' if is_multiple(value) else '.1%'}}}"
                f"{'x' if is_multiple(value) else ''}"
                f"<br>Year-10 revenue: %{{customdata}}<extra></extra>"
            ),
            xgap=2,
            ygap=2,
            hoverongaps=False,
        )
    )
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if lookup.get((r, c), (None, None))[0] is None:
                fig.add_annotation(
                    x=j,
                    y=i,
                    xref="x",
                    yref="y",
                    text="no solution",
                    showarrow=False,
                    font=dict(color=theme.text_secondary, size=10),
                )
    if base is not None and base[0] in rows and base[1] in cols:
        i, j = rows.index(base[0]), cols.index(base[1])
        fig.add_shape(
            type="rect",
            x0=j - 0.5,
            x1=j + 0.5,
            y0=i - 0.5,
            y1=i + 0.5,
            xref="x",
            yref="y",
            line=dict(color=theme.text, width=2),
        )
    fig.update_xaxes(title_text=_label(col_field), type="category", showgrid=False)
    fig.update_yaxes(title_text=_label(row_field), type="category", showgrid=False)
    return _layout(fig, title=title, height=120 + 52 * len(rows), theme=theme)


def _nearest(values: list[float], x: float) -> int | None:
    """Index of the value in ascending ``values`` nearest ``x``, or None when ``x`` is off it.

    Any ``x`` between the first and last value has a nearest cell, however uneven the
    spacing. Past an end, ``x`` must lie within half that end's interval; a one-value axis
    matches only its value.
    """
    if not values:
        return None
    i = min(range(len(values)), key=lambda k: abs(values[k] - x))
    if values[0] <= x <= values[-1]:
        return i
    if len(values) == 1:
        tolerance = 1e-9
    elif x < values[0]:
        tolerance = (values[1] - values[0]) / 2
    else:
        tolerance = (values[-1] - values[-2]) / 2
    return i if abs(values[i] - x) <= tolerance + 1e-12 else None


def _dollars(x: float) -> str:
    return f"${x:,.0f}"


def _hover_axis(field: str, x: float) -> str:
    """Hover label for an input value: :func:`format_axis`, with money in whole dollars."""
    return f"${x:,.0f}" if field in _MONEY_FIELDS else format_axis(field, x)


def value_heatmap(
    grid: pl.DataFrame,
    *,
    row_field: str,
    col_field: str,
    value: str = "per_share",
    fmt: Callable[[float], str] = _dollars,
    base: tuple[float, float] | None = None,
    title: str = "Value per share",
    current: float | None = None,
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Heatmap of a model value over two inputs, such as the FCFF value per share.

    ``grid`` is :func:`markets_workbench.equity.valuation.sensitivity_grid` output: the two
    input columns, ``value`` and ``solved``. ``fmt`` writes a value as cell text, for
    example ``lambda v: f"${v:,.0f}"``. Cells sit at integer positions, with the
    :func:`format_axis` labels as tick text, so two inputs that share a rounded label
    ($2.0B) keep separate cells; the hover gives money inputs in whole dollars.
    ``base`` is the ``(row, col)`` pair of the current inputs, and the cell nearest it is
    outlined when the pair lies inside the grid, or past an edge by at most half the edge
    interval. With ``current`` (the share price) the fill diverges around it, red below
    and blue above, and the hover gives each cell's gap to it; without ``current`` the
    fill is the sequential blue ramp. Cells where ``solved`` is false stay blank and read
    "no solution".
    """
    if "solved" not in grid.columns:
        grid = grid.with_columns(pl.col(value).is_not_null().alias("solved"))
    rows = sorted(grid.get_column(row_field).unique().to_list())
    cols = sorted(grid.get_column(col_field).unique().to_list())
    lookup = {
        (r, c): x if ok and x is not None else None
        for r, c, x, ok in grid.select(row_field, col_field, value, "solved").rows()
    }
    z = [[lookup.get((r, c)) for c in cols] for r in rows]
    text = [["" if x is None else fmt(x) for x in row] for row in z]
    if current is not None:
        colorscale = _colorscale(theme.diverging)
        center: dict[str, Any] = {"zmid": current}
        gap = [
            ["" if x is None else f"<br>{x / current - 1:+.0%} against {fmt(current)}" for x in row]
            for row in z
        ]
    else:
        colorscale = _colorscale(theme.ramp)
        center = {}
        gap = [["" for _ in row] for row in z]
    # Hover text per cell, since the axes carry positions rather than input values.
    hover = [
        [
            f"{_label(col_field)}: {_hover_axis(col_field, c)}<br>"
            f"{_label(row_field)}: {_hover_axis(row_field, r)}<br>"
            f"{_label(value)}: {text[i][j]}{gap[i][j]}"
            for j, c in enumerate(cols)
        ]
        for i, r in enumerate(rows)
    ]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=list(range(len(cols))),
            y=list(range(len(rows))),
            text=text,
            texttemplate="%{text}",
            textfont=dict(color=theme.cell_text, size=11),
            customdata=hover,
            colorscale=colorscale,
            colorbar=dict(title=dict(text=_label(value), side="right")),
            hovertemplate="%{customdata}<extra></extra>",
            xgap=2,
            ygap=2,
            hoverongaps=False,
            **center,
        )
    )
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if lookup.get((r, c)) is None:
                fig.add_annotation(
                    x=j,
                    y=i,
                    xref="x",
                    yref="y",
                    text="no solution",
                    showarrow=False,
                    font=dict(color=theme.text_secondary, size=10),
                )
    if base is not None:
        i, j = _nearest(rows, base[0]), _nearest(cols, base[1])
        if i is not None and j is not None:
            fig.add_shape(
                type="rect",
                x0=j - 0.5,
                x1=j + 0.5,
                y0=i - 0.5,
                y1=i + 0.5,
                xref="x",
                yref="y",
                line=dict(color=theme.text, width=2),
            )
    fig.update_xaxes(
        title_text=_label(col_field),
        type="linear",
        tickmode="array",
        tickvals=list(range(len(cols))),
        ticktext=[format_axis(col_field, c) for c in cols],
        showgrid=False,
    )
    fig.update_yaxes(
        title_text=_label(row_field),
        type="linear",
        tickmode="array",
        tickvals=list(range(len(rows))),
        ticktext=[format_axis(row_field, r) for r in rows],
        showgrid=False,
    )
    return _layout(fig, title=title, height=120 + 52 * len(rows), theme=theme)


def valuation_summary_figure(
    summary: pl.DataFrame,
    *,
    price: float,
    title: str = "Value per share by model against the price",
    cross_checks: Collection[str] = (),
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Dot per model at its value per share, with the share price as a reference line.

    ``summary`` is ``ValuationRun.summary()`` output (model, value_per_share,
    upside_vs_price), drawn top to bottom in row order under the names in
    :data:`MODEL_LABELS`. Models in ``cross_checks`` (the FCFF values under an insurer
    lens) are drawn as open dots and labeled as cross-checks. One dollar axis, never a
    second one.
    """
    models = summary.get_column("model").to_list()
    values = summary.get_column("value_per_share").to_list()
    upside = summary.get_column("upside_vs_price").to_list()
    labels = [
        MODEL_LABELS.get(m, m) + (" (cross-check)" if m in cross_checks else "") for m in models
    ]
    fig = go.Figure(
        go.Scatter(
            x=values,
            y=labels,
            mode="markers+text",
            marker=dict(
                color=theme.series[0],
                size=12,
                symbol=["circle-open" if m in cross_checks else "circle" for m in models],
                line=dict(
                    color=[theme.series[0] if m in cross_checks else theme.outline for m in models],
                    width=2,
                ),
            ),
            text=[f"${x:,.2f} ({u:+.0%})" for x, u in zip(values, upside, strict=True)],
            textposition="middle right",
            textfont=dict(color=theme.text, size=11),
            hovertemplate="%{y}<br>Value per share: %{text}<extra></extra>",
            cliponaxis=False,
            showlegend=False,
        )
    )
    fig.add_vline(x=price, line=dict(color=theme.market, width=2, dash="dash"))
    fig.add_annotation(
        x=price,
        y=1.0,
        yref="paper",
        text=f"Price ${price:,.2f}",
        showarrow=False,
        yanchor="bottom",
        font=dict(color=theme.market, size=11),
    )
    if not models:
        fig.add_annotation(
            text="No model produced a value per share",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
            font=dict(color=theme.text_secondary, size=12),
        )
    lo, hi = min([*values, price]), max([*values, price])
    span = (hi - lo) or abs(hi) or 1.0
    fig.update_xaxes(
        title_text="Value per share", tickprefix="$", range=[lo - 0.08 * span, hi + 0.35 * span]
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, title=title, height=140 + 44 * max(len(models), 1), theme=theme)


def scenario_ladder_figure(
    table: pl.DataFrame,
    *,
    market: dict[str, float],
    title: str = "Scenario values against the market",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Dot per scenario on an equity-value axis, with market values as reference lines.

    ``table`` is :func:`markets_workbench.equity.implied.scenario_table` output; ``market``
    maps a label (for example ``"IPO low"``) to an equity value in dollars.
    """
    names = table.get_column("scenario").to_list()
    values = table.get_column("equity_value").to_list()
    cagr = table.get_column("revenue_cagr").to_list()
    margins = table.get_column("target_margin").to_list()
    fig = go.Figure(
        go.Scatter(
            x=values,
            y=names,
            mode="markers+text",
            marker=dict(color=theme.series[0], size=12, line=dict(color=theme.outline, width=2)),
            text=[money(v) for v in values],
            textposition="middle right",
            textfont=dict(color=theme.text, size=11),
            customdata=list(zip(cagr, margins, strict=True)),
            hovertemplate=(
                "%{y}<br>Equity value: %{text}<br>Revenue CAGR: %{customdata[0]:.1%}"
                "<br>Target margin: %{customdata[1]:.0%}<extra></extra>"
            ),
            cliponaxis=False,
        )
    )
    xmax = max([*values, *market.values()], default=1.0)
    xmin = min([0.0, *values, *market.values()])
    _market_lines(fig, market, xmin, xmax, theme=theme)
    fig.update_xaxes(
        title_text="Equity value", tickprefix="$", range=[xmin * 1.05, xmax * 1.25], showgrid=True
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _layout(fig, title=title, height=140 + 44 * len(names), theme=theme)


def _market_lines(
    fig: go.Figure,
    market: Mapping[str, float],
    xmin: float,
    xmax: float,
    *,
    stagger: bool = False,
    theme: ChartTheme = LIGHT,
) -> None:
    """Dashed vertical line per market value, labeled above the plot.

    Lines within 2% of the axis span (``xmax - xmin``) share one label, so the labels
    never overlap. With ``stagger`` every second label, left to right, sits one text row
    higher, for lines far enough apart to keep their own labels but too close for the
    labels to sit side by side; the figure then needs about 14px more top margin.
    """
    groups: list[tuple[float, list[str]]] = []
    for label, x in sorted(market.items(), key=lambda kv: kv[1]):
        if groups and abs(x - groups[-1][0]) <= 0.02 * (xmax - xmin):
            groups[-1][1].append(label)
        else:
            groups.append((x, [label]))
    for i, (x, labels) in enumerate(groups):
        fig.add_vline(x=x, line=dict(color=theme.market, width=2, dash="dash"))
        fig.add_annotation(
            x=x,
            y=1.0,
            yref="paper",
            text=f"{' / '.join(labels)} {money(x)}",
            showarrow=False,
            yanchor="bottom",
            font=dict(color=theme.market, size=11),
            **({"yshift": 14} if stagger and i % 2 else {}),
        )


def _bar_labels(
    values: list[float], weights: list[float], names: list[str], *, char: float, dy: float
) -> list[str]:
    """Bar text for :func:`scenario_distribution_figure`, one entry per bar.

    Two centered labels overlap when their bars are closer on the value axis than half
    their combined length, taking ``char`` as the axis width of one character, and their
    tops are within ``dy``. Such bars share one label on the first bar of the group, the
    names joined by " / " from left to right; the others print nothing. A merged label
    is wider, so the pass repeats at the new lengths until no two labels overlap.
    """
    groups = [[i] for i in range(len(values))]

    def label(group: list[int]) -> str:
        return " / ".join(names[k] for k in sorted(group, key=lambda k: values[k]))

    merged = True
    while merged:
        merged = False
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if not (groups[i] and groups[j]):
                    continue
                reach = char * (len(label(groups[i])) + len(label(groups[j]))) / 2
                if abs(values[j] - values[i]) <= reach and abs(weights[j] - weights[i]) <= dy:
                    groups[i] += groups[j]
                    groups[j] = []
                    merged = True
    return [label(g) if g else "" for g in groups]


def scenario_distribution_figure(
    weighted: pl.DataFrame,
    *,
    market: Mapping[str, float],
    title: str = "Scenario distribution",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Bar per scenario at its equity value, as tall as its weight.

    ``weighted`` is :func:`markets_workbench.equity.implied.weighted_scenarios` output; the
    ``expected value`` row is dropped and the weights renormalized to 100%. Scenarios
    with zero weight are left out, as in
    :func:`~markets_workbench.equity.implied.scenario_distribution`: a bar of no height
    would carry no visible label. Each bar is about 1.5% of the axis span wide and
    carries the scenario name above it. Bars are drawn tallest first with a light
    outline, so a shorter bar that overlaps a taller one stays visible in front of it;
    bars whose names would print over each other share one label (names joined by
    " / "), as close market lines do. A dotted line marks the expected value (the
    weighted mean) and dashed lines the ``market`` values, labeled as in
    :func:`scenario_ladder_figure` with every second label one row higher.
    """
    rows = weighted.filter(pl.col("scenario") != im.EXPECTED_VALUE)
    raw = rows.get_column("probability").to_list()
    total = sum(raw)
    shares = [p / total for p in raw] if total > 0 else raw
    # weighted scenarios only, tallest first, scenario order kept among equal weights
    order = sorted((i for i in range(rows.height) if shares[i] > 0), key=lambda i: -shares[i])
    names = [rows.get_column("scenario")[i] for i in order]
    values = [rows.get_column("equity_value")[i] for i in order]
    weights = [shares[i] for i in order]
    expected = sum(w * x for w, x in zip(weights, values, strict=True))
    xmax = max([*values, *market.values(), expected], default=1.0)
    xmin = min([0.0, *values, *market.values(), expected])
    span = (xmax - xmin) or abs(xmax) or 1.0
    top = max(weights, default=0.0) or 1.0
    fig = go.Figure(
        go.Bar(
            x=values,
            y=weights,
            width=[0.015 * span] * len(values),
            marker=dict(color=theme.series[0], line=dict(color=theme.surface, width=1)),
            # about 6px a character on a plot about 800px wide that shows 1.12 spans
            text=_bar_labels(values, weights, names, char=0.0084 * span, dy=0.06 * top),
            textposition="outside",
            constraintext="none",
            textfont=dict(color=theme.text, size=11),
            customdata=[[n, money(v)] for n, v in zip(names, values, strict=True)],
            hovertemplate=(
                "%{customdata[0]}<br>Equity value: %{customdata[1]}<br>Weight: %{y:.0%}"
                "<extra></extra>"
            ),
            cliponaxis=False,
            showlegend=False,
        )
    )
    fig.add_vline(x=expected, line=dict(color=theme.text, width=1.5, dash="dot"))
    fig.add_annotation(
        x=expected,
        y=1.0,
        yref="paper",
        text=f"Expected value {money(expected)}",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        xshift=4,
        bgcolor=theme.surface,
        font=dict(color=theme.text, size=11),
    )
    _market_lines(fig, market, xmin, xmax, stagger=True, theme=theme)
    fig.update_xaxes(
        title_text="Equity value",
        tickprefix="$",
        range=[xmin - 0.04 * span, xmax + 0.08 * span],
        showgrid=True,
    )
    fig.update_yaxes(title_text="Weight", tickformat=".0%", range=[0, top * 1.35], showgrid=True)
    _layout(fig, title=title, height=380, theme=theme)
    # room for the second row of market labels
    fig.update_layout(margin=dict(t=88))
    return fig


def revenue_path_figure(
    inputs: im.DcfInputs,
    scenarios: dict[str, dict[str, Any]],
    *,
    title: str = "Revenue paths by scenario",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Line per scenario of projected revenue, year 0 to the horizon.

    Scenarios keep their insertion order and take categorical colors in that fixed
    order; the first scenario is drawn heaviest. Past :data:`MAX_SERIES` scenarios the
    palette starts again in dashed lines, so the ninth path is the first color dashed.
    More than :data:`MAX_PATHS` scenarios is an error: fold the rest or make a second
    chart.
    """
    if len(scenarios) > MAX_PATHS:
        raise ValueError(f"at most {MAX_PATHS} scenarios per chart")
    fig = go.Figure()
    ends: list[tuple[float, str, int]] = []
    last_year = 0
    for i, (name, overrides) in enumerate(scenarios.items()):
        case = replace(inputs, **overrides)
        proj = im.project(case)
        years = [0, *proj.get_column("year").to_list()]
        revenue = [case.revenue, *proj.get_column("revenue").to_list()]
        growth = [None, *proj.get_column("growth").to_list()]
        fig.add_trace(
            go.Scatter(
                x=years,
                y=revenue,
                mode="lines",
                name=name,
                line=dict(
                    color=theme.series[i % MAX_SERIES],
                    width=2.6 if i == 0 else 2,
                    dash="dash" if i >= MAX_SERIES else "solid",
                ),
                customdata=[g if g is not None else float("nan") for g in growth],
                hovertemplate=(
                    f"{name}<br>Year %{{x}}: %{{y:$,.3s}}<br>Growth %{{customdata:.1%}}<extra></extra>"
                ),
            )
        )
        ends.append((revenue[-1], name, i))
        last_year = years[-1]
    # Direct labels at the line ends, pushed apart where two paths finish close together.
    ymax = max((y for y, _, _ in ends), default=1.0)
    min_gap = 0.045 * ymax
    placed = []
    for y, name, i in sorted(ends):
        y_label = y if not placed else max(y, placed[-1] + min_gap)
        placed.append(y_label)
        fig.add_annotation(
            x=last_year,
            y=y_label,
            text=f"{name} {money(y)}",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font=dict(color=theme.series[i % MAX_SERIES], size=11),
        )
    fig.update_xaxes(title_text="Year", dtick=1, range=[0, last_year * 1.3])
    fig.update_yaxes(title_text="Revenue", tickprefix="$", tickformat=".3s")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        hovermode="x unified",
    )
    fig.update_layout(margin=dict(r=140))
    return _layout(fig, title=title, height=420, theme=theme)


def commitments_figure(
    frame: pl.DataFrame,
    *,
    title: str = "Committed compute against the compute the revenue path needs",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Committed spend as stacked columns and the compute need as a line, by calendar year.

    ``frame`` is :func:`markets_workbench.equity.commitments.overlay` for one case: the
    columns stack firm commitments and the weighted conditional ones, and the line is the
    revenue path's compute need. Where the columns stand above the line, capacity is
    paid for and not used. One dollar axis; the categories take the first three series
    colors in a fixed order.
    """
    years = frame.get_column("calendar_year").to_list()
    fig = go.Figure()
    for column, name, color in (
        ("committed_firm", "Committed, firm", theme.series[1]),
        ("committed_conditional", "Committed, conditional", theme.series[2]),
    ):
        fig.add_trace(
            go.Bar(
                x=years,
                y=frame.get_column(column).to_list(),
                name=name,
                marker=dict(color=color, line=dict(color=theme.surface, width=2)),
                hovertemplate=f"{name}: %{{y:$,.3s}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=frame.get_column("compute_need").to_list(),
            mode="lines+markers",
            name="Compute the revenue path needs",
            line=dict(color=theme.series[0], width=2.6),
            marker=dict(size=8, color=theme.series[0], line=dict(color=theme.surface, width=2)),
            hovertemplate="Compute need: %{y:$,.3s}<extra></extra>",
        )
    )
    fig.update_xaxes(title_text="Calendar year", dtick=1)
    fig.update_yaxes(
        title_text="Dollars a year", tickprefix="$", tickformat=".3s", rangemode="tozero"
    )
    fig.update_layout(
        barmode="stack",
        bargap=0.45,
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        hovermode="x unified",
    )
    return _layout(fig, title=title, height=420, theme=theme)


def funding_figure(
    frame: pl.DataFrame,
    *,
    minimum_cash: float | None = None,
    title: str = "Cash and how it is funded",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Year-end cash as a line over the year's funding as stacked columns, by calendar year.

    ``frame`` is :attr:`markets_workbench.equity.funding.FundingResult.frame` for one case. The
    columns stack equity raised (gross) and debt issued; the line is cash after funding.
    ``minimum_cash`` draws the minimum balance as a dashed reference line. One dollar axis;
    the series take the first three colors in a fixed order (cash, equity, debt).
    """
    years = frame.get_column("calendar_year").to_list()
    fig = go.Figure()
    for column, name, color in (
        ("equity_raised", "Equity raised", theme.series[1]),
        ("debt_issued", "Debt issued", theme.series[2]),
    ):
        fig.add_trace(
            go.Bar(
                x=years,
                y=frame.get_column(column).to_list(),
                name=name,
                marker=dict(color=color, line=dict(color=theme.surface, width=2)),
                hovertemplate=f"{name}: %{{y:$,.3s}}<extra></extra>",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=years,
            y=frame.get_column("cash").to_list(),
            mode="lines+markers",
            name="Cash at year end",
            line=dict(color=theme.series[0], width=2.6),
            marker=dict(size=8, color=theme.series[0], line=dict(color=theme.surface, width=2)),
            hovertemplate="Cash at year end: %{y:$,.3s}<extra></extra>",
        )
    )
    if minimum_cash is not None and minimum_cash > 0:
        fig.add_hline(y=minimum_cash, line=dict(color=theme.market, width=2, dash="dash"))
        fig.add_annotation(
            x=1.0,
            xref="paper",
            y=minimum_cash,
            text=f"Minimum {money(minimum_cash)}",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(color=theme.market, size=11),
        )
    fig.update_xaxes(title_text="Calendar year", dtick=1)
    fig.update_yaxes(title_text="Dollars", tickprefix="$", tickformat=".3s", rangemode="tozero")
    fig.update_layout(
        barmode="stack",
        bargap=0.45,
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
        hovermode="x unified",
    )
    return _layout(fig, title=title, height=420, theme=theme)


def shares_figure(
    frame: pl.DataFrame,
    *,
    title: str = "Shares outstanding",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Shares outstanding by calendar year, from today to the horizon.

    ``frame`` is :attr:`markets_workbench.equity.funding.FundingResult.frame` for one case;
    the first point is today's count (the first year's shares less its new shares). The
    hover gives the share of the firm a holder today keeps. One series on one axis, so no
    legend.
    """
    years = frame.get_column("calendar_year").to_list()
    shares = frame.get_column("shares").to_list()
    opening = shares[0] - frame.get_column("new_shares")[0] if shares else None
    kept = frame.get_column("ownership_retained").to_list()
    x = [years[0] - 1, *years] if years else []
    y = [opening, *shares] if years else []
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            name="Shares outstanding",
            line=dict(color=theme.series[0], width=2.6),
            marker=dict(size=8, color=theme.series[0], line=dict(color=theme.surface, width=2)),
            customdata=[1.0, *kept] if years else [],
            hovertemplate=(
                "%{x}: %{y:,.4s} shares<br>A holder today keeps %{customdata:.1%}<extra></extra>"
            ),
            showlegend=False,
        )
    )
    fig.update_xaxes(title_text="Calendar year", dtick=1)
    fig.update_yaxes(title_text="Shares", tickformat=".3s", rangemode="tozero")
    return _layout(fig, title=title, height=380, theme=theme)
