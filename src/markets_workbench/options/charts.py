"""Plotly figures of an enriched option chain (pure).

Every figure takes ``theme=``: the workbench passes :data:`markets_workbench.equity.terminal.CHARTS`
(dark); the default is :data:`markets_workbench.chart_theme.LIGHT`.
Color only tells series apart (expiries, calls and puts) or grades a plain magnitude (the
surface's IV, on the theme's one-hue ``ramp`` unless the caller passes other stops);
nothing here grades risk, so there is no risk ramp.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import plotly.graph_objects as go
import polars as pl
from plotly.subplots import make_subplots

from markets_workbench.options.chains import GREEKS, MAX_SPREAD
from markets_workbench.options.pricing import EASTERN
from markets_workbench.chart_theme import LIGHT, ChartTheme
from markets_workbench.chart_theme import colorscale as _colorscale
from markets_workbench.chart_theme import layout as _base_layout

#: Default plotting bands in log-moneyness |ln(K/F)|: far wings trade rarely and their
#: quotes are wide or stale. None plots everything.
SMILE_BAND = 1.0
GREEKS_BAND = 0.7
#: Grid step of the surface, in log-moneyness.
SURFACE_STEP = 0.05
GREEK_TITLES = {
    "delta": "Delta (per $1)",
    "gamma": "Gamma (delta change per $1 move)",
    "vega": "Vega (per vol point, 0.01)",
    "theta": "Theta (per calendar day)",
    "rho": "Rho (per rate point, 0.01)",
}
#: End-of-line labels of the greeks panels, one per side (:func:`_label_line_ends`).
SIDE_LABELS = {"call": "Calls", "put": "Puts"}
#: Height of one label in pixels: two line ends closer than this have their labels set
#: above and below the pair instead of level with each end.
_LABEL_PX = 16
#: Share of a padded autorange the data fills: Plotly pads a trace drawn with text by
#: about 5.6% of the data range at each end.
_AUTORANGE_FILL = 0.9


@dataclass(frozen=True)
class Metric:
    """How a saved headline column is drawn: values times ``scale``, ticks in
    ``tickformat`` with ``prefix`` and ``suffix``."""

    label: str
    tickformat: str
    scale: float = 1.0
    prefix: str = ""
    suffix: str = ""


HISTORY_METRICS = {
    "atm_iv_30d": Metric("30-day at-the-money IV", ".1%"),
    "risk_reversal_25d_30d": Metric(
        "25-delta risk reversal, call less put", "+.1f", scale=100, suffix=" vol pts"
    ),
    "front_expected_move_pct": Metric("Expected move to the front expiry (straddle)", ".1%"),
    "put_call_oi": Metric("Put-call open interest ratio", ".2f"),
    "underlying": Metric("Underlying price", ",.2f", prefix="$"),
}


def _layout(fig: go.Figure, *, title: str, height: int, theme: ChartTheme) -> go.Figure:
    """The figures' shared layout, with the legend in one row above the plot."""
    _base_layout(fig, title=title, height=height, theme=theme)
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1))
    return fig


def _otm(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(pl.col("otm") & pl.col("iv").is_not_null())


def _banded(frame: pl.DataFrame, band: float | None) -> pl.DataFrame:
    return frame if band is None else frame.filter(pl.col("log_moneyness").abs() <= band)


def smile_figure(
    frame: pl.DataFrame,
    expiries: list,
    *,
    x: str = "log_moneyness",
    underlying: float | None = None,
    band: float | None = SMILE_BAND,
    title: str = "Volatility smile (out-of-the-money contracts)",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """IV against log-moneyness ``ln(K/F)`` or strike, one line per expiry."""
    fig = go.Figure()
    for i, expiry in enumerate(expiries):
        rows = _banded(_otm(frame.filter(pl.col("expiry") == expiry)), band).sort("strike")
        if rows.is_empty():
            continue
        fig.add_trace(
            go.Scatter(
                x=rows.get_column(x).to_list(),
                y=rows.get_column("iv").to_list(),
                mode="lines+markers",
                marker=dict(size=5),
                line=dict(color=theme.series[i % len(theme.series)], width=2),
                name=f"{expiry:%Y-%m-%d} ({rows.item(0, 'days'):.0f}d)",
                customdata=rows.select("strike", "right").rows(),
                hovertemplate="Strike %{customdata[0]} %{customdata[1]}<br>IV %{y:.1%}<extra></extra>",
            )
        )
    if x == "strike" and underlying:
        fig.add_vline(x=underlying, line=dict(color=theme.market, dash="dot", width=1))
    if x == "log_moneyness":
        fig.add_vline(x=0, line=dict(color=theme.market, dash="dot", width=1))
    fig.update_yaxes(title="Implied volatility", tickformat=".0%")
    fig.update_xaxes(title="Log-moneyness ln(K/F)" if x == "log_moneyness" else "Strike")
    return _layout(fig, title=title, height=430, theme=theme)


def term_figure(
    term: pl.DataFrame,
    *,
    title: str = "At-the-money IV by expiry (at the forward)",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """At-the-money IV against days to expiry."""
    rows = term.filter(pl.col("atm_iv").is_not_null())
    fig = go.Figure(
        go.Scatter(
            x=rows.get_column("days").to_list(),
            y=rows.get_column("atm_iv").to_list(),
            mode="lines+markers",
            line=dict(color=theme.series[0], width=2),
            customdata=[[f"{d:%Y-%m-%d}"] for d in rows.get_column("expiry").to_list()],
            hovertemplate="%{customdata[0]}: %{y:.1%}<extra></extra>",
            name="At-the-money IV",
        )
    )
    fig.update_yaxes(title="Implied volatility", tickformat=".0%")
    fig.update_xaxes(title="Days to expiry")
    return _layout(fig, title=title, height=380, theme=theme)


def greeks_figure(
    frame: pl.DataFrame,
    expiry,
    *,
    greeks: tuple[str, ...] = GREEKS,
    compare_source: bool = False,
    underlying: float | None = None,
    band: float | None = GREEKS_BAND,
    title: str | None = None,
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Each greek against strike for one expiry, calls and puts, one panel per greek.

    Only strikes whose out-of-the-money contract has an IV, inside ``band``
    (log-moneyness): elsewhere the greeks would rest on a noisy in-the-money IV.
    ``compare_source`` adds the source's own greeks (Schwab's) as dotted lines.
    Each panel names its call and put lines at their last points (:func:`_label_line_ends`).
    """
    one = frame.filter(pl.col("expiry") == expiry)
    quoted = _otm(one).get_column("strike").unique()
    rows = _banded(one.filter(pl.col("strike").is_in(quoted.implode())), band).sort("strike")
    cols = 2
    n_rows = (len(greeks) + cols - 1) // cols
    fig = make_subplots(
        rows=n_rows,
        cols=cols,
        subplot_titles=[GREEK_TITLES[g] for g in greeks],
        vertical_spacing=0.12,
        # Room between the columns for the left panels' end-of-line labels.
        horizontal_spacing=0.14,
    )
    colors = {"call": theme.series[0], "put": theme.series[2 % len(theme.series)]}
    for i, greek in enumerate(greeks):
        r, c = i // cols + 1, i % cols + 1
        for right in ("call", "put"):
            side = rows.filter(pl.col("right") == right)
            strikes = side.get_column("strike").to_list()
            fig.add_trace(
                go.Scatter(
                    x=strikes,
                    y=side.get_column(greek).to_list(),
                    mode="lines",
                    line=dict(color=colors[right], width=2),
                    name=f"{right.capitalize()}s",
                    legendgroup=right,
                    showlegend=i == 0,
                    hovertemplate=f"{right} %{{x}}: %{{y:.4f}}<extra></extra>",
                ),
                row=r,
                col=c,
            )
            source = side.get_column(f"source_{greek}")
            if compare_source and source.drop_nulls().len():
                fig.add_trace(
                    go.Scatter(
                        x=strikes,
                        y=source.to_list(),
                        mode="lines",
                        line=dict(color=colors[right], width=1, dash="dot"),
                        name=f"{right.capitalize()}s, source",
                        legendgroup=f"{right}-source",
                        showlegend=i == 0,
                        hovertemplate=f"source {right} %{{x}}: %{{y:.4f}}<extra></extra>",
                    ),
                    row=r,
                    col=c,
                )
        if underlying:
            fig.add_vline(
                x=underlying, line=dict(color=theme.market, dash="dot", width=1), row=r, col=c
            )
    fig.update_annotations(font=dict(color=theme.text, size=13))
    _layout(
        fig,
        title=title or f"Greeks by strike, {expiry:%Y-%m-%d} expiry",
        height=260 * n_rows + 110,
        theme=theme,
    )
    fig.update_layout(
        legend=dict(orientation="h", yanchor="top", y=-0.04, xanchor="left", x=0),
        margin=dict(b=80, r=70),
    )
    for i, greek in enumerate(greeks):
        _label_line_ends(fig, rows, greek, row=i // cols + 1, col=i % cols + 1, theme=theme)
    return fig


def _label_line_ends(
    fig: go.Figure, rows: pl.DataFrame, greek: str, *, row: int, col: int, theme: ChartTheme
) -> None:
    """Name a greeks panel's call and put lines at their own last points.

    Each label is a one-point text trace at its line's last value, in the line's legend
    group: it hides when the legend hides that side and moves with the point under zoom,
    and ``cliponaxis=False`` lets it run past the plot edge. A side that ends at a lower
    strike is labeled where it ends. Labels wear the theme's text color; the line beside
    each one carries the identity. Where the two ends sit closer than :data:`_LABEL_PX`,
    gamma and vega among them (the two lines coincide at one volatility), the upper
    side's label goes above the pair and the lower side's below it, the call above on a
    tie. The gap is measured on the panel's whole span, source traces included, so call
    this after the panel's traces and the layout are set.
    """
    ends: dict[str, tuple[float, float]] = {}
    for right in SIDE_LABELS:
        side = rows.filter((pl.col("right") == right) & pl.col(greek).is_not_null())
        if not side.is_empty():
            ends[right] = (side.item(-1, "strike"), side.item(-1, greek))
    positions = dict.fromkeys(ends, "middle right")
    panel = fig.get_subplot(row, col)
    if len(ends) == 2:
        drawn = _finite(y for t in fig.data if t.yaxis == panel.xaxis.anchor for y in t.y or ())
        span = (max(drawn) - min(drawn)) or 1.0
        low, high = panel.yaxis.domain
        panel_px = (fig.layout.height - fig.layout.margin.t - fig.layout.margin.b) * (high - low)
        gap_px = abs(ends["call"][1] - ends["put"][1]) / (span / _AUTORANGE_FILL) * panel_px
        if gap_px < _LABEL_PX:
            upper = "call" if ends["call"][1] >= ends["put"][1] else "put"
            positions = {r: "top right" if r == upper else "bottom right" for r in ends}
    for right, (strike, value) in ends.items():
        fig.add_trace(
            go.Scatter(
                x=[strike],
                y=[value],
                mode="text",
                # A no-break space keeps the label clear of the line's end.
                text=[f"\u00a0{SIDE_LABELS[right]}"],
                textposition=positions[right],
                textfont=dict(color=theme.text, size=12),
                cliponaxis=False,
                name=f"{SIDE_LABELS[right]} label",
                legendgroup=right,
                showlegend=False,
                hoverinfo="skip",
            ),
            row=row,
            col=col,
        )


def _finite(values: Iterable) -> list[float]:
    """The values that are real numbers, without None and NaN."""
    return [float(v) for v in values if v is not None and math.isfinite(v)]


def surface_grid(
    frame: pl.DataFrame, *, band: float = GREEKS_BAND, step: float = SURFACE_STEP
) -> tuple[list[float], list, list[list[float | None]], list[list[float]]]:
    """Each expiry's out-of-the-money smile on one log-moneyness grid.

    Linear interpolation in log-moneyness between quoted contracts, nothing beyond the
    outermost quote of an expiry (those cells stay empty). Returns the grid, the expiries,
    the IV rows and the matching strikes (``F e^x``) for hover text.
    """
    rows = _otm(frame).sort("expiry", "log_moneyness")
    grid = np.round(np.arange(-band, band + step / 2, step), 10)
    expiries, values, strikes = [], [], []
    for (expiry,), group in rows.group_by("expiry", maintain_order=True):
        if group.height < 2:
            continue
        z = np.interp(
            grid,
            group.get_column("log_moneyness").to_numpy(),
            group.get_column("iv").to_numpy(),
            left=np.nan,
            right=np.nan,
        )
        expiries.append(expiry)
        values.append([None if np.isnan(v) else float(v) for v in z])
        strikes.append((group.item(0, "forward") * np.exp(grid)).tolist())
    return grid.tolist(), expiries, values, strikes


def surface_figure(
    frame: pl.DataFrame,
    *,
    kind: str = "heatmap",
    band: float = GREEKS_BAND,
    stops: tuple[str, ...] | None = None,
    title: str = "Implied volatility surface (out-of-the-money contracts)",
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """IV by log-moneyness and expiry (:func:`surface_grid`), as a heatmap or a 3D surface,
    colored from ``stops`` (default: the theme's ``ramp``)."""
    fig = go.Figure()
    scale = _colorscale(theme.ramp if stops is None else stops)
    grid, expiries, values, strikes = surface_grid(frame, band=band)
    if expiries:
        labels = [f"{e:%Y-%m-%d}" for e in expiries]
        if kind == "3d":
            fig.add_trace(
                go.Surface(
                    x=grid,
                    y=list(range(len(labels))),
                    z=values,
                    customdata=strikes,
                    colorscale=scale,
                    colorbar=dict(tickformat=".0%"),
                    hovertemplate="ln(K/F) %{x:.2f}, strike %{customdata:.2f}"
                    "<br>IV %{z:.1%}<extra></extra>",
                )
            )
            fig.update_layout(
                scene=dict(
                    xaxis_title="ln(K/F)",
                    yaxis=dict(title="Expiry", tickvals=list(range(len(labels))), ticktext=labels),
                    zaxis=dict(title="IV", tickformat=".0%"),
                )
            )
        else:
            fig.add_trace(
                go.Heatmap(
                    x=grid,
                    y=labels,
                    z=values,
                    customdata=strikes,
                    colorscale=scale,
                    hoverongaps=False,
                    colorbar=dict(tickformat=".0%", title="IV"),
                    hovertemplate="%{y}, ln(K/F) %{x:.2f} (strike %{customdata:.2f})"
                    "<br>IV %{z:.1%}<extra></extra>",
                )
            )
            fig.update_xaxes(title="Log-moneyness ln(K/F)")
            fig.update_yaxes(title="Expiry", type="category")
    return _layout(fig, title=title, height=520, theme=theme)


def history_figure(
    history: pl.DataFrame,
    metric: str,
    *,
    title: str | None = None,
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """One saved headline metric over time (:mod:`markets_workbench.options.history`), on
    an Eastern-time axis."""
    spec = HISTORY_METRICS[metric]
    rows = (
        history.filter(pl.col(metric).is_not_null())
        .sort("fetched_at")
        .with_columns(
            pl.col("fetched_at").dt.convert_time_zone(str(EASTERN)).dt.replace_time_zone(None),
            pl.col(metric) * spec.scale,
        )
    )
    fig = go.Figure(
        go.Scatter(
            x=rows.get_column("fetched_at").to_list(),
            y=rows.get_column(metric).to_list(),
            mode="lines+markers",
            line=dict(color=theme.series[0], width=2),
            name=spec.label,
            hovertemplate=f"%{{x|%Y-%m-%d %H:%M}} ET<br>{spec.prefix}%{{y:{spec.tickformat}}}"
            f"{spec.suffix}<extra></extra>",
        )
    )
    fig.update_yaxes(
        title=spec.label, tickformat=spec.tickformat, tickprefix=spec.prefix, ticksuffix=spec.suffix
    )
    fig.update_xaxes(title="Eastern time")
    return _layout(fig, title=title or spec.label, height=320, theme=theme)


def open_interest_figure(
    frame: pl.DataFrame,
    expiry,
    *,
    underlying: float | None = None,
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Open interest by strike for one expiry, calls and puts side by side."""
    rows = frame.filter(pl.col("expiry") == expiry).sort("strike")
    fig = go.Figure()
    for right, color in (("call", theme.series[0]), ("put", theme.series[2 % len(theme.series)])):
        side = rows.filter(pl.col("right") == right)
        fig.add_trace(
            go.Bar(
                x=side.get_column("strike").to_list(),
                y=side.get_column("open_interest").to_list(),
                name=f"{right.capitalize()}s",
                marker_color=color,
            )
        )
    if underlying:
        fig.add_vline(x=underlying, line=dict(color=theme.market, dash="dot", width=1))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Strike")
    fig.update_yaxes(title="Open interest (contracts)", tickformat=",")
    return _layout(fig, title=f"Open interest by strike, {expiry:%Y-%m-%d}", height=360, theme=theme)


def spread_figure(
    frame: pl.DataFrame,
    expiry,
    *,
    underlying: float | None = None,
    theme: ChartTheme = LIGHT,
) -> go.Figure:
    """Bid-ask spread as a share of the mid against strike for one expiry, calls and puts,
    two-sided quotes only, with the :data:`~markets_workbench.options.chains.MAX_SPREAD`
    limit above which a quote is not priced. The axis stops at 200%."""
    rows = frame.filter((pl.col("expiry") == expiry) & pl.col("mid").is_not_null()).sort("strike")
    fig = go.Figure()
    for right, color in (("call", theme.series[0]), ("put", theme.series[2 % len(theme.series)])):
        side = rows.filter(pl.col("right") == right)
        fig.add_trace(
            go.Scatter(
                x=side.get_column("strike").to_list(),
                y=side.get_column("spread_pct").to_list(),
                mode="lines+markers",
                marker=dict(size=6, color=color),
                line=dict(color=color, width=1),
                name=f"{right.capitalize()}s",
                hovertemplate=f"{right} %{{x}}: spread %{{y:.0%}} of the mid<extra></extra>",
            )
        )
    fig.add_hline(
        y=MAX_SPREAD,
        line=dict(color=theme.market, dash="dash", width=1),
        annotation_text=f"usable up to {MAX_SPREAD:.0%} of the mid",
        annotation_position="top left",
    )
    if underlying:
        fig.add_vline(x=underlying, line=dict(color=theme.market, dash="dot", width=1))
    widest = rows.get_column("spread_pct").max() if not rows.is_empty() else None
    top = min(2.0, max(1.0, (widest or 0.0) * 1.05))
    fig.update_yaxes(title="Spread / mid", tickformat=".0%", range=[0, top])
    fig.update_xaxes(title="Strike")
    return _layout(fig, title=f"Bid-ask spread by strike, {expiry:%Y-%m-%d}", height=380, theme=theme)
