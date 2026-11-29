"""The Plotly theme that every package's figures share.

:class:`ChartTheme` holds the colors and layout defaults of a figure, one field per role.
:data:`LIGHT` is the reference palette that the implied report and exported figures draw;
the Streamlit workbench passes :data:`markets_workbench.equity.terminal.CHARTS` instead. :func:`layout` applies a theme to a
figure, :func:`colorscale` spreads ramp stops evenly from 0 to 1, and :func:`money` writes
the compact dollar labels the figures print. The colors are defined in
:mod:`markets_workbench.palette`.

The module imports no analysis package (``equity``, ``options``, ``fixed_income``),
so each of them can draw in the shared theme without loading the others. It was split out
of :mod:`markets_workbench.equity.implied_charts`, which keeps every old name as an alias.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import plotly.graph_objects as go

from markets_workbench import palette

SURFACE = palette.SURFACE
TEXT = palette.TEXT
TEXT_SECONDARY = palette.TEXT_SECONDARY
GRID = palette.GRID
# The three sequences below are lists, as the figures have always held them; the palette
# keeps the same values as tuples.
#: Sequential blue ramp, light to dark (:data:`markets_workbench.palette.BLUE_RAMP`).
BLUE_RAMP = list(palette.BLUE_RAMP)
#: Categorical slots in fixed order: blue, orange, aqua, yellow, magenta, green, violet, red.
SERIES = list(palette.SERIES)
#: Color slots: series past this many reuse the palette in dashed lines.
MAX_SERIES = len(SERIES)
#: Market values and the share price, drawn as reference lines.
MARKET = palette.ORANGE
#: Diverging fill for values against a reference: red below it, blue above, neutral gray
#: at the reference (:data:`markets_workbench.palette.DIVERGING`).
DIVERGING = list(palette.DIVERGING)


@dataclass(frozen=True)
class ChartTheme:
    """The colors and layout defaults of a figure, one field per role.

    Roles that happen to share a color in one theme can differ in another, which is why
    a theme is passed in rather than recolored afterwards. ``cell_text`` is written on
    the heatmap fills, so it has to stay legible on every step of ``ramp`` and
    ``diverging``. ``negative`` fills the net-claims bar of the segment chart.
    ``layout_extra`` and ``axis_extra`` are merged into the layout and into every axis;
    :data:`LIGHT` leaves both empty so its figures carry no extra keys.
    """

    template: str
    surface: str
    text: str
    text_secondary: str
    grid: str
    cell_text: str
    hover_background: str
    outline: str
    series: tuple[str, ...]
    market: str
    ramp: tuple[str, ...]
    diverging: tuple[str, ...]
    band: str
    negative: str
    font_family: str | None = None
    layout_extra: dict[str, Any] = field(default_factory=dict)
    axis_extra: dict[str, Any] = field(default_factory=dict)


#: The reference palette: what the implied report and exported figures draw.
LIGHT = ChartTheme(
    template="plotly_white",
    surface=SURFACE,
    text=TEXT,
    text_secondary=TEXT_SECONDARY,
    grid=GRID,
    cell_text=TEXT,
    hover_background="white",
    outline="white",
    series=tuple(SERIES),
    market=MARKET,
    ramp=tuple(BLUE_RAMP),
    diverging=tuple(DIVERGING),
    band=BLUE_RAMP[0],
    negative=TEXT_SECONDARY,
)


def money(x: float | None) -> str:
    """Compact dollar label: $1.2T, $46B, $850M."""
    if x is None:
        return "n/a"
    sign = "-" if x < 0 else ""
    a = abs(x)
    for unit, name in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= unit:
            return (
                f"{sign}${a / unit:,.1f}{name}" if a / unit < 100 else f"{sign}${a / unit:,.0f}{name}"
            )
    return f"{sign}${a:,.0f}"


def layout(fig: go.Figure, *, title: str, height: int, theme: ChartTheme = LIGHT) -> go.Figure:
    """Apply ``theme`` to ``fig``: title, surfaces, fonts, margins, hover label and axes."""
    fig.update_layout(
        template=theme.template,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16, color=theme.text)),
        paper_bgcolor=theme.surface,
        plot_bgcolor=theme.surface,
        font=dict(color=theme.text_secondary, size=12, family=theme.font_family),
        margin=dict(l=70, r=40, t=70, b=60),
        height=height,
        hoverlabel=dict(bgcolor=theme.hover_background, font=dict(color=theme.text)),
    )
    fig.update_layout(theme.layout_extra)
    axes = dict(theme.axis_extra, gridcolor=theme.grid, zeroline=False, linecolor=theme.grid)
    fig.update_xaxes(axes)
    fig.update_yaxes(axes)
    return fig


def colorscale(stops: tuple[str, ...]) -> list[list[float | str]]:
    """Plotly colorscale with at least two stops spread evenly from 0 to 1."""
    if len(stops) < 2:
        raise ValueError("A colorscale requires at least two color stops.")
    return [[i / (len(stops) - 1), c] for i, c in enumerate(stops)]
