"""The Streamlit workbench's dark look: black, soft white text, cyan, green and mango accents.

This module is the chart half of the palette. The page half, for widgets and
tables, is ``apps/workbench/.streamlit/config.toml``, and
``tests/test_equity_terminal_theme.py`` holds the two together. Only the workbench pages use
these themes; exported figures keep the light defaults of the figure functions.

Text is off-white rather than pure white, and the green is well short of neon, because a
saturated bright color across a whole page on black is hard on the eyes. Color is for what
matters: cyan is the first curve on a chart, green marks the headline numbers (and is the
second curve), mango is the third.

The heatmap fills are dark on purpose: the cell text is bright, so a bright fill would hide it.
The explicit tick, legend and hover keys are needed because ``st.plotly_chart`` merges its own
defaults into a Plotly template's layout, so a template alone would not set them.

The hex values are defined in :mod:`markets_workbench.palette` (its ``WORKBENCH_`` names); this
module assigns them to chart roles.
"""

from __future__ import annotations

from typing import Any

from markets_workbench import palette
from markets_workbench.chart_theme import ChartTheme


BACKGROUND = palette.WORKBENCH_BACKGROUND
PANEL = palette.WORKBENCH_PANEL
TEXT = palette.WORKBENCH_TEXT
MUTED = palette.WORKBENCH_MUTED
GRID = palette.WORKBENCH_GRID
CYAN = palette.WORKBENCH_CYAN
GREEN = palette.WORKBENCH_GREEN
MANGO = palette.WORKBENCH_MANGO
#: Peer range on the DuPont strips, behind the company's own marks.
BAND = palette.WORKBENCH_BAND
#: Drawn at 45% opacity, so it is brighter than the band it reads as.
RSI_BAND = palette.WORKBENCH_RSI_BAND
NEGATIVE = palette.WORKBENCH_NEGATIVE
#: Lines the eye compares a value against: the share price, market values, the sector ETF.
REFERENCE = palette.WORKBENCH_REFERENCE
FONT = "monospace"

#: Categorical slots in fixed order: cyan, green, mango, pink, violet, yellow, blue, gray.
SERIES = palette.WORKBENCH_SERIES
#: The company's own marks.
ACCENT = CYAN
#: Sequential fill, one hue from dark to less dark.
RAMP = palette.WORKBENCH_RAMP
#: Red below the reference, teal above it, neutral at the reference.
DIVERGING = palette.WORKBENCH_DIVERGING

_LAYOUT_EXTRA: dict[str, Any] = {
    "hoverlabel": {"bordercolor": GRID},
    "legend": {"font": {"color": TEXT}},
}
_AXIS_EXTRA: dict[str, Any] = {
    "tickfont": {"color": MUTED},
    "title": {"font": {"color": MUTED}},
    "spikecolor": MUTED,
}

#: For the figures in :mod:`markets_workbench.equity.implied_charts`, ``dupont_charts`` and
#: ``segments_charts``.
CHARTS = ChartTheme(
    template="plotly_dark",
    surface=BACKGROUND,
    text=TEXT,
    text_secondary=MUTED,
    grid=GRID,
    cell_text=TEXT,
    hover_background=PANEL,
    outline=BACKGROUND,
    series=SERIES,
    market=REFERENCE,
    ramp=RAMP,
    diverging=DIVERGING,
    band=BAND,
    negative=NEGATIVE,
    font_family=FONT,
    layout_extra=_LAYOUT_EXTRA,
    axis_extra=_AXIS_EXTRA,
)


#: Ordered categories of plain magnitude, dim teal up to the cyan accent, so ordered scales
#: keep the workbench's cyan (the options volatility surface draws with it).
ORDINAL = palette.WORKBENCH_ORDINAL
