"""Hex colors of the package's charts and Streamlit apps, each defined once.

The module imports nothing, so any module can read it. Nothing here draws:
:mod:`markets_workbench.chart_theme` and :mod:`markets_workbench.equity.terminal` assign these
colors to chart roles.

The color rule: blue or cyan for ordinary financial magnitudes; the yellow to red ramp only
where color encodes risk, red being the riskiest.
"""

# ------------------------------------------------------------ reference palette (light)
# What the package's light figures draw through chart_theme.LIGHT.

#: Chart background.
SURFACE = "#fcfcfb"
#: Titles, labels and the text printed on heatmap cells.
TEXT = "#0b0b0b"
#: Axis text and secondary labels.
TEXT_SECONDARY = "#52514e"
#: Grid and axis lines.
GRID = "#e6e5e1"
#: Baseline ink: recessive against every series color, so blank or merged cells use it.
BASELINE = "#c3c2b7"

#: The eight categorical hues.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
MAGENTA = "#e87ba4"
GREEN = "#008300"
VIOLET = "#6250d6"
RED = "#e34948"

#: Categorical slots in the package's fixed order: blue, orange, aqua, yellow, magenta,
#: green, violet, red.
SERIES = (BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED)
#: Sequential blue ramp, light to dark: reference palette steps 100 to 500. The darker
#: steps would hide the dark cell text.
BLUE_RAMP = ("#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf")
#: Ordinal blue ramp, light to dark: reference steps 250 to 700. Step 250 is the lightest
#: that still clears 2:1 against the light surface.
BLUE_ORDINAL = (
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#1c5cab",
    "#104281",
    "#0d366b",
)
#: Diverging fill for values against a reference: red below it, blue above, neutral gray at
#: the reference. Light steps only, so the dark cell text stays legible.
DIVERGING = ("#e34948", "#f2a3a2", "#f0efec", "#9ec5f4", "#3987e5")


# -------------------------------------------------------------- workbench (dark)
# The Streamlit workbench's dark look: black, soft white text, cyan, green and mango
# accents. markets_workbench.equity.terminal assigns the roles;
# apps/workbench/.streamlit/config.toml repeats the page colors, and
# tests/test_equity_terminal_theme.py holds the two together.

WORKBENCH_BACKGROUND = "#000000"
WORKBENCH_PANEL = "#101010"
WORKBENCH_TEXT = "#e8e8e8"
WORKBENCH_MUTED = "#9a9a9a"
WORKBENCH_GRID = "#2a2a2a"
WORKBENCH_CYAN = "#00e5ff"
WORKBENCH_GREEN = "#62cc62"
WORKBENCH_MANGO = "#ffb870"
#: Peer range on the DuPont strips, behind the company's own marks.
WORKBENCH_BAND = "#263238"
#: Drawn at 45% opacity, so it is brighter than the band it reads as.
WORKBENCH_RSI_BAND = "#4a4a4a"
WORKBENCH_NEGATIVE = "#ff4d4d"
#: Lines the eye compares a value against: the share price, market values, the sector ETF.
WORKBENCH_REFERENCE = "#ffffff"
#: Categorical slots in fixed order: cyan, green, mango, pink, violet, yellow, blue, gray.
WORKBENCH_SERIES = (
    WORKBENCH_CYAN,
    WORKBENCH_GREEN,
    WORKBENCH_MANGO,
    "#f472b6",
    "#a78bfa",
    "#fde047",
    "#60a5fa",
    "#ececec",
)
#: Sequential fill, one hue from dark to less dark.
WORKBENCH_RAMP = ("#03222b", "#05303b", "#073f4d", "#0a4f60", "#0c6478")
#: Red below the reference, teal above it, neutral at the reference.
WORKBENCH_DIVERGING = ("#8a1c1c", "#4a1414", "#161616", "#073f4d", "#0c6478")
#: Ordered categories of plain magnitude, dim teal up to the cyan accent. The dimmest step
#: still clears 2:1 against the background.
WORKBENCH_ORDINAL = (
    "#0a4f5c",
    "#096473",
    "#077a8b",
    "#068fa2",
    "#04a5b9",
    "#03bad0",
    "#01d0e8",
    WORKBENCH_CYAN,
)
