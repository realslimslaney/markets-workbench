"""Segments page: a company valued as the sum of its businesses, moved live.

Reads the files in ``workspace/segments/`` on every rerun. The model is
:mod:`markets_workbench.equity.segments` and the charts
:mod:`markets_workbench.equity.segments_charts`; this page only lays them out. The controls
never write the file.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st

import common
from markets_workbench.equity import segments as sg
from markets_workbench.equity import segments_charts as charts
from markets_workbench.equity import terminal

CONTENT_DIR = common.CONTENT_DIR / "segments"
PERCENT = st.column_config.NumberColumn(format="percent")
COMPACT = st.column_config.NumberColumn(format="compact")
DOLLAR = st.column_config.NumberColumn(format="dollar")
#: Company-level sliders: field -> (label, low, high, step, format).
COMPANY: dict[str, tuple[str, float, float, float, str]] = {
    "cost_of_capital": ("Cost of capital, years 1 to switch", 0.04, 0.16, 0.0025, "%.4f"),
    "terminal_cost_of_capital": ("Cost of capital, final year on", 0.04, 0.16, 0.0025, "%.4f"),
    "terminal_growth": ("Growth in perpetuity", 0.0, 0.06, 0.0025, "%.4f"),
    "terminal_roic": ("Return on capital in perpetuity", 0.05, 0.40, 0.01, "%.2f"),
    "marginal_tax_rate": ("Tax rate, final year on", 0.0, 0.40, 0.01, "%.2f"),
}


def _usd(value: float | None) -> str:
    return "n/a" if value is None else f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def _md(text: str) -> str:
    """Text for Streamlit Markdown, with dollar signs escaped: two of them would read as math."""
    return text.replace("$", "\\$")


def _span(default: float, low: float, high: float) -> tuple[float, float]:
    """Slider bounds: the usual range, widened so the file's value sits inside it."""
    return min(low, default), max(high, default)


def _load(path: Path) -> tuple[str, sg.SegmentConfig]:
    text = path.read_text(encoding="utf-8")
    return text, sg.load_config(path)


files = sg.paths_in(CONTENT_DIR)
if not files:
    st.info(f"No segment files in `{CONTENT_DIR}`.", icon=":material/folder_off:")
    st.stop()

with st.sidebar:
    chosen = st.selectbox(
        "Segment file",
        files,
        format_func=lambda p: p.stem,
        key="segments_file",
        help="Files in workspace/segments/. Copy one to build your own view.",
    )
try:
    text, config = _load(chosen)
except (ValueError, OSError) as exc:
    st.error(f"`{chosen.name}`: {exc}", icon=":material/error:")
    st.stop()
model = config.model

defaults: dict[str, Any] = {f"s_{name}": getattr(model, name) for name in COMPANY}
for segment in model.segments:
    defaults[f"g_{segment.name}_target"] = segment.target_revenue / 1e9
    defaults[f"g_{segment.name}_margin"] = segment.target_margin
    defaults[f"g_{segment.name}_stc"] = segment.sales_to_capital
    defaults[f"g_{segment.name}_stc_late"] = segment.late_sales_to_capital

with st.sidebar:
    st.header("Assumptions")
    st.caption("Controls start at the file's values; moving one leaves the file unchanged.")

    def _reset() -> None:
        for key, value in defaults.items():
            st.session_state[key] = value

    loaded = (chosen.name, hashlib.sha256(text.encode("utf-8")).hexdigest())
    if st.session_state.get("_segments_loaded") != loaded:
        _reset()
        st.session_state["_segments_loaded"] = loaded
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    st.button(
        "Reset assumptions",
        icon=":material/restart_alt:",
        on_click=_reset,
        width="stretch",
        help="Back to the file's values",
    )

    live = model
    for segment in model.segments:
        with st.expander(segment.label, expanded=True):
            note = config.notes.get(segment.name)
            if note:
                st.caption(note.replace("$", "\\$"))
            target = st.slider(
                f"Revenue in year {model.years} (\\$B)",
                0.0,
                max(2 * defaults[f"g_{segment.name}_target"], 50.0),
                step=1.0,
                format="%.0f",
                key=f"g_{segment.name}_target",
                help=f"Base-year revenue is ${segment.revenue / 1e9:,.1f}B.",
            )
            margin = st.slider(
                "Target operating margin",
                *_span(defaults[f"g_{segment.name}_margin"], -0.10, 0.80),
                step=0.01,
                format="%.2f",
                key=f"g_{segment.name}_margin",
                help=f"The margin runs in a straight line from {segment.margin:.0%} in the base "
                f"year to this value in year {model.years}.",
            )
            early = st.slider(
                f"Sales to capital, years 1 to {model.switch_year}",
                *_span(defaults[f"g_{segment.name}_stc"], 0.25, 8.0),
                step=0.25,
                format="%.2f",
                key=f"g_{segment.name}_stc",
                help="Revenue added per dollar reinvested. Lower means growth costs more.",
            )
            late = st.slider(
                f"Sales to capital, years {model.switch_year + 1} to {model.years}",
                *_span(defaults[f"g_{segment.name}_stc_late"], 0.25, 8.0),
                step=0.25,
                format="%.2f",
                key=f"g_{segment.name}_stc_late",
            )
        changes: dict[str, Any] = {
            "target_revenue": target * 1e9,
            "target_margin": margin,
            "sales_to_capital": early,
            "sales_to_capital_late": late,
        }
        # A listed revenue path fixes every year, so a moved target replaces it by the shape.
        if segment.revenue_path and target * 1e9 != segment.target_revenue:
            changes["revenue_path"] = ()
        live = sg.with_segment(live, segment.name, **changes)
    with st.expander("Company", expanded=False):
        company = {}
        for name, (label, low, high, step, fmt) in COMPANY.items():
            company[name] = st.slider(
                label,
                *_span(defaults[f"s_{name}"], low, high),
                step=step,
                format=fmt,
                key=f"s_{name}",
            )

try:
    result = sg.segment_dcf(replace(live, **company))
except ValueError as exc:
    st.error(
        f"These assumptions do not solve: {exc}. Move the controls or reset them.",
        icon=":material/error:",
    )
    st.stop()

st.subheader(f"{config.name} ({config.ticker})")
st.caption(
    (f"{config.label}. " if config.label else "")
    + (f"As of {config.as_of}. " if config.as_of else "")
    + f"Assumptions in `workspace/segments/{chosen.name}`."
)
if config.source:
    st.caption(f"Source: {config.source}")

price = result.model.price
with st.container(horizontal=True):
    st.metric(
        "Value per share",
        _usd(result.per_share),
        delta=None if result.upside is None else f"{result.upside:+.0%} vs price",
        border=True,
    )
    st.metric("Price", _usd(price), border=True)
    st.metric("Equity value", sg.money(result.equity_value), border=True)
    st.metric(
        "Terminal value share",
        "n/a" if result.terminal_share is None else f"{result.terminal_share:.0%}",
        border=True,
    )
if result.per_share <= 0:
    st.warning(
        f"The model value is {_usd(result.per_share)} a share, at or below zero. That is not "
        "a price target: on these assumptions the businesses consume more cash than the "
        "terminal value returns.",
        icon=":material/warning:",
    )
final_revenue = result.projection.get_column("revenue")[-1]
st.caption(
    _md(
        f"Revenue rises from {sg.money(sum(s.revenue for s in result.model.segments))} to "
        f"{sg.money(final_revenue)} in year {result.model.years}; reinvestment over those "
        f"years totals {sg.money(result.projection.get_column('reinvestment').sum())}."
    )
)

view = (
    st.segmented_control(
        "View",
        ["Value by business", "Revenue", "Projection", "Inputs"],
        default="Value by business",
        label_visibility="collapsed",
    )
    or "Value by business"
)

if view == "Value by business":
    st.plotly_chart(
        charts.value_figure(result.by_segment, price=price, theme=terminal.CHARTS),
        width="stretch",
        alt="Value per share contributed by each business, with the share price as a line",
    )
    st.dataframe(
        result.by_segment.drop("segment"),
        column_config={
            "label": st.column_config.TextColumn("Business"),
            "revenue": st.column_config.NumberColumn("Base revenue", format="compact"),
            "target_revenue": st.column_config.NumberColumn(
                f"Revenue, year {result.model.years}", format="compact"
            ),
            "pv_explicit": st.column_config.NumberColumn("PV of explicit years", format="compact"),
            "pv_terminal": st.column_config.NumberColumn("PV of terminal value", format="compact"),
            "value": st.column_config.NumberColumn("Value", format="compact"),
            "share_of_operating_value": st.column_config.NumberColumn(
                "Share of operating value", format="percent"
            ),
            "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
        },
        hide_index=True,
        alt="Value by business",
    )
    st.caption(
        "Each business keeps its own operating income, taxed at the company's effective rate "
        "of the year, less its own reinvestment, plus its share of the terminal value. The "
        "businesses sum to the operating value; cash, debt and the other claims are the last "
        "line."
    )
elif view == "Revenue":
    st.plotly_chart(
        charts.revenue_figure(result.segment_projection, theme=terminal.CHARTS),
        width="stretch",
        alt="Revenue by business over the explicit years",
    )
    wide = result.segment_projection.pivot(on="label", index="year", values="revenue")
    st.dataframe(
        wide,
        column_config={c: COMPACT for c in wide.columns if c != "year"},
        hide_index=True,
        alt="Revenue by business and year",
    )
elif view == "Projection":
    st.dataframe(
        result.projection,
        column_config={
            **{c: COMPACT for c in ("revenue", "ebit", "nopat", "reinvestment", "fcff", "pv_fcff")},
            **{c: PERCENT for c in ("revenue_growth", "margin", "tax_rate", "cost_of_capital")},
            "discount_factor": st.column_config.NumberColumn(format="%.4f"),
        },
        hide_index=True,
        alt="Company free cash flow projection",
    )
    st.caption(
        _md(
            f"Terminal year: free cash flow {sg.money(result.terminal_fcff)}, terminal value "
            f"{sg.money(result.terminal_value)}, present value {sg.money(result.pv_terminal)}; "
            f"explicit years {sg.money(result.pv_explicit)}."
        )
    )
else:
    rows = [
        {
            "Business": s.label,
            "Base revenue": s.revenue,
            f"Revenue, year {result.model.years}": s.target_revenue,
            "Base margin": s.margin,
            "Target margin": s.target_margin,
            "Sales to capital, early": s.sales_to_capital,
            "Sales to capital, late": s.late_sales_to_capital,
            "Revenue shape": "listed path" if s.revenue_path else s.shape,
        }
        for s in result.model.segments
    ]
    st.dataframe(
        pl.DataFrame(rows),
        column_config={
            "Base revenue": COMPACT,
            f"Revenue, year {result.model.years}": COMPACT,
            "Base margin": PERCENT,
            "Target margin": PERCENT,
        },
        hide_index=True,
        alt="Segment inputs as run",
    )
    m = result.model
    st.caption(
        _md(
            f"Company: cost of capital {m.cost_of_capital:.2%} then "
            f"{m.terminal_cost_of_capital:.2%}; growth in perpetuity {m.terminal_growth:.2%}; "
            f"return on capital in perpetuity {m.terminal_roic:.0%}; tax {m.tax_rate:.0%} then "
            f"{m.marginal_tax_rate:.0%}; debt {sg.money(m.debt)}, cash {sg.money(m.cash)}, "
            f"offering proceeds {sg.money(m.ipo_proceeds)}; {m.shares / 1e9:,.2f}B shares."
        )
    )
