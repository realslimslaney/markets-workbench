"""The workbench's dark chart theme, ``markets_workbench.equity.terminal``.

Three promises: the colors are legible on black, a figure drawn on the dark theme keeps no
color from the light one, and a caller that passes no theme still gets the light figure
that the implied report and exported figures depend on. They are checked for every figure
module the workbench ships: ``implied_charts``, ``segments_charts``, ``options.charts`` and
``fixed_income.charts``. The page half of the palette is
``apps/workbench/.streamlit/config.toml``.
"""

from __future__ import annotations

import functools
import inspect
import tomllib
from collections.abc import Iterator
from datetime import timedelta
from pathlib import Path
from typing import Any

import plotly.io as pio
import polars as pl
import pytest

from markets_workbench.equity import commitments as cm
from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import segments as sg
from markets_workbench.equity import segments_charts, terminal
from markets_workbench.equity import valuation as v
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import charts as bond_charts
from markets_workbench.fixed_income.synthetic import config as bond_config
from markets_workbench.options import chains, history
from markets_workbench.options import charts as option_charts
from markets_workbench.options import synthetic as fx

CONFIG = Path(__file__).resolve().parents[1] / "apps" / "workbench" / ".streamlit" / "config.toml"

_LIGHT_COLORS = {
    color.lower()
    for color in (
        charts.LIGHT.surface,
        charts.LIGHT.text,
        charts.LIGHT.text_secondary,
        charts.LIGHT.grid,
        charts.LIGHT.market,
        charts.LIGHT.band,
        charts.LIGHT.negative,
        charts.LIGHT.hover_background,
        charts.LIGHT.outline,
        *charts.LIGHT.series,
        *charts.LIGHT.ramp,
        *charts.LIGHT.diverging,
        "white",
    )
}


def _channel(value: int) -> float:
    c = value / 255
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def _luminance(color: str) -> float:
    r, g, b = (_channel(int(color[i : i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _contrast(a: str, b: str) -> float:
    hi, lo = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def _strings(node: Any) -> Iterator[str]:
    """Every string in a figure's JSON outside the template, lowercased."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key != "template":
                yield from _strings(value)
    elif isinstance(node, list | tuple):
        for item in node:
            yield from _strings(item)
    elif isinstance(node, str):
        yield node.lower()


def _inputs() -> im.DcfInputs:
    return im.DcfInputs(
        revenue=100.0,
        operating_margin=0.10,
        high_growth=0.20,
        target_margin=0.25,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.09,
        sales_to_capital=2.0,
        cash=10.0,
        debt=5.0,
        shares=10.0,
    )


def _per_share_grid() -> pl.DataFrame:
    inputs = v.FcffInputs(
        revenue=1000.0,
        revenue_growth=(0.10, 0.08, 0.06, 0.04, 0.025),
        ebit_margin=0.15,
        wacc=0.09,
        terminal_growth=0.025,
        tax_rate=0.24,
        sales_to_capital=2.0,
        net_debt=100.0,
        shares=10.0,
    )
    return v.sensitivity_grid(
        inputs,
        model=lambda i: v.fcff_dcf(i)[1].per_share_gordon,
        rows=("wacc", [0.08, 0.09, 0.10]),
        cols=("terminal_growth", [0.02, 0.025, 0.12]),
    )


def _history_rows() -> pl.DataFrame:
    """Two fetches an hour apart priced on the standard basis, as the History view plots them."""
    basis = history.standard_basis(None)
    rows = [
        history.price(fx.snapshot(fetched=fx.FETCHED + timedelta(hours=hours)), basis).current
        for hours in (0, 1)
    ]
    return pl.DataFrame(rows, schema=history.HISTORY_SCHEMA)


@functools.cache
def _chart_builders() -> dict[str, Any]:
    """Figure name to a callable taking ``theme``, for every themed chart the workbench draws."""
    base = _inputs()
    scenarios = {"bear": {"target_margin": 0.15}, "base": {}, "bull": {"target_margin": 0.4}}
    table = im.scenario_table(base, scenarios)
    weighted = im.weighted_scenarios(base, scenarios, {"bear": 1, "base": 2, "bull": 1})
    market = {"Price": 300.0, "High": 600.0}
    grid = im.implied_grid(
        base,
        target_equity=300.0,
        solve_for="high_growth",
        rows=("target_margin", [0.15, 0.25]),
        cols=("cost_of_capital", [0.08, 0.10, 0.12]),
    )
    summary = pl.DataFrame(
        {
            "model": ["residual_income", "fcff_gordon"],
            "value_per_share": [60.0, 40.0],
            "upside_vs_price": [0.2, -0.2],
        }
    )
    schedule = cm.Schedule(
        base_year=2026, firm=(90.0, 60.0), conditional=(20.0, 0.0), capital=(0.0, 0.0)
    )
    overlay = cm.overlay(base, schedule, compute_ratio=0.5)
    plan = fd.funding_plan(base, fd.FundingInputs(minimum_cash=5.0), base_year=2026)
    projection = pl.DataFrame(
        [(label, year, 1e9 * year) for label in ("Tools", "Services") for year in (1, 2)],
        schema=["label", "year", "revenue"],
        orient="row",
    )
    by_segment = pl.DataFrame(
        {
            "segment": ["tools", sg.NET_CLAIMS],
            "label": ["Tools", "Net claims"],
            "per_share": [50.0, -20.0],
        }
    )
    paths = {f"s{i}": {"high_growth": 0.10 + 0.02 * i} for i in range(9)}
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    term = chains.term_structure(priced)
    month = fx.expiries()[1]
    rows = _history_rows()
    return {
        "implied_growth_heatmap": lambda t: charts.implied_growth_heatmap(
            grid, row_field="target_margin", col_field="cost_of_capital", base=(0.25, 0.10), theme=t
        ),
        "value_heatmap_diverging": lambda t: charts.value_heatmap(
            _per_share_grid(),
            row_field="wacc",
            col_field="terminal_growth",
            base=(0.09, 0.025),
            current=80.0,
            theme=t,
        ),
        "value_heatmap_sequential": lambda t: charts.value_heatmap(
            _per_share_grid(), row_field="wacc", col_field="terminal_growth", theme=t
        ),
        "valuation_summary": lambda t: charts.valuation_summary_figure(
            summary, price=50.0, cross_checks=("fcff_gordon",), theme=t
        ),
        "scenario_ladder": lambda t: charts.scenario_ladder_figure(table, market=market, theme=t),
        "scenario_distribution": lambda t: charts.scenario_distribution_figure(
            weighted, market=market, theme=t
        ),
        "revenue_paths": lambda t: charts.revenue_path_figure(base, paths, theme=t),
        "commitments": lambda t: charts.commitments_figure(overlay, theme=t),
        "funding": lambda t: charts.funding_figure(plan.frame, minimum_cash=5.0, theme=t),
        "shares": lambda t: charts.shares_figure(plan.frame, theme=t),
        "segment_revenue": lambda t: segments_charts.revenue_figure(projection, theme=t),
        "segment_value": lambda t: segments_charts.value_figure(by_segment, price=135.0, theme=t),
        "option_smile": lambda t: option_charts.smile_figure(
            priced.frame, fx.expiries(), underlying=priced.underlying, theme=t
        ),
        "option_term": lambda t: option_charts.term_figure(term, theme=t),
        "option_greeks": lambda t: option_charts.greeks_figure(
            priced.frame, month, compare_source=True, underlying=priced.underlying, theme=t
        ),
        # The Options page draws the surface on the ordinal stops; the default is the ramp.
        "option_surface": lambda t: option_charts.surface_figure(
            priced.frame, stops=terminal.ORDINAL if t is terminal.CHARTS else None, theme=t
        ),
        "option_surface_3d": lambda t: option_charts.surface_figure(priced.frame, kind="3d", theme=t),
        "option_history": lambda t: option_charts.history_figure(rows, "atm_iv_30d", theme=t),
        "option_open_interest": lambda t: option_charts.open_interest_figure(
            priced.frame, month, underlying=priced.underlying, theme=t
        ),
        "option_spread": lambda t: option_charts.spread_figure(
            priced.frame, month, underlying=priced.underlying, theme=t
        ),
    }


CHART_NAMES = sorted(_chart_builders())


@pytest.fixture
def builders() -> dict[str, Any]:
    return _chart_builders()


def test_text_is_legible_on_black_and_on_panels() -> None:
    for surface in (terminal.BACKGROUND, terminal.PANEL):
        assert _contrast(terminal.TEXT, surface) >= 7
        assert _contrast(terminal.MUTED, surface) >= 4.5


@pytest.mark.parametrize("stop", [*terminal.RAMP, *terminal.DIVERGING])
def test_heatmap_cell_text_is_legible_on_every_fill(stop: str) -> None:
    assert _contrast(terminal.CHARTS.cell_text, stop) >= 4.5


def test_the_sequential_fill_rises_in_lightness() -> None:
    steps = [_luminance(color) for color in terminal.RAMP]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)


def test_the_ordinal_scale_rises_to_the_accent_and_reads_on_black() -> None:
    steps = [_luminance(color) for color in terminal.ORDINAL]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert terminal.ORDINAL[-1] == terminal.CYAN
    assert _contrast(terminal.ORDINAL[0], terminal.BACKGROUND) >= 2


def test_series_fill_every_slot_and_read_on_black() -> None:
    assert len(terminal.SERIES) == charts.MAX_SERIES == len(set(terminal.SERIES))
    for color in terminal.SERIES:
        assert _contrast(color, terminal.BACKGROUND) >= 3


def test_cyan_green_and_mango_lead_the_series() -> None:
    assert terminal.SERIES[:3] == (terminal.CYAN, terminal.GREEN, terminal.MANGO)
    assert terminal.ACCENT == terminal.CYAN == terminal.CHARTS.series[0]


def test_body_text_is_white_and_the_green_is_not_neon() -> None:
    red, green, blue = (int(terminal.TEXT[i : i + 2], 16) for i in (1, 3, 5))
    assert min(red, green, blue) >= 0xE0 and max(red, green, blue) - min(red, green, blue) <= 8
    # The accent reads clearly on black but sits well below a neon green (15.5:1).
    assert 7 <= _contrast(terminal.GREEN, terminal.BACKGROUND) <= 12


def test_reference_lines_stand_apart_from_the_company_marks() -> None:
    assert terminal.REFERENCE != terminal.ACCENT
    assert terminal.CHARTS.market == terminal.REFERENCE
    assert terminal.CHARTS.negative == terminal.NEGATIVE != terminal.REFERENCE


@pytest.mark.parametrize("name", CHART_NAMES)
def test_terminal_charts_keep_no_light_color(builders, name: str) -> None:
    fig = builders[name](terminal.CHARTS)
    assert fig.layout.paper_bgcolor == fig.layout.plot_bgcolor == terminal.BACKGROUND
    assert fig.layout.template == pio.templates["plotly_dark"]
    assert not _LIGHT_COLORS & set(_strings(fig.to_plotly_json()))


def test_the_net_claims_bar_reads_as_negative_only_in_the_terminal_theme(builders) -> None:
    builder = builders["segment_value"]
    assert list(builder(terminal.CHARTS).data[0].marker.color)[-1] == terminal.NEGATIVE
    assert list(builder(charts.LIGHT).data[0].marker.color)[-1] == charts._TEXT_SECONDARY


@pytest.mark.parametrize("name", CHART_NAMES)
def test_the_light_theme_draws_the_light_look(builders, name: str) -> None:
    fig = builders[name](charts.LIGHT)
    assert fig.layout.paper_bgcolor == charts._SURFACE
    assert fig.layout.template == pio.templates["plotly_white"]
    assert fig.layout.font.family is None


@pytest.mark.parametrize(
    "function",
    [
        charts.implied_growth_heatmap,
        charts.value_heatmap,
        charts.valuation_summary_figure,
        charts.scenario_ladder_figure,
        charts.scenario_distribution_figure,
        charts.revenue_path_figure,
        charts.commitments_figure,
        charts.funding_figure,
        charts.shares_figure,
        segments_charts.revenue_figure,
        segments_charts.value_figure,
        option_charts.smile_figure,
        option_charts.term_figure,
        option_charts.greeks_figure,
        option_charts.surface_figure,
        option_charts.history_figure,
        option_charts.open_interest_figure,
        option_charts.spread_figure,
    ],
)
def test_a_caller_that_passes_no_theme_gets_light(function: Any) -> None:
    assert inspect.signature(function).parameters["theme"].default is charts.LIGHT


def _bond_run() -> bc.BondRun:
    return bc.run(bond_config())


@pytest.mark.parametrize("function", [bond_charts.price_yield, bond_charts.scenario_heatmap])
def test_bond_figures_draw_the_light_look_by_default(function: Any) -> None:
    fig = function(_bond_run())
    assert fig.layout.paper_bgcolor == charts._SURFACE
    assert fig.layout.template == pio.templates["plotly_white"]


@pytest.mark.parametrize("function", [bond_charts.price_yield, bond_charts.scenario_heatmap])
def test_bond_figures_take_the_terminal_theme(function: Any) -> None:
    assert inspect.signature(function).parameters["theme"].default is charts.LIGHT
    fig = function(_bond_run(), theme=terminal.CHARTS)
    assert fig.layout.paper_bgcolor == fig.layout.plot_bgcolor == terminal.BACKGROUND
    assert not _LIGHT_COLORS & set(_strings(fig.to_plotly_json()))


def _config() -> dict[str, Any]:
    return tomllib.loads(CONFIG.read_text(encoding="utf-8"))["theme"]


def test_the_streamlit_theme_matches_the_chart_palette() -> None:
    theme = _config()
    assert theme["base"] == "dark"
    assert theme["backgroundColor"] == terminal.BACKGROUND
    assert theme["secondaryBackgroundColor"] == terminal.PANEL
    assert theme["textColor"] == terminal.TEXT
    assert theme["borderColor"] == terminal.GRID
    assert theme["font"] == terminal.FONT
    assert tuple(theme["chartCategoricalColors"]) == terminal.SERIES
    assert theme["grayTextColor"] == terminal.MUTED
    assert theme["greenTextColor"] == terminal.GREEN
    assert theme["redTextColor"] == terminal.NEGATIVE
    assert theme["dataframeBorderColor"] == terminal.GRID
    assert theme["dataframeHeaderBackgroundColor"] == terminal.PANEL
    assert theme["dataframeHeaderTextColor"] == terminal.TEXT


def test_primary_fills_carry_a_legible_white_label() -> None:
    assert _contrast("#ffffff", _config()["primaryColor"]) >= 4.5


def test_gains_are_not_the_body_text_color() -> None:
    theme = _config()
    assert theme["greenTextColor"] != theme["textColor"]
    assert theme["greenTextColor"] != theme["redTextColor"]


@pytest.mark.parametrize("hue", ["green", "red", "yellow", "blue", "gray"])
def test_alert_and_delta_pairs_are_legible(hue: str) -> None:
    theme = _config()
    assert _contrast(theme[f"{hue}TextColor"], theme[f"{hue}BackgroundColor"]) >= 4.5
