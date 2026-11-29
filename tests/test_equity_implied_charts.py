"""Tests for the reverse-DCF and valuation charts (markets_workbench.equity.implied_charts)."""

from __future__ import annotations

import polars as pl
import pytest

from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import valuation as v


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


def test_money_and_formatters():
    assert charts.money(1.23e12) == "$1.2T"
    assert charts.money(46.4e9) == "$46.4B"
    assert charts.money(-86.1e9) == "-$86.1B"
    assert charts.money(None) == "n/a"
    assert charts.format_axis("target_margin", 0.275) == "27.5%"
    assert charts.format_axis("sales_to_capital", 1.5) == "1.5x"
    assert charts.format_axis("sales_to_capital", 2.0) == "2x"
    assert charts.format_value("revenue_cagr", 0.374) == "37%"
    assert charts.format_value("sales_to_capital", 1.5) == "1.50x"


def test_heatmap_labels_sales_to_capital_as_a_multiple():
    grid = im.implied_grid(
        _inputs(),
        target_equity=300.0,
        solve_for="high_growth",
        rows=("sales_to_capital", [1.0, 2.0]),
        cols=("target_margin", [0.15, 0.275]),
    )
    fig = charts.implied_growth_heatmap(
        grid, row_field="sales_to_capital", col_field="target_margin", base=(2.0, 0.275)
    )
    heat = fig.data[0]
    assert list(heat.y) == ["1x", "2x"]
    assert list(heat.x) == ["15%", "27.5%"]
    assert heat.colorbar.tickformat == ".0%"
    assert heat.text[0][0].endswith("</span>") and "%" in heat.text[0][0]


def test_heatmap_solved_multiple_formats_cells_and_colorbar():
    grid = im.implied_grid(
        _inputs(),
        target_equity=300.0,
        solve_for="sales_to_capital",
        rows=("cost_of_capital", [0.09, 0.11]),
        cols=("target_margin", [0.20, 0.30]),
    )
    fig = charts.implied_growth_heatmap(
        grid, row_field="cost_of_capital", col_field="target_margin", value="sales_to_capital"
    )
    heat = fig.data[0]
    assert heat.colorbar.tickformat == ".2f" and heat.colorbar.ticksuffix == "x"
    assert "%{z:.2f}x" in heat.hovertemplate
    solved = [t for row in heat.text for t in row if t]
    assert solved and all("x<br>" in t for t in solved)


def test_heatmap_marks_unsolved_cells():
    grid = pl.DataFrame(
        {
            "cost_of_capital": [0.1, 0.1],
            "target_margin": [0.1, 0.2],
            "high_growth": [None, 0.3],
            "terminal_revenue": [None, 500.0],
            "revenue_cagr": [None, 0.17],
            "solved": [False, True],
        }
    )
    fig = charts.implied_growth_heatmap(grid, row_field="cost_of_capital", col_field="target_margin")
    assert [a.text for a in fig.layout.annotations] == ["no solution"]


def test_scenario_ladder_merges_close_market_labels():
    table = im.scenario_table(_inputs(), {"base": {}, "bull": {"target_margin": 0.4}})
    fig = charts.scenario_ladder_figure(table, market={"IPO": 300.0, "Close": 301.0, "High": 600.0})
    labels = [a.text for a in fig.layout.annotations]
    assert any(t.startswith("IPO / Close") for t in labels)
    assert sum("High" in t for t in labels) == 1


def test_revenue_path_caps_series_and_labels_ends():
    inputs = _inputs()
    fig = charts.revenue_path_figure(inputs, {"a": {}, "b": {"high_growth": 0.3}})
    assert len(fig.data) == 2
    assert len(fig.layout.annotations) == 2
    assert charts.MAX_PATHS == 2 * charts.MAX_SERIES
    too_many = {f"s{i}": {} for i in range(charts.MAX_PATHS + 1)}
    with pytest.raises(ValueError, match=str(charts.MAX_PATHS)):
        charts.revenue_path_figure(inputs, too_many)


def test_revenue_path_past_the_palette_repeats_colors_dashed():
    inputs = _inputs()
    paths = {f"s{i}": {"high_growth": 0.10 + 0.02 * i} for i in range(9)}
    fig = charts.revenue_path_figure(inputs, paths)
    assert len(fig.data) == 9
    assert [t.line.dash for t in fig.data[:8]] == ["solid"] * 8
    ninth = fig.data[8]
    assert ninth.name == "s8"
    assert ninth.line.dash == "dash"
    assert ninth.line.color == fig.data[0].line.color
    # every path keeps its end label, in its line's color
    labels = {a.text.split()[0]: a.font.color for a in fig.layout.annotations}
    assert len(labels) == 9 and labels["s8"] == fig.data[0].line.color
    full = {f"s{i}": {} for i in range(charts.MAX_PATHS)}
    assert len(charts.revenue_path_figure(inputs, full).data) == charts.MAX_PATHS


def test_revenue_path_labels_that_finish_close_are_pushed_apart():
    inputs = _inputs()
    fig = charts.revenue_path_figure(inputs, {"a": {}, "b": {}, "c": {"high_growth": 0.5}})
    ys = sorted(a.y for a in fig.layout.annotations)
    # a and b end on the same revenue; their labels sit at least 4.5% of the top apart
    assert ys[1] - ys[0] >= 0.045 * ys[2] - 1e-9


def test_scenario_distribution_figure_bars_expected_and_market_lines():
    scenarios = {"bear": {"target_margin": 0.10}, "base": {}, "bull": {"target_margin": 0.40}}
    table = im.weighted_scenarios(_inputs(), scenarios, {"bear": 1, "base": 2, "bull": 1})
    market = {"Low": 50.0, "High": 2000.0}
    fig = charts.scenario_distribution_figure(table, market=market, title="t")
    (bars,) = fig.data
    assert bars.type == "bar"
    # one bar per scenario, the expected-value row dropped, drawn tallest first
    assert list(bars.text) == ["base", "bear", "bull"]
    values = table.get_column("equity_value").to_list()
    assert list(bars.x) == pytest.approx([values[1], values[0], values[2]])
    assert list(bars.y) == pytest.approx([0.5, 0.25, 0.25])
    assert [c[0] for c in bars.customdata] == ["base", "bear", "bull"]
    assert bars.textposition == "outside"
    # one dotted line at the expected value, one dashed line per market value
    shapes = fig.layout.shapes
    assert len(shapes) == 1 + len(market)
    dotted = [s for s in shapes if s.line.dash == "dot"]
    assert len(dotted) == 1 and dotted[0].x0 == pytest.approx(values[3])
    assert sorted(s.x0 for s in shapes if s.line.dash == "dash") == [50.0, 2000.0]
    texts = [a.text for a in fig.layout.annotations]
    assert any(t.startswith("Expected value") for t in texts)
    assert any(t.startswith("Low ") for t in texts) and any(t.startswith("High ") for t in texts)
    assert fig.layout.yaxis.tickformat == ".0%"
    assert fig.layout.height == 380
    # bars are about 1.5% of the axis span wide
    span = max([*values, *market.values()]) - min([0.0, *values, *market.values()])
    assert bars.width[0] == pytest.approx(0.015 * span)


def test_scenario_distribution_figure_merges_close_market_labels_like_the_ladder():
    table = im.weighted_scenarios(_inputs(), {"a": {}, "b": {"target_margin": 0.4}}, {"a": 1})
    market = {"IPO": 300.0, "Close": 301.0}
    fig = charts.scenario_distribution_figure(table, market=market)
    texts = [a.text for a in fig.layout.annotations]
    assert sum(t.startswith("IPO / Close") for t in texts) == 1
    # a zero-weight scenario is left out, as in the distribution statistics
    assert list(fig.data[0].text) == ["a"]
    assert list(fig.data[0].y) == pytest.approx([1.0])


def test_scenario_distribution_figure_staggers_market_labels_but_the_ladder_does_not():
    table = im.weighted_scenarios(_inputs(), {"a": {}, "b": {"target_margin": 0.4}}, {"a": 1})
    market = {"One": 100.0, "Two": 500.0, "Three": 900.0}
    dist = charts.scenario_distribution_figure(table, market=market)
    shifts = [a.yshift for a in dist.layout.annotations if a.text.split()[0] in market]
    assert shifts == [None, 14, None]
    ladder = charts.scenario_ladder_figure(table, market=market)
    assert all(a.yshift is None for a in ladder.layout.annotations)


def test_bar_labels_merge_names_that_would_print_over_each_other():
    # right and left sit 1 apart at one height: one label, names left to right
    text = charts._bar_labels(
        [101.0, 100.0, 300.0], [0.4, 0.4, 0.2], ["right", "left", "far"], char=1.0, dy=0.05
    )
    assert text == ["left / right", "", "far"]
    # close in value but at different heights: both keep their labels
    assert charts._bar_labels([100.0, 101.0], [0.4, 0.1], ["a", "b"], char=1.0, dy=0.05) == [
        "a",
        "b",
    ]
    # a merged label is wider and reaches a bar the short labels did not
    text = charts._bar_labels(
        [100.0, 107.0, 104.0], [0.2, 0.2, 0.2], ["aaaa", "bbbb", "cccc"], char=1.0, dy=0.05
    )
    assert text == ["aaaa / cccc / bbbb", "", ""]


# ------------------------------------------------------------------ valuation charts


def _fcff() -> v.FcffInputs:
    return v.FcffInputs(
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


def _per_share_grid() -> pl.DataFrame:
    return v.sensitivity_grid(
        _fcff(),
        model=lambda i: v.fcff_dcf(i)[1].per_share_gordon,
        rows=("wacc", [0.08, 0.09, 0.10]),
        cols=("terminal_growth", [0.02, 0.025, 0.12]),
    )


def test_format_axis_valuation_fields():
    assert charts.format_axis("wacc", 0.0875) == "8.75%"
    assert charts.format_axis("terminal_growth", 0.025) == "2.5%"
    assert charts.format_axis("revenue_growth", 0.10) == "10%"
    assert charts.format_axis("ebit_margin", 0.155) == "15.5%"
    assert charts.format_axis("exit_ev_ebitda", 12.0) == "12x"
    assert charts.format_axis("exit_ev_ebitda", 8.5) == "8.5x"
    assert charts.format_axis("sales_to_capital", 1.5) == "1.5x"
    assert charts.format_axis("revenue", 2e9) == "$2.0B"
    assert charts.field_label("exit_ev_ebitda") == "Exit EV/EBITDA"


def test_value_heatmap_dollar_cells_diverge_around_the_price():
    fig = charts.value_heatmap(
        _per_share_grid(),
        row_field="wacc",
        col_field="terminal_growth",
        value="per_share",
        fmt=lambda x: f"${x:,.0f}",
        base=(0.09, 0.025),
        title="FCFF value per share",
        current=50.0,
    )
    heat = fig.data[0]
    assert list(heat.y) == [0, 1, 2] and list(heat.x) == [0, 1, 2]
    assert list(fig.layout.yaxis.ticktext) == ["8%", "9%", "10%"]
    assert list(fig.layout.xaxis.ticktext) == ["2%", "2.5%", "12%"]
    solved = [t for row in heat.text for t in row if t]
    assert len(solved) == 6 and all(t.startswith("$") for t in solved)
    assert heat.zmid == 50.0
    # red below the price, neutral gray at it, blue above
    assert [c for _, c in heat.colorscale] == [
        "#e34948",
        "#f2a3a2",
        "#f0efec",
        "#9ec5f4",
        "#3987e5",
    ]
    assert "against $50" in heat.customdata[1][1]
    assert heat.customdata[1][1].startswith("Terminal growth: 2.5%<br>WACC: 9%<br>")
    # terminal growth of 12% is above every WACC: no solution down that column
    assert [a.text for a in fig.layout.annotations] == ["no solution"] * 3
    (outline,) = fig.layout.shapes
    assert (outline.x0, outline.y0) == (0.5, 0.5)  # the middle cell


def test_value_heatmap_without_price_is_sequential_and_marks_the_nearest_cell():
    grid = _per_share_grid()
    fig = charts.value_heatmap(
        grid,
        row_field="wacc",
        col_field="terminal_growth",
        value="per_share",
        fmt=lambda x: f"${x:,.2f}",
        base=(0.0912, 0.0249),  # off the grid values by less than half a step
        title="t",
    )
    heat = fig.data[0]
    assert heat.zmid is None
    assert [c for _, c in heat.colorscale] == charts._BLUE_RAMP
    assert not any("against" in c for row in heat.customdata for c in row)
    (outline,) = fig.layout.shapes
    assert (outline.x0, outline.y0) == (0.5, 0.5)
    outside = charts.value_heatmap(
        grid, row_field="wacc", col_field="terminal_growth", base=(0.20, 0.025), title="t"
    )
    assert not outside.layout.shapes


def test_value_heatmap_formats_multiple_axes_and_infers_solved():
    grid = pl.DataFrame(
        {
            "exit_ev_ebitda": [8.0, 8.0, 12.0, 12.0],
            "ebit_margin": [0.1, 0.2, 0.1, 0.2],
            "per_share": [30.0, None, 45.0, 60.0],
        }
    )
    fig = charts.value_heatmap(
        grid, row_field="exit_ev_ebitda", col_field="ebit_margin", value="per_share", title="t"
    )
    heat = fig.data[0]
    assert list(fig.layout.yaxis.ticktext) == ["8x", "12x"]
    assert list(fig.layout.xaxis.ticktext) == ["10%", "20%"]
    assert heat.text[0][1] == ""
    assert [a.text for a in fig.layout.annotations] == ["no solution"]


def test_value_heatmap_keeps_inputs_that_share_a_rounded_label_apart():
    # $2.00B and $2.04B both label as $2.0B; drawn by label they shared one column.
    grid = pl.DataFrame(
        {
            "wacc": [0.08, 0.08, 0.09, 0.09],
            "revenue": [2.0e9, 2.04e9, 2.0e9, 2.04e9],
            "per_share": [40.0, 41.0, 35.0, 36.0],
        }
    )
    fig = charts.value_heatmap(
        grid,
        row_field="wacc",
        col_field="revenue",
        value="per_share",
        base=(0.09, 2.04e9),
        title="t",
    )
    heat = fig.data[0]
    assert list(fig.layout.xaxis.ticktext) == ["$2.0B", "$2.0B"]
    assert list(heat.x) == [0, 1]
    assert list(fig.layout.xaxis.tickvals) == [0, 1]
    assert [list(row) for row in heat.z] == [[40.0, 41.0], [35.0, 36.0]]
    assert "Revenue: $2,000,000,000<br>" in heat.customdata[0][0]
    assert "Revenue: $2,040,000,000<br>" in heat.customdata[0][1]
    (outline,) = fig.layout.shapes
    assert (outline.x0, outline.y0) == (0.5, 0.5)  # second column, second row


def test_nearest_on_an_uneven_grid():
    values = [0.02, 0.025, 0.06]
    # inside the range: always the nearest cell, though 0.05 is far from every value
    assert charts._nearest(values, 0.05) == 2
    assert charts._nearest(values, 0.04) == 1
    assert charts._nearest(values, 0.02) == 0
    # past an end: within half that end's interval only
    assert charts._nearest(values, 0.0175) == 0
    assert charts._nearest(values, 0.017) is None
    assert charts._nearest(values, 0.0775) == 2
    assert charts._nearest(values, 0.078) is None
    assert charts._nearest([0.05], 0.05) == 0
    assert charts._nearest([0.05], 0.06) is None
    assert charts._nearest([], 0.05) is None
    grid = pl.DataFrame(
        {
            "wacc": [0.08] * 3 + [0.09] * 3,
            "terminal_growth": values * 2,
            "per_share": [50.0, 55.0, 90.0, 45.0, 48.0, 70.0],
        }
    )
    fig = charts.value_heatmap(
        grid, row_field="wacc", col_field="terminal_growth", base=(0.08, 0.05), title="t"
    )
    (outline,) = fig.layout.shapes
    assert (outline.x0, outline.y0) == (1.5, -0.5)  # third column, first row


def test_valuation_summary_figure_one_axis_with_the_price_line():
    summary = pl.DataFrame(
        {
            "model": ["residual_income", "fcff_gordon", "peer_pe", "scenario_target"],
            "value_per_share": [60.0, 40.0, 55.0, 42.0],
            "upside_vs_price": [0.2, -0.2, 0.1, -0.16],
        }
    )
    fig = charts.valuation_summary_figure(
        summary, price=50.0, cross_checks=("fcff_gordon", "scenario_target")
    )
    assert len(fig.data) == 1
    dots = fig.data[0]
    assert list(dots.x) == [60.0, 40.0, 55.0, 42.0]
    assert list(dots.y) == [
        "Residual income",
        "FCFF, Gordon terminal value (cross-check)",
        "Peers, P/E",
        "Scenario target (cross-check)",
    ]
    assert list(dots.marker.symbol) == ["circle", "circle-open", "circle", "circle-open"]
    assert dots.text[0] == "$60.00 (+20%)"
    (price_line,) = fig.layout.shapes
    assert price_line.x0 == price_line.x1 == 50.0
    assert any(a.text == "Price $50.00" for a in fig.layout.annotations)
    layout = fig.to_dict()["layout"]
    assert "xaxis2" not in layout and "yaxis2" not in layout
    lo, hi = fig.layout.xaxis.range
    assert lo < 40.0 and hi > 60.0


def test_valuation_summary_figure_empty_summary():
    empty = pl.DataFrame(
        schema={"model": pl.String, "value_per_share": pl.Float64, "upside_vs_price": pl.Float64}
    )
    fig = charts.valuation_summary_figure(empty, price=50.0)
    assert any(a.text == "No model produced a value per share" for a in fig.layout.annotations)


def test_commitments_figure_stacks_committed_and_draws_the_need():
    from markets_workbench.equity import commitments as cm

    inputs = im.DcfInputs(
        revenue=100e9, operating_margin=0.1, high_growth=0.2, target_margin=0.25, cost_of_capital=0.1
    )
    sched = cm.Schedule(
        base_year=2026, firm=(90e9, 60e9), conditional=(20e9, 0.0), capital=(0.0, 0.0)
    )
    frame = cm.overlay(inputs, sched, compute_ratio=0.5)
    fig = charts.commitments_figure(frame)
    assert [t.type for t in fig.data] == ["bar", "bar", "scatter"]
    assert [t.name for t in fig.data] == [
        "Committed, firm",
        "Committed, conditional",
        "Compute the revenue path needs",
    ]
    assert fig.layout.barmode == "stack"
    assert list(fig.data[0].x) == list(range(2027, 2037))
    assert fig.data[0].y[0] == 90e9 and fig.data[1].y[0] == 20e9
    assert fig.data[2].y[0] == pytest.approx(60e9)
    # one color per role, in the palette order, on the light theme by default
    assert fig.data[0].marker.color == charts.LIGHT.series[1]
    assert fig.data[2].line.color == charts.LIGHT.series[0]
