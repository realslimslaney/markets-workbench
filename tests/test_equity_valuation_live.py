"""Tests for the Valuation page's live overrides (markets_workbench.equity.valuation_live)."""

from __future__ import annotations

import tomllib
from dataclasses import replace
from datetime import date

import pytest

from markets_workbench.equity import paths
from markets_workbench.equity import valuation_config as vc
from markets_workbench.equity import valuation_live as live

RF, ERP = 0.04, 0.05
ROW = {
    "ticker": "ABC",
    "company_name": "ABC Corp",
    "sector": "Industrials",
    "theme": "corporate",
    "as_of": "2026-09-30",
    "close": 50.0,
    "diluted_shares_fy": 100e6,
    "market_cap": 5e9,
    "revenue_ttm": 2e9,
    "revenue_fy": 1.9e9,
    "revenue_cagr_2y": 0.10,
    "ebit_margin_fy": 0.15,
    "da_fy": 95e6,
    "capex_fy": 133e6,
    "ebitda_fy": 380e6,
    "nopat_tax_rate": 0.24,
    "interest_expense_fy": 50e6,
    "total_debt": 1e9,
    "net_cash": -600e6,
    "equity_fye": 1.5e9,
    "common_equity_q": 1.45e9,  # insurer book seeds from common equity
    "beta": 1.2,
    "net_income_ttm": 210e6,
    "net_income_common_ttm": 205e6,
    "roe_fy": 0.14,
}


def _config(**changes) -> vc.ValuationConfig:
    data = vc.scaffold({**ROW, **changes}, risk_free=RF, equity_risk_premium=ERP)
    return vc.config_from_dict(tomllib.loads(vc.render_scaffold(data)))


def test_first_year_and_grid_base():
    assert live.first_year(0.12) == 0.12
    assert live.first_year((0.10, 0.08)) == 0.10
    inputs = _config().fcff_inputs()
    path = inputs.revenue_growth
    assert live.grid_base(inputs, "revenue_growth") == pytest.approx(sum(path) / len(path))
    assert live.grid_base(inputs, "wacc") == inputs.wacc
    assert live.grid_base(inputs, "exit_ev_ebitda") is None


def test_defaults_are_the_file_values_with_the_implied_exit_multiple():
    config = _config()
    base = vc.run(config)
    start = live.defaults(config, base)
    assert start["revenue_growth"] == pytest.approx(0.10)
    assert start["ebit_margin"] == pytest.approx(0.15)
    assert start["wacc"] == pytest.approx(config.wacc_result().wacc)
    assert start["terminal_growth"] == pytest.approx(0.025)
    # no exit multiple in the file: the slider starts where both terminal methods agree
    assert base.fcff.implied_exit_multiple is not None
    assert start["exit_ev_ebitda"] == round(base.fcff.implied_exit_multiple, 1)
    assert live.file_values(config, base)["exit_ev_ebitda"] is None


def _near_zero_exit() -> vc.ValuationConfig:
    """A valid file whose Gordon value implies an exit multiple of about 0.0097x."""
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP)
    data["dcf"].update(
        revenue_growth=0.0,
        ebit_margin=0.10,
        tax_rate=0.25,
        wacc=0.09,
        terminal_growth=0.02,
        capex_pct_revenue=0.1249,
        da_pct_revenue=0.05,
    )
    return vc.config_from_dict(tomllib.loads(vc.render_scaffold(data)))


def test_a_near_zero_implied_exit_multiple_seeds_the_floor():
    config = _near_zero_exit()
    base = vc.run(config)
    assert base.fcff.implied_exit_multiple == pytest.approx(0.009714, abs=1e-6)
    assert live.implied_exit(base) == 0.0
    start = live.defaults(config, base)
    assert start["exit_ev_ebitda"] == live.EXIT_FLOOR == 0.5
    overrides = live.changes(config, base, start)
    assert overrides == (("exit_ev_ebitda", 0.5),)
    # rounded to 0.0x the override raised "exit_ev_ebitda must be positive"
    moved = live.run_live(config, overrides)
    assert moved.inputs.exit_ev_ebitda == 0.5
    assert moved.fcff.per_share_exit is not None


def test_an_implied_exit_multiple_above_the_floor_is_kept():
    config = _config()
    base = vc.run(config)
    implied = live.implied_exit(base)
    assert implied is not None and implied > live.EXIT_FLOOR
    assert live.defaults(config, base)["exit_ev_ebitda"] == implied


def test_no_exit_slider_without_depreciation():
    # Without capex or D&A the scaffold uses sales_to_capital, so there is no EBITDA.
    config = _config(da_fy=None)
    base = vc.run(config)
    assert not live.exit_available(config)
    assert live.defaults(config, base)["exit_ev_ebitda"] is None
    assert live.changes(config, base, {"exit_ev_ebitda": 10.0}) == ()


def test_changes_keep_only_moved_inputs():
    config = _config()
    base = vc.run(config)
    start = live.defaults(config, base)
    # at the defaults only the exit multiple counts, since the file sets none
    assert live.changes(config, base, start) == (("exit_ev_ebitda", start["exit_ev_ebitda"]),)
    moved = {**start, "wacc": start["wacc"] + 0.01}
    assert dict(live.changes(config, base, moved))["wacc"] == pytest.approx(start["wacc"] + 0.01)
    with pytest.raises(ValueError, match="unknown live inputs"):
        live.changes(config, base, {"beta": 1.0})


def test_apply_shifts_paths_in_dcf_and_scenarios():
    config = _config()
    shifted = live.apply(config, {"revenue_growth": 0.15, "ebit_margin": 0.20})
    before, after = config.dcf["revenue_growth"], shifted.dcf["revenue_growth"]
    assert after == pytest.approx(tuple(g + 0.05 for g in before))
    assert shifted.dcf["ebit_margin"] == pytest.approx(0.20)
    for name in ("bull", "bear"):
        old, new = config.scenarios[name].overrides, shifted.scenarios[name].overrides
        assert new["revenue_growth"] == pytest.approx(tuple(g + 0.05 for g in old["revenue_growth"]))
        assert new["ebit_margin"] == pytest.approx(old["ebit_margin"] + 0.05)
    assert shifted.scenarios["base"].overrides == {}
    # the file's config is untouched
    assert config.dcf["revenue_growth"] == before


def test_apply_replaces_rates_and_run_live_moves_the_target():
    config = _config()
    base = vc.run(config)
    higher = live.run_live(config, {"wacc": base.inputs.wacc + 0.01})
    assert higher.inputs.wacc == pytest.approx(base.inputs.wacc + 0.01)
    assert higher.target is not None and base.target is not None
    assert higher.target.target < base.target.target
    faster = live.run_live(config, (("revenue_growth", 0.20),))
    assert faster.target is not None and faster.target.target > base.target.target
    assert live.run_live(config).target == base.target
    with pytest.raises(ValueError):
        live.run_live(config, {"terminal_growth": base.inputs.wacc + 0.01})
    with pytest.raises(ValueError, match="unknown live inputs"):
        live.apply(config, {"shares": 1.0})


def test_headline_by_lens():
    corporate = vc.run(_config())
    top = live.headline(corporate)
    assert top is not None and corporate.target is not None
    assert top.model == "scenario_target"
    assert top.value == pytest.approx(corporate.target.target)
    assert top.upside == pytest.approx(corporate.target.target / 50.0 - 1)
    assert live.ordered_summary(corporate).equals(corporate.summary())

    insurer = vc.run(_config(theme="insurance_life"))
    assert live.is_insurer(insurer.config)
    top = live.headline(insurer)
    assert top is not None and insurer.residual_income is not None
    assert top.model == "residual_income"
    assert top.value == pytest.approx(insurer.residual_income.value / 100e6)
    models = live.ordered_summary(insurer).get_column("model").to_list()
    assert models[0] == "residual_income"
    assert models[-2:] == ["fcff_gordon", "scenario_target"]
    # P/B: $50 x 100M shares / $1.5B book
    assert live.price_to_book(insurer) == pytest.approx(50.0 * 100e6 / 1.45e9)  # common equity
    assert live.price_to_book(corporate) is None


def test_headline_falls_back_to_the_gordon_value():
    no_scenarios = vc.run(replace(_config(), scenarios={}))
    top = live.headline(no_scenarios)
    assert top is not None and top.model == "fcff_gordon"
    assert top.value == pytest.approx(no_scenarios.fcff.per_share_gordon)


def test_path_defaults_and_file_path():
    config = _config()
    shapes = live.path_defaults(config)
    assert tuple(shapes) == live.PATH_FIELDS
    margin = shapes["ebit_margin"]
    assert margin is not None and margin.shape == "flat"
    assert margin.start == pytest.approx(0.15)
    growth = shapes["revenue_growth"]
    assert growth is not None and growth.shape in ("linear", "table")
    assert shapes["nwc_pct_revenue"] is None  # the scaffold sets no working capital
    assert live.file_horizon(config) == 5
    assert live.file_path(config, "ebit_margin", 3) == pytest.approx((0.15,) * 3)
    assert live.file_path(config, "revenue_growth", 5) == config.dcf["revenue_growth"]
    assert live.file_path(config, "nwc_pct_revenue", 3) is None


def test_a_path_override_replaces_the_base_and_scenarios_keep_their_spread():
    config = _config()
    old = config.dcf["revenue_growth"]
    new = (0.20, 0.18, 0.16, 0.14, 0.12)
    out = live.apply(config, {"revenue_growth": new})
    assert out.dcf["revenue_growth"] == new
    for name in ("bull", "bear"):
        was = config.scenarios[name].overrides["revenue_growth"]
        now = out.scenarios[name].overrides["revenue_growth"]
        # new scenario = new base + (old scenario - old base), year by year
        assert now == pytest.approx(tuple(n + (w - o) for n, w, o in zip(new, was, old, strict=True)))
    assert out.scenarios["base"].overrides == {}

    # A path over a flat base: a scenario's single margin becomes a path with its spread.
    margin = (0.10, 0.12, 0.14, 0.16, 0.18)
    spread = config.scenarios["bull"].overrides["ebit_margin"] - config.dcf["ebit_margin"]
    out = live.apply(config, {"ebit_margin": margin})
    assert out.dcf["ebit_margin"] == margin
    assert out.scenarios["bull"].overrides["ebit_margin"] == pytest.approx(
        tuple(m + spread for m in margin)
    )
    # A flat replacement moves every year alike, so the scenario stays a single number.
    out = live.apply(config, {"ebit_margin": (0.20,) * 5})
    assert out.scenarios["bull"].overrides["ebit_margin"] == pytest.approx(0.20 + spread)
    assert config.dcf["revenue_growth"] == old  # the file's config is untouched

    with pytest.raises(ValueError, match="ebit_margin has 3 values but the horizon is 5"):
        live.apply(config, {"ebit_margin": (0.1, 0.2, 0.3)})
    with pytest.raises(ValueError, match="nwc_pct_revenue is not set"):
        live.apply(config, {"nwc_pct_revenue": 0.05})


def test_horizon_resamples_the_listed_paths_and_runs():
    config = _config()
    growth = config.dcf["revenue_growth"]
    out = live.apply(config, {"horizon": 8})
    assert out.dcf["horizon"] == 8
    assert out.dcf["revenue_growth"] == pytest.approx(paths.resample(growth, 8))
    assert out.dcf["revenue_growth"][0] == growth[0]
    assert out.dcf["revenue_growth"][-1] == growth[-1]
    assert out.dcf["ebit_margin"] == config.dcf["ebit_margin"]  # a single number stays one
    assert len(out.scenarios["bull"].overrides["revenue_growth"]) == 8
    assert live.run_live(config, {"horizon": 8}).projection.height == 8

    shorter = live.run_live(config, {"horizon": 3, "ebit_margin": (0.10, 0.15, 0.20)})
    assert shorter.projection.height == 3
    assert shorter.projection.get_column("ebit_margin").to_list() == pytest.approx([0.10, 0.15, 0.20])
    # the file's own horizon changes nothing
    assert live.apply(config, {"horizon": 5}).dcf == config.dcf
    for bad in (0, 2.5, True):
        with pytest.raises(ValueError, match="horizon must be a whole number"):
            live.apply(config, {"horizon": bad})


def test_changes_compare_paths_at_the_live_horizon():
    config = _config()
    base = vc.run(config)
    growth = config.dcf["revenue_growth"]
    same = {"revenue_growth": growth, "ebit_margin": (0.15,) * 5, "horizon": 5, "tax_rate": None}
    assert live.changes(config, base, same) == ()
    bent = (0.15, 0.16, 0.17, 0.18, 0.19)
    moved = live.changes(config, base, {"ebit_margin": bent, "horizon": 5})
    assert moved == (("ebit_margin", bent),)
    assert hash(moved)  # keys the page's cache
    # At another horizon the file's own path, resampled, is not a change; the horizon is.
    eight = live.changes(config, base, {"horizon": 8, "revenue_growth": paths.resample(growth, 8)})
    assert eight == (("horizon", 8),)
    assert live.run_live(config, eight).projection.height == 8
    # a number for a per-year input is still a year-1 value
    assert live.changes(config, base, {"revenue_growth": growth[0]}) == ()
    assert live.changes(config, base, {"revenue_growth": 0.2}) == (("revenue_growth", 0.2),)


def test_sales_to_capital_is_a_live_input_only_when_the_file_sets_it():
    capex = _config()  # reinvests by capex_pct_revenue
    base = vc.run(capex)
    assert live.defaults(capex, base)["sales_to_capital"] is None
    assert live.changes(capex, base, {"sales_to_capital": 2.0}) == ()
    with pytest.raises(ValueError, match="sales_to_capital is not set"):
        live.apply(capex, {"sales_to_capital": 2.0})

    config = _config(da_fy=None)  # no capex or D&A: the scaffold reinvests by sales to capital
    base = vc.run(config)
    start = live.defaults(config, base)["sales_to_capital"]
    assert start == pytest.approx(config.dcf["sales_to_capital"])
    assert live.changes(config, base, {"sales_to_capital": start}) == ()
    efficient = live.run_live(config, live.changes(config, base, {"sales_to_capital": start * 2}))
    assert efficient.inputs.sales_to_capital == pytest.approx(start * 2)
    # half the reinvestment for the same growth, so more free cash flow and a higher value
    assert efficient.projection.get_column("reinvestment").sum() == pytest.approx(
        base.projection.get_column("reinvestment").sum() / 2
    )
    assert efficient.fcff.per_share_gordon > base.fcff.per_share_gordon


def test_cautions_flag_a_value_that_is_not_a_price():
    healthy = vc.run(_config())
    assert live.is_price(live.headline(healthy))
    assert live.cautions(healthy) == ()
    assert not live.is_price(None)

    loss = vc.run(_config(ebit_margin_fy=-0.20, operating_margin_ttm=-0.20))
    top = live.headline(loss)
    assert top is not None and top.value < 0 and not live.is_price(top)
    first, second = live.cautions(loss)
    assert first.startswith(f"The model value is -${abs(top.value):,.2f} a share")
    assert "not a price target" in first
    assert second.startswith("Free cash flow in the terminal year is at or below zero")


def test_valuation_date_reads_as_of_then_the_price_date():
    config = _config()
    assert live.valuation_date(config) == date(2026, 9, 30)
    undated = replace(config, company=replace(config.company, as_of=""))
    priced = replace(undated, market=replace(undated.market, price_date="2026-10-02"))
    assert live.valuation_date(priced) == date(2026, 10, 2)
    for text in (None, "", "Q3 2026"):
        bare = replace(undated, market=replace(undated.market, price_date=text))
        assert live.valuation_date(bare) is None


def test_year_shares_prorate_the_year_a_change_lands_in():
    start = date(2026, 9, 30)
    # Year 3 runs 30 Sep 2028 to 30 Sep 2029: 272 of its 365 days fall on or after 1 January.
    assert live.year_shares(start, date(2029, 1, 1), 5) == pytest.approx(
        (0.0, 0.0, 272 / 365, 1.0, 1.0)
    )
    # Model years that open on 1 January take the change whole from the year it starts.
    assert live.year_shares(date(2027, 1, 1), date(2029, 1, 1), 4) == (0.0, 0.0, 1.0, 1.0)
    assert live.year_shares(start, date(2020, 1, 1), 3) == (1.0, 1.0, 1.0)
    assert live.year_shares(start, date(2040, 1, 1), 3) == (0.0, 0.0, 0.0)
    # A start on 29 February counts later years from 28 February.
    assert live.year_shares(date(2028, 2, 29), date(2029, 3, 1), 2) == pytest.approx((0.0, 364 / 365))


def test_step_years_end_where_the_final_year_carries_the_whole_change():
    start = date(2026, 9, 30)
    offered = live.step_years(start, 5)
    assert offered == (2027, 2028, 2029, 2030)
    for year in offered:
        assert live.year_shares(start, date(year, 1, 1), 5)[-1] == 1.0
    # One year later the final model year would be only partly covered.
    assert live.year_shares(start, date(2031, 1, 1), 5)[-1] < 1.0
    assert live.step_years(date(2026, 11, 6), 33) == tuple(range(2027, 2037))
    assert len(live.step_years(date(2026, 11, 6), 33)) == live.STEP_YEAR_LIMIT
    assert live.step_years(start, 1) == ()


def test_step_up_adds_the_rise_by_share():
    assert live.step_up((0.21, 0.21, 0.21), 0.03, (0.0, 0.5, 1.0)) == pytest.approx(
        (0.21, 0.225, 0.24)
    )
    # The rise sits on top of whatever shape the path has.
    assert live.step_up((0.10, 0.20), 0.05, (1.0, 1.0)) == pytest.approx((0.15, 0.25))
    assert live.step_up((0.21, 0.21), 0.0, (1.0, 1.0)) == (0.21, 0.21)
    with pytest.raises(ValueError):
        live.step_up((0.21, 0.21), 0.03, (1.0,))


def test_a_dated_tax_increase_lowers_every_scenario():
    config = _config()
    base = vc.run(config)
    start = live.valuation_date(config)
    assert start is not None
    flat = live.file_path(config, "tax_rate", 5)
    assert flat == pytest.approx((0.24,) * 5)
    path = live.step_up(flat, 0.03, live.year_shares(start, date(2029, 1, 1), 5))
    assert path == pytest.approx((0.24, 0.24, 0.24 + 0.03 * 272 / 365, 0.27, 0.27))
    moved = live.run_live(config, live.changes(config, base, {"tax_rate": path, "horizon": 5}))
    assert moved.projection.get_column("tax_rate").to_list() == pytest.approx(list(path))
    assert moved.fcff.per_share_gordon < base.fcff.per_share_gordon
    # No scenario sets its own tax rate, so each one takes the stepped path.
    was = dict(base.scenarios.select("scenario", "value").iter_rows())
    now = dict(moved.scenarios.select("scenario", "value").iter_rows())
    assert set(now) == {"bull", "base", "bear"}
    assert all(now[name] < was[name] for name in was)
    # A rise of zero is the file's own path, so nothing has moved.
    unmoved = live.step_up(flat, 0.0, live.year_shares(start, date(2029, 1, 1), 5))
    assert live.changes(config, base, {"tax_rate": unmoved, "horizon": 5}) == ()


def _own_horizons() -> vc.ValuationConfig:
    """A five-year file whose bull and bear cases each run ten years.

    Every input is flat, so a scenario may set a horizon of its own. Bull sets its own
    tax rate of 25%; bear inherits the file's 21%.
    """
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP)
    for table in (data["dcf"], data["scenarios"]["bull"], data["scenarios"]["bear"]):
        for key, value in list(table.items()):
            if isinstance(value, list):
                table[key] = value[0]
    data["dcf"]["tax_rate"] = 0.21
    data["scenarios"]["bull"].update(horizon=10, tax_rate=0.25)
    data["scenarios"]["bear"].update(horizon=10)
    data["scenarios"]["bear"].pop("tax_rate", None)
    return vc.config_from_dict(tomllib.loads(vc.render_scaffold(data)))


def test_a_dated_rise_lands_on_its_date_in_a_scenario_with_its_own_horizon():
    config = _own_horizons()
    base = vc.run(config)
    assert live.file_horizon(config) == 5
    rise, effective = 0.03, date(2029, 1, 1)
    part = rise * 272 / 365  # model year 3 runs 30 Sep 2028 to 30 Sep 2029
    five = (0.21, 0.21, 0.21 + part, 0.24, 0.24)
    ten = (*five, *(0.24,) * 5)

    out = live.apply(config, {live.STEP_FIELD: (rise, effective)})
    assert out.dcf["tax_rate"] == pytest.approx(five)
    # Bull keeps its own 25% and its own ten years, and takes the same rise from the same date.
    assert out.scenarios["bull"].overrides["tax_rate"] == pytest.approx(tuple(x + 0.04 for x in ten))
    # Bear inherits the rate but not the five-year length, so it gets a ten-year path.
    assert out.scenarios["bear"].overrides["tax_rate"] == pytest.approx(ten)

    moved = vc.run(out)
    was = dict(base.scenarios.select("scenario", "value").iter_rows())
    now = dict(moved.scenarios.select("scenario", "value").iter_rows())
    assert set(now) == {"bull", "base", "bear"}
    assert all(now[name] < was[name] for name in was)


def test_a_dated_rise_matches_the_stepped_path_on_the_base_horizon():
    config = _config()
    base = vc.run(config)
    start = live.valuation_date(config)
    assert start is not None
    effective = date(2029, 1, 1)
    path = live.step_up(
        live.file_path(config, "tax_rate", 5), 0.03, live.year_shares(start, effective, 5)
    )
    by_path = live.run_live(config, {"tax_rate": path})
    overrides = live.changes(config, base, {live.STEP_FIELD: (0.03, effective), "horizon": 5})
    assert overrides == ((live.STEP_FIELD, (0.03, "2029-01-01")),)
    by_step = live.run_live(config, overrides)
    assert by_step.projection.get_column("tax_rate").to_list() == pytest.approx(list(path))
    assert by_step.scenarios.get_column("value").to_list() == pytest.approx(
        by_path.scenarios.get_column("value").to_list()
    )
    # The date may be ISO text, as the hashable override carries it.
    assert live.apply(config, {live.STEP_FIELD: (0.03, "2029-01-01")}).dcf[
        "tax_rate"
    ] == pytest.approx(path)

    # A scenario on the base horizon that sets its own rate keeps its spread over the base.
    bull = config.scenarios["bull"]
    own = replace(
        config,
        scenarios={
            **config.scenarios,
            "bull": replace(bull, overrides={**bull.overrides, "tax_rate": 0.20}),
        },
    )
    stepped = live.apply(own, {live.STEP_FIELD: (0.03, effective)})
    assert stepped.scenarios["bull"].overrides["tax_rate"] == pytest.approx(
        tuple(x - 0.04 for x in path)
    )
    assert "tax_rate" not in stepped.scenarios["bear"].overrides  # still inherits the stepped base

    # With a new horizon the rise is laid over the live years.
    eight = live.apply(config, {"horizon": 8, live.STEP_FIELD: (0.03, effective)})
    assert eight.dcf["tax_rate"] == pytest.approx((*path, 0.27, 0.27, 0.27))


def test_a_dated_rise_of_zero_or_none_is_no_change_and_a_bad_one_is_refused():
    config = _config()
    base = vc.run(config)
    assert live.changes(config, base, {live.STEP_FIELD: (0.0, date(2029, 1, 1))}) == ()
    assert live.changes(config, base, {live.STEP_FIELD: None}) == ()
    for bad in (0.03, (0.03,), (0.03, "next year"), ("high", date(2029, 1, 1))):
        with pytest.raises(ValueError, match="tax_rate_step must be"):
            live.apply(config, {live.STEP_FIELD: bad})
    undated = replace(
        config,
        company=replace(config.company, as_of=""),
        market=replace(config.market, price_date=""),
    )
    with pytest.raises(ValueError, match="needs a dated file"):
        live.apply(undated, {live.STEP_FIELD: (0.03, date(2029, 1, 1))})
