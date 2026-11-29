"""Tests for the valuation models (markets_workbench.equity.valuation).

Every model is checked against a textbook or hand-computed example; the arithmetic is in
the comments so a reader can redo it on a calculator.
"""

from __future__ import annotations

import math
from dataclasses import replace

import polars as pl
import pytest

from markets_workbench.equity import valuation as v

# ------------------------------------------------------------------ 1. WACC


def test_wacc_textbook_unadjusted_beta():
    # r_e = 4% + 1.2 x 5% = 10%; r_d after tax = 6% x 0.75 = 4.5%
    # WACC = 0.6 x 10% + 0.4 x 4.5% = 7.8%
    out = v.wacc(
        risk_free=0.04,
        equity_risk_premium=0.05,
        beta=1.2,
        pretax_cost_of_debt=0.06,
        tax_rate=0.25,
        debt_weight=0.4,
        adjust_beta=False,
    )
    assert out.cost_of_equity == pytest.approx(0.10)
    assert out.after_tax_cost_of_debt == pytest.approx(0.045)
    assert out.equity_weight == pytest.approx(0.6)
    assert out.wacc == pytest.approx(0.078)


def test_wacc_blume_beta_and_size_premium():
    # Blume beta = 0.67 x 1.2 + 0.33 = 1.134; r_e = 4% + 1.134 x 5% + 1% = 10.67%
    # WACC = 0.7 x 10.67% + 0.3 x 4.5% = 8.819%
    out = v.wacc(
        risk_free=0.04,
        equity_risk_premium=0.05,
        beta=1.2,
        pretax_cost_of_debt=0.06,
        tax_rate=0.25,
        debt_weight=0.3,
        size_premium=0.01,
    )
    assert out.beta == pytest.approx(1.134)
    assert out.cost_of_equity == pytest.approx(0.1067)
    assert out.wacc == pytest.approx(0.08819)


def test_wacc_preferred_and_weight_validation():
    # 0.5 x 10% + 0.4 x 4.5% + 0.1 x 7% = 7.5%
    out = v.wacc(
        risk_free=0.04,
        equity_risk_premium=0.05,
        beta=1.2,
        pretax_cost_of_debt=0.06,
        tax_rate=0.25,
        debt_weight=0.4,
        preferred_weight=0.1,
        cost_of_preferred=0.07,
        adjust_beta=False,
    )
    assert out.wacc == pytest.approx(0.075)
    with pytest.raises(ValueError, match="weights"):
        v.wacc(
            risk_free=0.04,
            equity_risk_premium=0.05,
            beta=1.0,
            pretax_cost_of_debt=0.06,
            tax_rate=0.25,
            debt_weight=0.8,
            preferred_weight=0.3,
        )


# ------------------------------------------------------------------ 2. FCFF DCF


def _capex_case(**overrides) -> v.FcffInputs:
    """Revenue 1,000 growing 10% for 3 years, 20% EBIT margin, 25% tax, capex 8% and
    D&A 5% of revenue, NWC 10% of revenue, WACC 10%, g 3%, exit 10x, net debt 500,
    100 shares."""
    base = dict(
        revenue=1000.0,
        revenue_growth=0.10,
        ebit_margin=0.20,
        wacc=0.10,
        terminal_growth=0.03,
        tax_rate=0.25,
        horizon=3,
        capex_pct_revenue=0.08,
        da_pct_revenue=0.05,
        nwc_pct_revenue=0.10,
        exit_ev_ebitda=10.0,
        net_debt=500.0,
        shares=100.0,
    )
    base.update(overrides)
    return v.FcffInputs(**base)


def test_fcff_projection_by_hand():
    # Year 1: revenue 1,100; NOPAT 220 x 0.75 = 165; + D&A 55 - capex 88 - WCInv 10 = 122
    # Year 2: revenue 1,210; 181.5 + 60.5 - 96.8 - 11 = 134.2
    # Year 3: revenue 1,331; 199.65 + 66.55 - 106.48 - 12.1 = 147.62
    proj, out = v.fcff_dcf(_capex_case())
    assert proj.get_column("fcff").to_list() == pytest.approx([122.0, 134.2, 147.62])
    assert proj.get_column("ebitda").to_list() == pytest.approx([275.0, 302.5, 332.75])
    # FCFF grows at 10% = WACC, so each PV is 122 / 1.1 = 110.909
    assert proj.get_column("pv_fcff").to_list() == pytest.approx([110.909091] * 3)
    assert out.pv_explicit == pytest.approx(332.727273)


def test_fcff_gordon_terminal_value_and_equity_bridge():
    # Year 4 at g = 3% (sales-based build: WCInv on the year-4 revenue increase):
    # NOPAT_4 = 199.65 x 1.03 = 205.6395; net capex (106.48 - 66.55) x 1.03 = 41.1279;
    # WCInv = 10% x 3% x 1,331 = 3.993; FCFF_4 = 160.5186 (not FCFF_3 x 1.03 = 152.0486,
    # which keeps WCInv sized for 10% growth). TV_3 = 160.5186 / 0.07 = 2,293.122857
    # PV = 2,293.122857 / 1.331 = 1,722.857143; EV = 332.727273 + 1,722.857143
    # = 2,055.584416; equity = 1,555.584416; per share 15.555844
    _, out = v.fcff_dcf(_capex_case())
    assert out.terminal_nopat == pytest.approx(205.6395)
    assert out.terminal_reinvestment == pytest.approx(41.1279 + 3.993)
    assert out.terminal_fcff == pytest.approx(160.5186)
    assert out.terminal_value_gordon == pytest.approx(2293.122857)
    assert out.enterprise_value_gordon == pytest.approx(2055.584416)
    assert out.equity_value_gordon == pytest.approx(1555.584416)
    assert out.per_share_gordon == pytest.approx(15.555844)
    assert out.terminal_share_gordon == pytest.approx(1722.857143 / 2055.584416)
    assert out.unused_nol == 0.0


def test_fcff_exit_multiple_and_cross_checks():
    # Exit TV = 10 x 332.75 = 3,327.5; PV = 3,327.5 / 1.331 = 2,500; EV = 2,832.7273
    # Implied multiple = 2,293.122857 / 332.75 = 6.891429
    # Implied growth: FCFF_4 = A (1 + g) - B g with A = NOPAT_3 - net capex_3
    # = 199.65 - 39.93 = 159.72 and B = 10% x 1,331 = 133.1, so
    # g = (V W - A) / (V + A - B) = (332.75 - 159.72) / (3,327.5 + 159.72 - 133.1)
    _, out = v.fcff_dcf(_capex_case())
    assert out.terminal_value_exit == pytest.approx(3327.5)
    assert out.pv_terminal_exit == pytest.approx(2500.0)
    assert out.enterprise_value_exit == pytest.approx(2832.727273)
    assert out.per_share_exit == pytest.approx(23.327273)
    assert out.implied_exit_multiple == pytest.approx(6.891429)
    assert out.implied_terminal_growth == pytest.approx(173.03 / 3354.12)


@pytest.mark.parametrize("terminal_roic", [None, 0.15])
@pytest.mark.parametrize("mid_year", [False, True])
def test_fcff_implied_inputs_round_trip(terminal_roic, mid_year):
    """The implied multiple reproduces the Gordon EV; the implied growth the exit EV."""
    _, out = v.fcff_dcf(_capex_case(terminal_roic=terminal_roic, mid_year=mid_year))
    _, at_multiple = v.fcff_dcf(
        _capex_case(
            terminal_roic=terminal_roic, mid_year=mid_year, exit_ev_ebitda=out.implied_exit_multiple
        )
    )
    assert at_multiple.enterprise_value_exit == pytest.approx(out.enterprise_value_gordon)
    _, at_growth = v.fcff_dcf(
        _capex_case(
            terminal_roic=terminal_roic,
            mid_year=mid_year,
            terminal_growth=out.implied_terminal_growth,
        )
    )
    assert at_growth.enterprise_value_gordon == pytest.approx(out.enterprise_value_exit)


def test_fcff_sales_to_capital_with_terminal_roic_at_wacc():
    # Year 1: revenue 110, NOPAT 16.5, reinvestment 10 / 2 = 5, FCFF 11.5
    # Year 2: revenue 121, NOPAT 18.15, reinvestment 5.5, FCFF 12.65
    # ROIC = WACC: TV = NOPAT_3 / WACC = 18.15 x 1.03 / 0.10 = 186.945
    inputs = v.FcffInputs(
        revenue=100.0,
        revenue_growth=0.10,
        ebit_margin=0.20,
        wacc=0.10,
        terminal_growth=0.03,
        tax_rate=0.25,
        horizon=2,
        sales_to_capital=2.0,
        terminal_roic=0.10,
    )
    proj, out = v.fcff_dcf(inputs)
    assert proj.get_column("fcff").to_list() == pytest.approx([11.5, 12.65])
    assert out.terminal_value_gordon == pytest.approx(186.945)
    assert out.enterprise_value_gordon == pytest.approx(11.5 / 1.1 + 12.65 / 1.21 + 186.945 / 1.21)
    # no D&A: no EBITDA, so no multiple cross-check and no per-share value without shares
    assert out.terminal_ebitda is None and out.implied_exit_multiple is None
    assert out.per_share_gordon is None


def test_fcff_implied_growth_when_terminal_roic_equals_wacc():
    # ROIC = WACC: Gordon value = NOPAT_3 (1 + g) / W, so g = V W / NOPAT_3 - 1
    # Exit 6 x 332.75 = 1,996.5; NOPAT_3 = 199.65; g = 199.65 / 199.65 - 1 = 0
    inputs = _capex_case(terminal_roic=0.10, exit_ev_ebitda=6.0)
    _, out = v.fcff_dcf(inputs)
    assert out.implied_terminal_growth == pytest.approx(0.0, abs=1e-12)
    _, at_growth = v.fcff_dcf(replace(inputs, terminal_growth=out.implied_terminal_growth))
    assert at_growth.enterprise_value_gordon == pytest.approx(out.enterprise_value_exit)
    # ROIC below WACC: value is hump-shaped in g, so no unique implied growth
    _, below = v.fcff_dcf(replace(inputs, terminal_roic=0.08))
    assert below.implied_terminal_growth is None


def test_fcff_mid_year_moves_cash_flows_half_a_year():
    _, end = v.fcff_dcf(_capex_case())
    proj, mid = v.fcff_dcf(_capex_case(mid_year=True))
    assert proj.get_column("discount_period").to_list() == [0.5, 1.5, 2.5]
    # every Gordon-method cash flow arrives half a year earlier
    assert mid.enterprise_value_gordon == pytest.approx(end.enterprise_value_gordon * 1.1**0.5)
    # the exit value is a year-3 transaction price, so its PV does not move
    assert mid.pv_terminal_exit == pytest.approx(end.pv_terminal_exit)
    assert mid.pv_explicit == pytest.approx(end.pv_explicit * 1.1**0.5)


@pytest.mark.parametrize("growth", [0.10, 0.12])
def test_fcff_growth_at_or_above_wacc_raises(growth):
    with pytest.raises(ValueError, match="terminal_growth"):
        _capex_case(terminal_growth=growth)


def test_fcff_negative_terminal_fcff():
    # Capex of 30% of revenue swamps a 10% margin: FCFF is negative every year
    _, out = v.fcff_dcf(_capex_case(ebit_margin=0.10, capex_pct_revenue=0.30))
    assert out.terminal_fcff < 0
    assert out.terminal_value_gordon < 0
    assert out.implied_exit_multiple is None  # a negative multiple is not meaningful
    assert out.implied_terminal_growth is None
    assert out.terminal_value_exit == pytest.approx(10 * 0.15 * 1331)  # EBITDA still positive


def test_fcff_zero_debt_and_full_bridge():
    _, base = v.fcff_dcf(_capex_case(net_debt=0.0))
    assert base.equity_value_gordon == pytest.approx(base.enterprise_value_gordon)
    _, bridged = v.fcff_dcf(
        _capex_case(
            net_debt=-100.0,  # net cash
            minority_interest=40.0,
            preferred_stock=10.0,
            non_operating_assets=25.0,
        )
    )
    # equity = EV + 100 - 40 - 10 + 25
    assert bridged.equity_value_gordon == pytest.approx(base.enterprise_value_gordon + 75.0)


def test_fcff_per_year_paths_and_validation():
    inputs = _capex_case(horizon=None, revenue_growth=[0.10, 0.10, 0.10])
    assert inputs.horizon == 3
    assert inputs.revenue_growth == (0.10, 0.10, 0.10)  # stored as a tuple
    assert v.fcff_dcf(inputs)[1].enterprise_value_gordon == pytest.approx(2055.584416)
    with pytest.raises(ValueError, match="differ in length"):
        _capex_case(horizon=None, revenue_growth=(0.1, 0.1), ebit_margin=(0.2, 0.2, 0.2))
    with pytest.raises(ValueError, match="horizon is 3"):
        _capex_case(revenue_growth=(0.1, 0.1))
    with pytest.raises(ValueError, match="exactly one"):
        _capex_case(sales_to_capital=2.0)
    with pytest.raises(ValueError, match="da_pct_revenue"):
        v.FcffInputs(
            revenue=100.0,
            revenue_growth=0.05,
            ebit_margin=0.2,
            wacc=0.1,
            terminal_growth=0.02,
            horizon=3,
            sales_to_capital=2.0,
            exit_ev_ebitda=8.0,
        )


@pytest.mark.parametrize("growth", [-1.0, -1.5, (0.10, -1.0, 0.10)])
def test_fcff_revenue_growth_at_or_below_minus_one_raises(growth):
    # growth of -100% takes revenue to zero, where every margin-based line is meaningless
    with pytest.raises(ValueError, match="revenue_growth must exceed -100%"):
        _capex_case(revenue_growth=growth)


def _s2c_case(**overrides) -> v.FcffInputs:
    """Revenue 100, 20% EBIT margin, 25% tax, sales to capital 2, WACC 10%, g 3%."""
    base = dict(
        revenue=100.0,
        revenue_growth=0.10,
        ebit_margin=0.20,
        wacc=0.10,
        terminal_growth=0.03,
        tax_rate=0.25,
        horizon=2,
        sales_to_capital=2.0,
    )
    base.update(overrides)
    return v.FcffInputs(**base)


def test_fcff_sales_to_capital_terminal_reinvestment_is_g_revenue_over_s2c():
    # Damodaran's stable-growth reinvestment: year 3 revenue grows 3% on 121, so it needs
    # 0.03 x 121 / 2 = 1.815 of capital, not year 2's (121 - 110) / 2 = 5.5 grown at 3%.
    # NOPAT_3 = 24.2 x 1.03 x 0.75 = 18.6945; FCFF_3 = 18.6945 - 1.815 = 16.8795
    # (the old FCFF_2 x 1.03 was 12.65 x 1.03 = 13.0295). TV = 16.8795 / 0.07.
    # Reinvestment / NOPAT_3 = 0.0971 = g / RONIC with RONIC = 0.2 x 0.75 x 2 x 1.03 = 30.9%.
    _, out = v.fcff_dcf(_s2c_case())
    assert out.terminal_nopat == pytest.approx(18.6945)
    assert out.terminal_reinvestment == pytest.approx(0.03 * 121 / 2.0)
    assert out.terminal_fcff == pytest.approx(16.8795)
    assert out.terminal_value_gordon == pytest.approx(16.8795 / 0.07)
    assert out.enterprise_value_gordon == pytest.approx(
        11.5 / 1.1 + 12.65 / 1.21 + 16.8795 / 0.07 / 1.21
    )
    assert out.terminal_reinvestment / out.terminal_nopat == pytest.approx(0.03 / 0.309)


def test_fcff_sales_to_capital_terminal_matches_textbook_form_when_year_n_grows_at_g():
    # Year 2 grows at the terminal 3%: revenue 113.3, FCFF_2 = 16.995 - 3.3 / 2 = 15.345,
    # and FCFF_2 x 1.03 = 15.80535 equals NOPAT_3 - 0.03 x 113.3 / 2 = 17.50485 - 1.6995.
    proj, out = v.fcff_dcf(_s2c_case(revenue_growth=(0.10, 0.03)))
    assert proj.get_column("fcff")[-1] == pytest.approx(15.345)
    assert out.terminal_fcff == pytest.approx(15.345 * 1.03)


def test_fcff_terminal_roic_takes_precedence_over_sales_to_capital():
    # NOPAT_3 x (1 - g / ROIC) = 18.6945 x (1 - 0.03 / 0.15)
    _, out = v.fcff_dcf(_s2c_case(terminal_roic=0.15))
    assert out.terminal_reinvestment == pytest.approx(18.6945 * 0.2)
    assert out.terminal_fcff == pytest.approx(18.6945 * 0.8)


def test_fcff_terminal_roic_on_a_loss_releases_no_capital():
    # -10% margin: NOPAT_3 = EBIT_3 = 121 x 1.03 x -0.10 = -12.463 (no refund). The
    # value-driver form reinvests g / ROIC of positive NOPAT only, so FCFF_3 = -12.463,
    # not -12.463 x (1 - 0.03 / 0.15) = -9.9704, a capital release every year.
    _, out = v.fcff_dcf(_s2c_case(ebit_margin=-0.10, terminal_roic=0.15))
    assert out.terminal_nopat == pytest.approx(-12.463)
    assert out.terminal_reinvestment == 0.0
    assert out.terminal_fcff == pytest.approx(-12.463)


def test_fcff_implied_growth_round_trips_in_sales_to_capital_mode():
    # FCFF_3 = A (1 + g) - B g, A = NOPAT_2 = 18.15, B = 121 / 2 = 60.5
    inputs = _s2c_case(da_pct_revenue=0.05, exit_ev_ebitda=10.0)
    _, out = v.fcff_dcf(inputs)
    tv_exit = 10.0 * 121 * 0.25
    assert out.implied_terminal_growth == pytest.approx(
        (tv_exit * 0.10 - 18.15) / (tv_exit + 18.15 - 60.5)
    )
    _, at_growth = v.fcff_dcf(replace(inputs, terminal_growth=out.implied_terminal_growth))
    assert at_growth.enterprise_value_gordon == pytest.approx(out.enterprise_value_exit)


def test_fcff_nol_used_up_in_year_three():
    # Flat revenue 100, margins -10%, 5%, 10%, 10%, opening NOL 5, tax 25%:
    # year 1 loses 10 (balance 15, no tax, no refund); year 2 earns 5, all shielded
    # (balance 10); year 3 earns 10, all shielded (balance 0); year 4 pays 2.5.
    # Terminal: EBIT 10 x 1.02 = 10.2 taxed in full, 7.65; reinvestment 0.02 x 100 / 2 = 1.
    inputs = _s2c_case(
        revenue_growth=0.0,
        ebit_margin=(-0.10, 0.05, 0.10, 0.10),
        horizon=4,
        terminal_growth=0.02,
        nol=5.0,
    )
    proj, out = v.fcff_dcf(inputs)
    assert proj.get_column("ebit").to_list() == pytest.approx([-10.0, 5.0, 10.0, 10.0])
    assert proj.get_column("nol_used").to_list() == pytest.approx([0.0, 5.0, 10.0, 0.0])
    assert proj.get_column("nol_balance").to_list() == pytest.approx([15.0, 10.0, 0.0, 0.0])
    assert proj.get_column("tax").to_list() == pytest.approx([0.0, 0.0, 0.0, 2.5])
    assert proj.get_column("nopat").to_list() == pytest.approx([-10.0, 5.0, 10.0, 7.5])
    assert proj.get_column("fcff").to_list() == pytest.approx([-10.0, 5.0, 10.0, 7.5])
    assert out.unused_nol == 0.0
    assert out.terminal_nopat == pytest.approx(7.65)
    assert out.terminal_fcff == pytest.approx(6.65)
    assert out.terminal_value_gordon == pytest.approx(6.65 / 0.08)


def test_fcff_nol_unused_at_the_horizon_is_reported_not_valued():
    # Margins -20%, -10%, 5% on flat revenue 100: the balance grows to 20 and 30, then 5 is
    # used, leaving 25. Losses earn no refund (NOPAT -20 and -10, not -15 and -7.5).
    # Terminal year: EBIT 5.1 taxed in full (1.275), not shielded by the 25 left over,
    # because the Gordon value would capitalize a one-time saving as a perpetuity.
    inputs = _s2c_case(
        revenue_growth=0.0, ebit_margin=(-0.20, -0.10, 0.05), horizon=3, terminal_growth=0.02
    )
    proj, out = v.fcff_dcf(inputs)
    assert proj.get_column("nopat").to_list() == pytest.approx([-20.0, -10.0, 5.0])
    assert proj.get_column("nol_balance").to_list() == pytest.approx([20.0, 30.0, 25.0])
    assert out.unused_nol == pytest.approx(25.0)
    assert out.terminal_nopat == pytest.approx(5.1 * 0.75)
    assert out.terminal_fcff == pytest.approx(5.1 * 0.75 - 1.0)


def test_fcff_losses_earn_no_refund_so_tax_rate_does_not_matter():
    # A 10% loss every year: NOPAT = EBIT in every year and in the terminal year, so a
    # statutory 21% gives the same value as 0%; a 0% rate is no longer the workaround.
    _, taxed = v.fcff_dcf(_capex_case(ebit_margin=-0.10, tax_rate=0.21))
    _, untaxed = v.fcff_dcf(_capex_case(ebit_margin=-0.10, tax_rate=0.0))
    assert taxed.per_share_gordon == pytest.approx(untaxed.per_share_gordon)
    assert taxed.terminal_nopat == pytest.approx(-133.1 * 1.03)  # EBIT_3 = -10% x 1,331
    assert taxed.unused_nol == pytest.approx(110.0 + 121.0 + 133.1)


def test_fcff_capex_mode_terminal_working_capital_follows_terminal_growth():
    # nwc 10% on the year-4 revenue increase at g: 0.10 x 0.03 x 1,331 = 3.993, against
    # 12.1 x 1.03 = 12.463 when year 3's 10% growth was carried into the perpetuity.
    _, with_nwc = v.fcff_dcf(_capex_case())
    _, without = v.fcff_dcf(_capex_case(nwc_pct_revenue=None))
    assert without.terminal_fcff - with_nwc.terminal_fcff == pytest.approx(3.993)


def test_fcff_negative_nol_raises():
    with pytest.raises(ValueError, match="nol"):
        _capex_case(nol=-1.0)


# ------------------------------------------------------------------ 3. Residual income


def test_residual_income_two_years_by_hand():
    # B0 = 10, ROE 15%, payout 40%, r = 10%
    # Year 1: E 1.5, D 0.6, B1 10.9, RI 1.5 - 1.0 = 0.5, PV 0.454545
    # Year 2: E 1.635, D 0.654, B2 11.881, RI 1.635 - 1.09 = 0.545, PV 0.450413
    # Value = 10 + 0.454545 + 0.450413 = 10.904959
    proj, out = v.residual_income(
        v.ResidualIncomeInputs(
            book_value=10.0, cost_of_equity=0.10, roe=0.15, payout_ratio=0.4, horizon=2
        )
    )
    assert proj.get_column("residual_income").to_list() == pytest.approx([0.5, 0.545])
    assert proj.get_column("ending_book").to_list() == pytest.approx([10.9, 11.881])
    assert out.pv_terminal == 0.0
    assert out.value == pytest.approx(10.904959)


def test_residual_income_persistence_matches_textbook_form():
    # omega = 0.6: tail = 0.545 x 0.6 / (1.1 - 0.6) / 1.21 = 0.540496; value 11.445455
    # Textbook form: 10 + 0.5 / 1.1 + 0.545 / ((1.1 - 0.6) x 1.1) = 11.445455
    _, out = v.residual_income(
        v.ResidualIncomeInputs(
            book_value=10.0,
            cost_of_equity=0.10,
            roe=0.15,
            payout_ratio=0.4,
            horizon=2,
            persistence=0.6,
        )
    )
    assert out.pv_terminal == pytest.approx(0.540496)
    assert out.value == pytest.approx(10 + 0.5 / 1.1 + 0.545 / (0.5 * 1.1))
    assert out.value_to_book == pytest.approx(1.1445455)
    # omega = 1: residual income held level forever, a perpetuity of 0.545 / 0.10 at year 2
    _, level = v.residual_income(
        v.ResidualIncomeInputs(
            book_value=10.0,
            cost_of_equity=0.10,
            roe=0.15,
            payout_ratio=0.4,
            horizon=2,
            persistence=1.0,
        )
    )
    assert level.pv_terminal == pytest.approx(0.545 / 0.10 / 1.21)


def test_residual_income_clean_surplus_from_earnings():
    earnings = (2.0, -1.0, 3.0)
    proj, _ = v.residual_income(
        v.ResidualIncomeInputs(
            book_value=20.0, cost_of_equity=0.09, earnings=earnings, payout_ratio=0.5
        )
    )
    # a loss year pays no dividend: D = 1.0, 0.0, 1.5
    assert proj.get_column("dividends").to_list() == pytest.approx([1.0, 0.0, 1.5])
    assert proj.item(-1, "ending_book") == pytest.approx(20 + sum(earnings) - 2.5)
    # ROE on beginning book: 2 / 20, -1 / 21, 3 / 20
    assert proj.get_column("roe").to_list() == pytest.approx([0.10, -1 / 21, 0.15])


def test_single_stage_residual_income_and_justified_pb():
    # P/B = (ROE - g) / (r - g) = (0.12 - 0.04) / (0.10 - 0.04) = 1.3333
    assert v.justified_pb(0.12, 0.10, 0.04) == pytest.approx(4 / 3)
    # V = B0 + (ROE - r) B0 / (r - g) = 10 + 0.05 x 10 / 0.04 = 22.5 = B0 x (0.09 / 0.04)
    value = v.residual_income_single_stage(
        book_value=10.0, roe=0.15, cost_of_equity=0.10, growth=0.06
    )
    assert value == pytest.approx(22.5)
    assert value == pytest.approx(10.0 * v.justified_pb(0.15, 0.10, 0.06))


def test_justified_pb_growth_at_or_above_r_raises():
    with pytest.raises(ValueError, match="below the discount rate"):
        v.justified_pb(0.15, 0.10, 0.10)
    with pytest.raises(ValueError, match="exactly one"):
        v.ResidualIncomeInputs(book_value=10.0, cost_of_equity=0.1, roe=0.1, earnings=(1.0,))


# ------------------------------------------------------------------ 4. DDM


def test_gordon_growth_textbook():
    # D1 = 2, r = 10%, g = 4%: 2 / 0.06 = 33.33
    assert v.gordon_growth_value(2.0, 0.10, 0.04) == pytest.approx(33.333333)
    frame, out = v.ddm(
        v.DdmInputs(last_dividend=2.0 / 1.04, required_return=0.10, terminal_growth=0.04)
    )
    assert out.model == "gordon"
    assert out.value == pytest.approx(33.333333)
    assert frame.is_empty()


def test_two_stage_ddm_by_hand():
    # D0 = 1, 10% for 3 years, then 5%; r = 12%
    # D = 1.10, 1.21, 1.331; TV_3 = 1.331 x 1.05 / 0.07 = 19.965
    # V = 1.1 / 1.12 + 1.21 / 1.12^2 + (1.331 + 19.965) / 1.12^3 = 17.1048
    proj, out = v.ddm(
        v.DdmInputs(
            last_dividend=1.0,
            required_return=0.12,
            terminal_growth=0.05,
            high_growth=0.10,
            high_years=3,
        )
    )
    assert proj.get_column("dividend").to_list() == pytest.approx([1.10, 1.21, 1.331])
    assert out.terminal_value == pytest.approx(19.965)
    assert out.value == pytest.approx(17.104820)
    assert out.value == pytest.approx(out.pv_dividends + out.pv_terminal)


def test_h_model():
    # V = D0 (1 + gL) / (r - gL) + D0 H (gS - gL) / (r - gL), H = 10 / 2 = 5
    #   = 1.05 / 0.05 + 5 x 0.10 / 0.05 = 21 + 10 = 31
    _, out = v.ddm(
        v.DdmInputs(
            last_dividend=1.0,
            required_return=0.10,
            terminal_growth=0.05,
            high_growth=0.15,
            high_years=10,
            h_model=True,
        )
    )
    assert out.model == "h_model"
    assert out.value == pytest.approx(31.0)
    assert out.growth_premium == pytest.approx(10.0)


def test_two_stage_with_equal_growth_is_gordon():
    _, two = v.ddm(
        v.DdmInputs(
            last_dividend=1.5,
            required_return=0.09,
            terminal_growth=0.03,
            high_growth=0.03,
            high_years=4,
        )
    )
    assert two.value == pytest.approx(1.5 * 1.03 / 0.06)


def test_ddm_growth_at_or_above_required_return_raises():
    with pytest.raises(ValueError):
        v.gordon_growth_value(2.0, 0.10, 0.10)
    with pytest.raises(ValueError, match="terminal_growth"):
        v.DdmInputs(last_dividend=1.0, required_return=0.08, terminal_growth=0.09)


# ------------------------------------------------------------------ 5. Peer multiples


def _peers() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "ticker": ["A", "B", "C", "D", "E"],
            "ev_ebitda": [8.0, 10.0, 12.0, 14.0, 30.0],
            "pe": [15.0, 20.0, -5.0, 25.0, None],
            "pb": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )


def test_peer_multiples_median_and_interquartile_range():
    out = v.peer_multiples(
        _peers(), ebitda=100.0, earnings=60.0, book_value=400.0, net_debt=200.0, shares=50.0
    )
    rows = {r["multiple"]: r for r in out.iter_rows(named=True)}
    # EV/EBITDA quartiles 10 / 12 / 14 -> EV 1,000 / 1,200 / 1,400 less net debt 200
    ev = rows["ev_ebitda"]
    assert (ev["peer_q1"], ev["peer_median"], ev["peer_q3"]) == pytest.approx((10, 12, 14))
    assert ev["per_share_mid"] == pytest.approx(20.0)
    assert (ev["per_share_low"], ev["per_share_high"]) == pytest.approx((16.0, 24.0))
    # P/E drops the negative and the null: 15, 20, 25 -> 17.5 / 20 / 22.5 x 60, no net debt
    pe = rows["pe"]
    assert pe["n_peers"] == 3
    assert (pe["per_share_low"], pe["per_share_mid"], pe["per_share_high"]) == pytest.approx(
        (21.0, 24.0, 27.0)
    )
    # P/B 2 / 3 / 4 x 400
    assert rows["pb"]["equity_value_mid"] == pytest.approx(1200.0)


def test_peer_multiples_missing_inputs_give_nulls():
    out = v.peer_multiples(_peers(), ebitda=-50.0, earnings=60.0)
    rows = {r["multiple"]: r for r in out.iter_rows(named=True)}
    assert out.get_column("multiple").to_list() == ["ev_ebitda", "ev_sales", "pe", "pb"]
    assert rows["ev_sales"]["n_peers"] == 0 and rows["ev_sales"]["peer_median"] is None
    assert rows["ev_ebitda"]["equity_value_mid"] is None  # negative EBITDA
    assert rows["pb"]["equity_value_mid"] is None  # no book value given
    assert rows["pe"]["equity_value_mid"] == pytest.approx(1200.0)
    assert rows["pe"]["per_share_mid"] is None  # no share count


def test_peer_multiples_drop_nan_and_infinite():
    # Polars sorts NaN above every number; only 8, 10 and 12 are usable (median 10)
    peers = pl.DataFrame({"ev_ebitda": [8.0, 10.0, float("nan"), float("inf"), 12.0]})
    row = v.peer_multiples(peers, ebitda=100.0).row(0, named=True)
    assert row["n_peers"] == 3
    assert (row["peer_q1"], row["peer_median"], row["peer_q3"]) == pytest.approx((9, 10, 11))


# ------------------------------------------------------------------ 6. Scenarios


def test_scenario_target_probability_weighted():
    # 0.25 x 150 + 0.5 x 120 + 0.25 x 80 = 117.5; upside 117.5 / 100 - 1 = 17.5%
    frame, out = v.scenario_target(
        {"bull": (150.0, 0.25), "base": (120.0, 0.50), "bear": (80.0, 0.25)},
        current_price=100.0,
    )
    assert out.target == pytest.approx(117.5)
    assert out.upside == pytest.approx(0.175)
    assert (out.low, out.high) == (80.0, 150.0)
    assert frame.get_column("upside").to_list() == pytest.approx([0.5, 0.2, -0.2])


def test_scenario_probabilities_must_sum_to_one():
    with pytest.raises(ValueError, match="sum to 1"):
        v.scenario_target({"bull": (150.0, 0.3), "base": (120.0, 0.5)}, current_price=100.0)
    with pytest.raises(ValueError, match="non-negative"):
        v.scenario_target({"bull": (150.0, 1.2), "bear": (80.0, -0.2)}, current_price=100.0)


def test_scenario_target_rejects_non_finite_inputs():
    # NaN fails every comparison, so unguarded it passes the sign and sum checks
    nan = float("nan")
    with pytest.raises(ValueError, match="finite"):
        v.scenario_target(
            {"bull": (150.0, nan), "base": (120.0, 0.5), "bear": (80.0, 0.5)},
            current_price=100.0,
        )
    with pytest.raises(ValueError, match="finite"):
        v.scenario_target({"base": (120.0, 1.0)}, current_price=nan)


# ------------------------------------------------------------------ 7. Sensitivity grid


def test_sensitivity_grid_marks_invalid_cells():
    inputs = v.DdmInputs(last_dividend=2.0 / 1.04, required_return=0.10, terminal_growth=0.04)
    grid = v.sensitivity_grid(
        inputs,
        model=lambda i: v.ddm(i)[1].value,
        rows=("required_return", [0.09, 0.10]),
        cols=("terminal_growth", [0.04, 0.10]),
        value_name="value",
    )
    assert grid.columns == ["required_return", "terminal_growth", "value", "solved"]
    cells = {(r, c): (val, ok) for r, c, val, ok in grid.rows()}
    assert cells[(0.10, 0.04)][0] == pytest.approx(33.333333)
    assert cells[(0.09, 0.04)][0] == pytest.approx(40.0)  # 2 / 0.05
    assert cells[(0.10, 0.10)] == (None, False)  # g = r
    assert cells[(0.09, 0.10)] == (None, False)  # g > r


def test_sensitivity_grid_wacc_by_terminal_growth():
    inputs = _capex_case()
    grid = v.sensitivity_grid(
        inputs,
        model=lambda i: v.fcff_dcf(i)[1].per_share_gordon,
        rows=("wacc", [0.09, 0.10]),
        cols=("terminal_growth", [0.02, 0.03]),
    )
    assert grid.height == 4 and grid.get_column("solved").all()
    base = grid.filter((pl.col("wacc") == 0.10) & (pl.col("terminal_growth") == 0.03))
    assert base.item(0, "per_share") == pytest.approx(15.555844)
    lower_wacc = grid.filter((pl.col("wacc") == 0.09) & (pl.col("terminal_growth") == 0.03))
    assert lower_wacc.item(0, "per_share") > base.item(0, "per_share")
    with pytest.raises(ValueError, match="unknown"):
        v.sensitivity_grid(inputs, model=lambda i: 0.0, rows=("beta", [1.0]), cols=("wacc", [0.1]))


def test_sensitivity_grid_non_finite_value_is_unsolved():
    inputs = v.DdmInputs(last_dividend=2.0 / 1.04, required_return=0.10, terminal_growth=0.04)

    def model(i: v.DdmInputs) -> float:
        if i.required_return == 0.09 and i.terminal_growth == 0.04:
            return float("nan")
        return v.ddm(i)[1].value

    grid = v.sensitivity_grid(
        inputs,
        model=model,
        rows=("required_return", [0.09, 0.10]),
        cols=("terminal_growth", [0.03, 0.04]),
        value_name="value",
    )
    cells = {(r, c): (val, ok) for r, c, val, ok in grid.rows()}
    assert cells[(0.09, 0.04)] == (None, False)  # NaN is recorded as unsolved, not solved
    assert cells[(0.10, 0.04)][0] == pytest.approx(33.333333)
    assert grid.get_column("solved").sum() == 3


@pytest.mark.parametrize("name", ["required_return", "terminal_growth", "solved"])
def test_sensitivity_grid_rejects_value_name_that_overwrites_a_column(name):
    inputs = v.DdmInputs(last_dividend=2.0, required_return=0.10, terminal_growth=0.04)
    with pytest.raises(ValueError, match="value_name"):
        v.sensitivity_grid(
            inputs,
            model=lambda i: v.ddm(i)[1].value,
            rows=("required_return", [0.10]),
            cols=("terminal_growth", [0.04]),
            value_name=name,
        )


# ------------------------------------------------------------------ 8. Beneish M-score

_PRIOR = v.BeneishYear(
    sales=1000.0,
    cogs=600.0,
    receivables=100.0,
    current_assets=400.0,
    ppe=500.0,
    depreciation=50.0,
    total_assets=1000.0,
    sga=150.0,
    current_liabilities=200.0,
    long_term_debt=300.0,
)


def test_beneish_synthetic_firm():
    current = v.BeneishYear(
        sales=1200.0,
        cogs=750.0,
        receivables=150.0,
        current_assets=450.0,
        ppe=550.0,
        depreciation=50.0,
        total_assets=1200.0,
        sga=168.0,
        current_liabilities=250.0,
        long_term_debt=350.0,
        income_continuing=100.0,
        cfo=40.0,
    )
    out = v.beneish_m_score(current, _PRIOR)
    assert out.dsri == pytest.approx(1.25)  # (150 / 1200) / (100 / 1000)
    assert out.gmi == pytest.approx(0.40 / 0.375)  # gross margin 40% -> 37.5%
    assert out.aqi == pytest.approx((1 - 1000 / 1200) / (1 - 900 / 1000))  # 1.6667
    assert out.sgi == pytest.approx(1.2)
    assert out.depi == pytest.approx((50 / 550) / (50 / 600))  # 1.0909
    assert out.sgai == pytest.approx(0.14 / 0.15)  # 0.9333
    assert out.lvgi == pytest.approx(1.0)  # (600 / 1200) / (500 / 1000)
    assert out.tata == pytest.approx(0.05)  # (100 - 40) / 1200
    # M = -4.84 + 1.15 + 0.5632 + 0.673333 + 1.0704 + 0.125455 - 0.160533 + 0.23395 - 0.327
    assert out.m_score == pytest.approx(-1.511195, abs=1e-6)
    assert out.flag is True and out.flag_conservative is True
    comps = out.components()
    assert comps.height == 8
    assert v.BENEISH_INTERCEPT + comps.get_column("contribution").sum() == pytest.approx(out.m_score)


def test_beneish_unchanged_firm_scores_below_both_cutoffs():
    # every index 1 and accruals 0: M = -4.84 + sum of the coefficients except TATA = -2.48
    current = replace(_PRIOR, income_continuing=80.0, cfo=80.0)
    out = v.beneish_m_score(current, _PRIOR)
    assert out.m_score == pytest.approx(-2.48)
    assert out.flag is False and out.flag_conservative is False
    assert out.probability == pytest.approx(0.5 * (1 + math.erf(-2.48 / math.sqrt(2))))


def test_beneish_undefined_index_gives_null_score():
    # no soft assets in the prior year (CA + PP&E = TA): AQI has a zero base
    prior = replace(_PRIOR, current_assets=500.0)
    out = v.beneish_m_score(replace(_PRIOR, income_continuing=1.0, cfo=1.0), prior)
    assert out.aqi is None and out.m_score is None and out.flag is None
    with pytest.raises(ValueError, match="cfo"):
        v.beneish_m_score(_PRIOR, _PRIOR)


def test_beneish_nan_input_gives_null_score_and_flags():
    # a NaN CFO leaves TATA unscorable: score and both flags are None, not NaN and False
    current = replace(_PRIOR, income_continuing=80.0, cfo=float("nan"))
    out = v.beneish_m_score(current, _PRIOR)
    assert out.tata is None
    assert out.dsri == pytest.approx(1.0)  # the other indices still compute
    assert out.m_score is None and out.probability is None
    assert out.flag is None and out.flag_conservative is None


def test_beneish_zero_change_as_one():
    # No soft assets in either year: AQI is 0 / 0, None by default, 1 (no change) on request
    hard = replace(_PRIOR, current_assets=500.0)
    current = replace(hard, income_continuing=80.0, cfo=80.0)
    assert v.beneish_m_score(current, hard).aqi is None
    out = v.beneish_m_score(current, hard, zero_change_as_one=True)
    assert out.aqi == 1.0
    assert out.m_score == pytest.approx(-2.48)  # every index 1, accruals 0
    # soft assets appear from nothing: a non-zero numerator over a zero base stays None
    grown = replace(current, total_assets=1100.0)
    assert v.beneish_m_score(grown, hard, zero_change_as_one=True).aqi is None


# ------------------------------------------------------------------ 9. Simple LBO


def test_lbo_five_x_in_five_x_out_half_debt():
    # EV 500 at 5 x 100, debt 250, equity 250; FCF 100 a year (no interest, tax, capex)
    # Debt 250 -> 150 -> 50 -> 0 (cash 50) -> cash 150 -> cash 250
    # Exit EV 500 + cash 250 = equity 750: MoM 3.0, IRR 3^(1/5) - 1 = 24.573%
    proj, out = v.simple_lbo(
        v.LboInputs(ebitda=100.0, entry_multiple=5.0, exit_multiple=5.0, debt_pct=0.5)
    )
    assert proj.get_column("ending_debt").to_list() == pytest.approx([150, 50, 0, 0, 0])
    assert proj.get_column("cash").to_list() == pytest.approx([0, 0, 50, 150, 250])
    assert out.entry_equity == pytest.approx(250.0)
    assert out.exit_equity == pytest.approx(750.0)
    assert out.multiple_of_money == pytest.approx(3.0)
    assert out.irr == pytest.approx(0.245731, abs=1e-6)


def test_lbo_two_years_by_hand():
    # Entry 8 x 100 = 800, debt 60% = 480, equity 320
    # Y1: EBITDA 110, D&A 22, EBIT 88, interest 38.4, tax 12.4, NI 37.2, capex 27.5,
    #     FCF 31.7, debt 448.3
    # Y2: EBITDA 121, D&A 24.2, EBIT 96.8, interest 35.864, tax 15.234, NI 45.702,
    #     capex 30.25, FCF 39.652, debt 408.648
    # Exit 8 x 121 = 968; equity 559.352; MoM 1.747975; IRR 1.747975^(1/2) - 1 = 32.211%
    proj, out = v.simple_lbo(
        v.LboInputs(
            ebitda=100.0,
            entry_multiple=8.0,
            exit_multiple=8.0,
            debt_pct=0.6,
            horizon=2,
            ebitda_growth=0.10,
            interest_rate=0.08,
            tax_rate=0.25,
            da_pct_ebitda=0.20,
            capex_pct_ebitda=0.25,
        )
    )
    assert proj.get_column("interest").to_list() == pytest.approx([38.4, 35.864])
    assert proj.get_column("fcf").to_list() == pytest.approx([31.7, 39.652])
    assert out.exit_debt == pytest.approx(408.648)
    assert out.exit_equity == pytest.approx(559.352)
    assert out.irr == pytest.approx(math.sqrt(559.352 / 320) - 1)


def test_lbo_zero_debt():
    # All-equity: EV 500, FCF 100 a year builds cash 500; exit equity 1,000, MoM 2
    _, out = v.simple_lbo(
        v.LboInputs(ebitda=100.0, entry_multiple=5.0, exit_multiple=5.0, debt_pct=0.0)
    )
    assert out.entry_debt == 0.0 and out.exit_debt == 0.0
    assert out.multiple_of_money == pytest.approx(2.0)
    assert out.irr == pytest.approx(2 ** (1 / 5) - 1)


def test_lbo_horizon_from_per_year_path():
    inputs = v.LboInputs(
        ebitda=100.0,
        entry_multiple=5.0,
        exit_multiple=5.0,
        debt_pct=0.5,
        horizon=None,
        ebitda_growth=[0.1, 0.1],
    )
    assert inputs.horizon == 2
    proj, out = v.simple_lbo(inputs)
    assert proj.height == 2
    assert out.exit_ev == pytest.approx(5 * 121.0)
    with pytest.raises(ValueError, match="horizon is 5"):
        v.LboInputs(
            ebitda=100.0, entry_multiple=5.0, exit_multiple=5.0, debt_pct=0.5, ebitda_growth=[0.1]
        )


def test_lbo_wiped_out_equity_floors_at_zero():
    # 90% debt at 20% interest: interest 180 exceeds EBITDA 100, so FCF is -80 a year and
    # debt grows; exit at 2x leaves EV far below debt
    proj, out = v.simple_lbo(
        v.LboInputs(
            ebitda=100.0,
            entry_multiple=10.0,
            exit_multiple=2.0,
            debt_pct=0.9,
            horizon=1,
            interest_rate=0.20,
        )
    )
    assert proj.item(0, "fcf") == pytest.approx(-80.0)
    assert out.exit_debt == pytest.approx(980.0)
    assert out.exit_equity == pytest.approx(200.0 - 980.0)
    assert out.multiple_of_money == 0.0
    assert out.irr == -1.0
