"""Tests for equity.lenses against hand-computed values (synthetic frames, no network)."""

import polars as pl
import pytest

from markets_workbench.equity.lenses import PIOTROSKI_SIGNALS, capm_cost_of_equity, corporate_metrics


def test_capm_cost_of_equity():
    df = pl.DataFrame({"beta": [0.8, 1.2, None]})
    raw = df.with_columns(
        capm_cost_of_equity(risk_free=0.04, equity_risk_premium=0.05, adjust_beta=False)
    )
    assert raw.get_column("cost_of_equity").to_list()[:2] == pytest.approx([0.08, 0.10])
    assert raw.item(2, "cost_of_equity") is None
    # Blume: 0.67 x beta + 0.33 (0.866 and 1.134).
    blume = df.with_columns(capm_cost_of_equity(risk_free=0.04, equity_risk_premium=0.05))
    expected = [0.04 + 0.866 * 0.05, 0.04 + 1.134 * 0.05]
    assert blume.get_column("cost_of_equity").to_list()[:2] == pytest.approx(expected)


# ------------------------------------------------------------------ corporate lens


def _corporate(**overrides) -> pl.DataFrame:
    row = {
        "ticker": "CORP",
        "market_cap": 1000.0,
        "net_cash": -200.0,
        "ebitda_fy": 150.0,
        "revenue_ttm": 600.0,
        "net_income_ttm": 50.0,
        "fcf_fy": 60.0,
        "pretax_income_fy": 80.0,
        "income_tax_fy": 16.0,
        "operating_income_fy": 100.0,
        "equity_fye": 500.0,
        "equity_fye1": 450.0,
        "total_debt_fye": 300.0,
        "total_debt_fye1": 280.0,
        "cash_fye": 100.0,
        "cash_fye1": 130.0,
        "net_income_fy": 60.0,
        "net_income_fy_prior": 40.0,
        "revenue_fy": 580.0,
        "revenue_fy_prior": 500.0,
        "ocf_fy": 90.0,
        "assets_fye": 1000.0,
        "assets_fye1": 900.0,
        "assets_fye2": 800.0,
        "assets_current_fye": 400.0,
        "assets_current_fye1": 350.0,
        "liabilities_current_fye": 200.0,
        "liabilities_current_fye1": 200.0,
        "liabilities_fye": None,
        "retained_earnings_fye": 250.0,
        "diluted_shares_fy": 100.0,
        "diluted_shares_fy_prior": 102.0,
        "gross_margin_fy": 0.40,
        "gross_margin_fy_prior": 0.38,
    }
    row.update(overrides)
    schema = {k: (pl.Utf8 if k == "ticker" else pl.Float64) for k in row}
    return pl.DataFrame([row], schema=schema)


def test_corporate_valuation_and_returns_hand_computed():
    row = corporate_metrics(_corporate()).row(0, named=True)
    assert row["ev"] == pytest.approx(1200.0)
    assert row["ev_ebitda_fy"] == pytest.approx(8.0)
    assert row["ev_sales_ttm"] == pytest.approx(2.0)
    assert row["pe_ttm"] == pytest.approx(20.0)
    assert row["fcf_yield_fy"] == pytest.approx(0.06)
    assert row["net_debt_to_ebitda"] == pytest.approx(200 / 150)
    # NOPAT = 100 x (1 - 16/80); invested capital averages 700 and 600.
    assert row["nopat_tax_rate"] == pytest.approx(0.2)
    assert row["roic_fy"] == pytest.approx(80 / 650)
    assert row["fcf_conversion_fy"] == pytest.approx(1.0)
    assert row["accruals_ratio_fy"] == pytest.approx((60 - 90) / 950)
    product = row["net_margin_fy"] * row["asset_turnover_fy"] * row["equity_multiplier_fy"]
    assert row["roe_fy"] == pytest.approx(60 / 475) and product == pytest.approx(row["roe_fy"])
    # Five-step: NI 60 / EBT 80, EBT 80 / operating income 100, operating income 100 / 580.
    assert row["tax_burden_fy"] == pytest.approx(0.75)
    assert row["interest_burden_fy"] == pytest.approx(0.8)
    assert row["ebit_margin_fy"] == pytest.approx(100 / 580)
    margin = row["tax_burden_fy"] * row["interest_burden_fy"] * row["ebit_margin_fy"]
    assert margin == pytest.approx(row["net_margin_fy"])


def test_corporate_averages_never_cross_zero():
    # Both positive: equity averages 500 and 450, invested capital 700 and 600.
    both = corporate_metrics(_corporate()).row(0, named=True)
    assert both["roe_fy"] == pytest.approx(60 / 475)
    assert both["roic_fy"] == pytest.approx(80 / 650)
    # ABBV's shape: equity -500 a year earlier and 500 now. The average (0) would make ROE
    # explode; the ending balance is used for equity and for invested capital
    # (-500 + 280 - 130 = -350 a year earlier, 700 now).
    crossed = corporate_metrics(_corporate(equity_fye1=-500.0)).row(0, named=True)
    assert crossed["roe_fy"] == pytest.approx(60 / 500)
    assert crossed["roic_fy"] == pytest.approx(80 / 700)
    product = crossed["net_margin_fy"] * crossed["asset_turnover_fy"]
    assert product * crossed["equity_multiplier_fy"] == pytest.approx(crossed["roe_fy"])
    # Missing prior year: the ending balances (assets 1,000, equity 500).
    missing = corporate_metrics(
        _corporate(equity_fye1=None, assets_fye1=None, total_debt_fye1=None)
    ).row(0, named=True)
    assert missing["roe_fy"] == pytest.approx(60 / 500)
    assert missing["roic_fy"] == pytest.approx(80 / 700)
    assert missing["accruals_ratio_fy"] == pytest.approx((60 - 90) / 1000)
    # Negative ending equity: no ROE at all, rather than one over the average.
    negative = corporate_metrics(_corporate(equity_fye=-100.0)).row(0, named=True)
    assert negative["roe_fy"] is None


def test_piotroski_all_nine_and_altman_hand_computed():
    row = corporate_metrics(_corporate()).row(0, named=True)
    assert [row[c] for c in PIOTROSKI_SIGNALS] == [1] * 9
    assert row["piotroski_f"] == 9 and row["piotroski_signals"] == 9
    assert row["piotroski_f_scaled"] == pytest.approx(9.0)
    # Liabilities untagged: assets less equity = 500.
    z = 1.2 * 0.2 + 1.4 * 0.25 + 3.3 * 0.1 + 0.6 * 2.0 + 1.0 * 0.58
    assert row["altman_z"] == pytest.approx(z)
    z2 = 6.56 * 0.2 + 3.26 * 0.25 + 6.72 * 0.1 + 1.05 * (500 / 500)
    assert row["altman_z2"] == pytest.approx(z2)


def test_piotroski_needs_seven_signals_and_scores_failures():
    weak = corporate_metrics(
        _corporate(
            ocf_fy=50.0,  # below net income: accrual signal fails
            diluted_shares_fy=110.0,  # dilution
            gross_margin_fy_prior=None,  # margin signal not determinable
        )
    ).row(0, named=True)
    assert weak["f_accruals"] == 0 and weak["f_no_dilution"] == 0
    assert weak["f_margin_improving"] is None
    assert weak["piotroski_signals"] == 8 and weak["piotroski_f"] == 6
    assert weak["piotroski_f_scaled"] == pytest.approx(6 * 9 / 8)

    debt_free = corporate_metrics(_corporate(total_debt_fye=0.0, total_debt_fye1=0.0))
    assert debt_free.item(0, "f_leverage_falling") == 1

    sparse = corporate_metrics(
        _corporate(assets_fye2=None, assets_current_fye1=None, gross_margin_fy=None)
    ).row(0, named=True)
    # Lost: ROA change, turnover change, liquidity change, margin change -> 5 signals.
    assert sparse["piotroski_signals"] == 5 and sparse["piotroski_f"] is None


def test_corporate_guards_loss_makers_and_net_cash():
    row = corporate_metrics(
        _corporate(
            pretax_income_fy=-10.0,
            net_income_ttm=-5.0,
            net_cash=1500.0,  # EV negative: multiples are not meaningful
            liabilities_fye=0.0,
        )
    ).row(0, named=True)
    assert row["nopat_tax_rate"] == pytest.approx(0.21)
    assert row["pe_ttm"] is None
    assert row["ev"] is None and row["ev_ebitda_fy"] is None
    assert row["altman_z"] is None
