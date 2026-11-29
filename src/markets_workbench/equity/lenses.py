"""Lens metric formulas: the appropriate measures for each business model (pure Polars).

Insurers are not valued like industrial companies: free cash flow and EV/EBITDA say
little about a balance-sheet business, so the insurance lenses lean on book value, ROE
and the residual income view of price to book (justified P/B). Each function adds columns
to the frame it receives and returns it; a null or non-positive denominator yields null,
never zero. An average balance is the mean of the two fiscal year ends only when both are
positive, else the ending balance (:func:`_avg`), so a balance that crosses zero never
sits under a ratio.

The corporate lens reads ``screen.frames.derive_frame_metrics`` columns; the insurance
lenses read :func:`markets_workbench.equity.insurance.insurer_snapshot` columns. All three
need ``market_cap``, and the justified P/B needs a ``cost_of_equity`` column (see
:func:`capm_cost_of_equity`). Output names are shared where the concept is shared
(``pe_ttm``, ``roe_fy`` and the DuPont columns), so the workbench can line lenses up.
All rates are annual decimals.
"""

from __future__ import annotations

import polars as pl

from markets_workbench.calculations import (
    average_balance,
    dupont_five_step,
    dupont_three_step,
    safe_ratio as _ratio,
)

#: Smallest r - g the justified P/B accepts; nearer spreads make the multiple explode.
MIN_RG_SPREAD = 0.01


def _avg(current: pl.Expr, prior: pl.Expr) -> pl.Expr:
    """The two year-end balances averaged only when both are positive, else the ending one.

    Equity that crosses zero between year ends would otherwise put a near-zero average
    under ROE (ABBV's FY2025 ROE read 15,367 percent); a missing prior year gives the
    ending balance. Every average balance in the lenses goes through here.
    """
    return average_balance(current, prior, ending_fallback=True)


def _growth(current: pl.Expr, base: pl.Expr) -> pl.Expr:
    """current / base - 1 on a positive base."""
    return pl.when(base > 0).then(current / base - 1).otherwise(None)


def _sum_reported(*columns: str) -> pl.Expr:
    """Sum treating a missing component as zero, but null when every component is missing."""
    all_null = pl.all_horizontal([pl.col(c).is_null() for c in columns])
    total = pl.sum_horizontal([pl.col(c).fill_null(0.0) for c in columns])
    return pl.when(all_null).then(None).otherwise(total)


#: Blume (1971) weights: adjusted beta = 0.67 x raw beta + 0.33 x 1.0, the shrinkage toward
#: the market beta that most data vendors apply.
BLUME_RAW_WEIGHT = 0.67
BLUME_MARKET_WEIGHT = 0.33


def blume_adjusted_beta[B: (float, pl.Expr)](beta: B) -> B:
    """Blume-adjusted beta, 0.67 x raw beta + 0.33, for a float or a Polars expression."""
    return BLUME_RAW_WEIGHT * beta + BLUME_MARKET_WEIGHT


def capm_cost_of_equity(
    *,
    risk_free: float,
    equity_risk_premium: float,
    beta: str = "beta",
    adjust_beta: bool = True,
) -> pl.Expr:
    """CAPM required return r = rf + beta x ERP, as a ``cost_of_equity`` column.

    ``risk_free`` is the 10-year Treasury yield and ``equity_risk_premium`` the ERP from
    the valuation config, both annual decimals. With ``adjust_beta`` the raw regression beta
    is shrunk toward 1 with the Blume adjustment, 0.67 x beta + 0.33, as most data
    vendors report it.
    """
    b = pl.col(beta)
    if adjust_beta:
        b = blume_adjusted_beta(b)
    return (risk_free + b * equity_risk_premium).alias("cost_of_equity")


def dupont(df: pl.DataFrame) -> pl.DataFrame:
    """Three-step DuPont on fiscal-year GAAP figures with average balances.

    ``net_margin_fy`` x ``asset_turnover_fy`` x ``equity_multiplier_fy`` equals
    ``roe_fy`` (net income to common over average common equity) by construction.
    """
    return df.with_columns(
        *dupont_three_step(
            net_income=pl.col("net_income_common_fy"),
            revenue=pl.col("revenue_fy"),
            assets=_avg(pl.col("assets_fy"), pl.col("assets_fy_prior")),
            equity=_avg(pl.col("common_equity_fy"), pl.col("common_equity_fy_prior")),
            suffix="_fy",
        )
    )


def _common_valuation(df: pl.DataFrame) -> pl.DataFrame:
    """P/B, P/E, and capital return shared by both insurance lenses."""
    returned = _sum_reported("dividends_fy", "buybacks_fy")
    return df.with_columns(
        _ratio(pl.col("market_cap"), pl.col("common_equity_q")).alias("pb"),
        _ratio(pl.col("market_cap"), pl.col("net_income_common_ttm")).alias("pe_ttm"),
        _ratio(returned, pl.col("market_cap")).alias("capital_return_yield"),
    )


def life_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Life and annuity lens: book value ex-AOCI, ROE, justified P/B, capital, spread.

    All AOCI is stripped (including foreign currency translation, which some companies
    keep in their own "ex-AOCI" figures): unrealized gains and losses on the bond
    portfolio and, under LDTI, discount-rate remeasurement of reserves swing reported
    equity with interest rates rather than with earning power.

    - ``earnings_fy``: adjusted operating earnings to common when supplied (manual rows
      from the financial supplement), else GAAP net income to common;
      ``earnings_basis`` says which. GAAP net income at variable annuity writers carries
      market-risk-benefit remeasurement and investment gains.
    - ``pb_ex_aoci``: market cap / book value ex-AOCI at the latest balance sheet.
    - ``roe_ex_aoci_fy``: ``earnings_fy`` / average book value ex-AOCI. DuPont on this
      basis: ``earnings_margin_fy`` x ``asset_turnover_fy`` x
      ``equity_multiplier_ex_aoci_fy``.
    - ``bvps_ex_aoci_cagr_3y``: three-year CAGR of book value ex-AOCI per share, on period
      end shares when both endpoints have them, else diluted weighted shares for both.
    - ``payout_fy``: (dividends + buybacks) / ``earnings_fy``. Total payout matches the
      aggregate P/B; gross buybacks stand in for net buybacks.
    - ``sustainable_growth``: g = (1 - payout) x ROE ex-AOCI.
    - ``justified_pb``: (ROE - g) / (r - g), the residual income model's steady-state
      price to book, using trailing ROE on average book as a proxy for forward ROE on
      beginning book. Null unless r - g >= :data:`MIN_RG_SPREAD`. ``pb_to_justified``
      above 1 means the market pays more than ROE and cost of equity support.
    - ``financial_leverage``: (debt + preferred) / (debt + preferred + book value
      ex-AOCI), the rating-agency form, at the latest balance sheet.
    - ``nii_yield_fy``: net investment income / average invested assets.
    - ``premium_growth_fy``: FY premiums over the prior FY.
    """
    out = dupont(_common_valuation(df))
    if "operating_earnings_common_fy" in out.columns:
        operating = pl.col("operating_earnings_common_fy")
    else:
        operating = pl.lit(None, dtype=pl.Float64)
    earnings = pl.coalesce(operating, pl.col("net_income_common_fy"))
    basis = (
        pl.when(operating.is_not_null())
        .then(pl.lit("operating"))
        .when(pl.col("net_income_common_fy").is_not_null())
        .then(pl.lit("gaap"))
        .otherwise(None)
    )
    use_outstanding = (
        pl.col("shares_outstanding_fy").is_not_null() & pl.col("shares_outstanding_fy3").is_not_null()
    )
    shares_fy = (
        pl.when(use_outstanding)
        .then(pl.col("shares_outstanding_fy"))
        .otherwise(pl.col("diluted_shares_fy"))
    )
    shares_fy3 = (
        pl.when(use_outstanding)
        .then(pl.col("shares_outstanding_fy3"))
        .otherwise(pl.col("diluted_shares_fy3"))
    )
    bvps_fy = _ratio(pl.col("bv_ex_aoci_fy"), shares_fy)
    bvps_fy3 = _ratio(pl.col("bv_ex_aoci_fy3"), shares_fy3)
    avg_bv_ex = _avg(pl.col("bv_ex_aoci_fy"), pl.col("bv_ex_aoci_fy_prior"))
    avg_assets = _avg(pl.col("assets_fy"), pl.col("assets_fy_prior"))
    capital_debt = pl.col("debt_used_q") + pl.col("preferred_used_q").fill_null(0.0)
    out = out.with_columns(
        earnings.alias("earnings_fy"),
        basis.alias("earnings_basis"),
        _ratio(pl.col("market_cap"), pl.col("bv_ex_aoci_q")).alias("pb_ex_aoci"),
        _ratio(earnings, avg_bv_ex).alias("roe_ex_aoci_fy"),
        _ratio(earnings, pl.col("revenue_fy")).alias("earnings_margin_fy"),
        _ratio(avg_assets, avg_bv_ex).alias("equity_multiplier_ex_aoci_fy"),
        pl.when((bvps_fy > 0) & (bvps_fy3 > 0))
        .then((bvps_fy / bvps_fy3) ** (1 / 3) - 1)
        .otherwise(None)
        .alias("bvps_ex_aoci_cagr_3y"),
        _ratio(_sum_reported("dividends_fy", "buybacks_fy"), earnings).alias("payout_fy"),
        _ratio(capital_debt, capital_debt + pl.col("bv_ex_aoci_q")).alias("financial_leverage"),
        _ratio(
            pl.col("net_investment_income_fy"),
            _avg(pl.col("investments_fy"), pl.col("investments_fy_prior")),
        ).alias("nii_yield_fy"),
        _growth(pl.col("premiums_fy"), pl.col("premiums_fy_prior")).alias("premium_growth_fy"),
    )
    out = out.with_columns(
        ((1 - pl.col("payout_fy")) * pl.col("roe_ex_aoci_fy")).alias("sustainable_growth")
    )
    if "cost_of_equity" in out.columns:
        r, g, roe = pl.col("cost_of_equity"), pl.col("sustainable_growth"), pl.col("roe_ex_aoci_fy")
        justified = pl.when(r - g >= MIN_RG_SPREAD).then((roe - g) / (r - g)).otherwise(None)
        out = out.with_columns(
            pl.when(justified > 0).then(justified).otherwise(None).alias("justified_pb")
        )
        out = out.with_columns(
            _ratio(pl.col("pb_ex_aoci"), pl.col("justified_pb")).alias("pb_to_justified")
        )
    return out


def health_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Managed-care lens: medical loss ratio, cost discipline, margins, cash generation.

    - ``mlr_fy`` / ``mlr_ttm``: benefits (medical costs) / premiums, the investor
      definition (not the ACA regulatory MLR, which adjusts for quality spending and
      taxes). ``mlr_change`` is the FY change as a decimal; rising cost trend shows up
      here first.
    - ``sga_ratio_fy`` = SG&A / revenue and ``operating_margin_fy`` / ``_ttm``, on
      consolidated revenue: for diversified groups with pharmacy arms, pharmacy benefits and
      retail dominate these, not the health plan.
    - ``revenue_growth_fy``; ``fcf_fy`` = operating cash flow + capex (capex is negative;
      null when either is missing); ``fcf_yield``. One year of cash flow swings with the
      timing of CMS payments.
    - ``debt_to_capital``: debt / (debt + common equity), latest balance sheet.
    """
    out = dupont(_common_valuation(df))
    mlr_fy = _ratio(pl.col("benefits_fy"), pl.col("premiums_fy"))
    mlr_prior = _ratio(pl.col("benefits_fy_prior"), pl.col("premiums_fy_prior"))
    fcf = pl.col("ocf_fy") + pl.col("capex_fy")
    return out.with_columns(
        mlr_fy.alias("mlr_fy"),
        (mlr_fy - mlr_prior).alias("mlr_change"),
        _ratio(pl.col("benefits_ttm"), pl.col("premiums_ttm")).alias("mlr_ttm"),
        _ratio(pl.col("sga_fy"), pl.col("revenue_fy")).alias("sga_ratio_fy"),
        _ratio(pl.col("operating_income_fy"), pl.col("revenue_fy")).alias("operating_margin_fy"),
        _ratio(pl.col("operating_income_ttm"), pl.col("revenue_ttm")).alias("operating_margin_ttm"),
        _growth(pl.col("revenue_fy"), pl.col("revenue_fy_prior")).alias("revenue_growth_fy"),
        fcf.alias("fcf_fy"),
        _ratio(fcf, pl.col("market_cap")).alias("fcf_yield"),
        _ratio(pl.col("debt_used_q"), pl.col("debt_used_q") + pl.col("common_equity_q")).alias(
            "debt_to_capital"
        ),
    )


#: US federal statutory rate, used for NOPAT when the effective rate is not determinable.
STATUTORY_TAX_RATE = 0.21
_TAX_RATE_CAP = 0.35
#: Piotroski signals needed before an F-score is reported (of nine).
MIN_PIOTROSKI_SIGNALS = 7

PIOTROSKI_SIGNALS = [
    "f_roa_positive",
    "f_cfo_positive",
    "f_roa_improving",
    "f_accruals",
    "f_leverage_falling",
    "f_liquidity_improving",
    "f_no_dilution",
    "f_margin_improving",
    "f_turnover_improving",
]


def _signal(condition: pl.Expr, *inputs: pl.Expr) -> pl.Expr:
    """1 or 0 when every input is present, else null."""
    present = pl.all_horizontal([i.is_not_null() for i in inputs])
    return pl.when(present).then(condition.cast(pl.Int8)).otherwise(None)


def corporate_metrics(df: pl.DataFrame) -> pl.DataFrame:
    """Corporate lens: enterprise multiples, returns on capital, earnings quality, distress.

    Valuation
    - ``ev`` = market cap - net cash (cash and short-term investments less debt);
      preferred stock, noncontrolling interest and leases are not added.
      ``ev_ebitda_fy`` uses fiscal-year EBITDA (D&A is filed annually), so it can lag
      current EV by up to a year. ``ev_sales_ttm``, ``pe_ttm``, ``fcf_yield_fy``,
      ``net_debt_to_ebitda``.

    Returns (fiscal year, average balances)
    - ``roic_fy`` = NOPAT / average invested capital, NOPAT = operating income x (1 - t)
      with t the effective rate capped at 35 percent (21 percent statutory when pretax
      income is not positive), invested capital = equity + total debt - cash (cash
      only; short-term investments are not netted here).
    - DuPont: ``net_margin_fy`` x ``asset_turnover_fy`` x ``equity_multiplier_fy`` =
      ``roe_fy``, and the five-step split of the margin, ``tax_burden_fy`` x
      ``interest_burden_fy`` x ``ebit_margin_fy`` = ``net_margin_fy`` (EBIT is operating
      income; see :func:`markets_workbench.calculations.dupont_five_step`).

    Earnings quality and risk
    - ``fcf_conversion_fy`` = FCF / net income.
    - ``accruals_ratio_fy`` = (net income - operating cash flow) / average total assets,
      the cash-flow form of total accruals (Hribar and Collins 2002; Sloan 1996 used the
      balance-sheet form). High values flag earnings running ahead of cash.
    - ``piotroski_f``: the nine Piotroski (2000) signals, each in its own ``f_*`` column,
      with ROA and turnover on beginning-of-year assets. Null when fewer than seven are
      determinable; ``piotroski_signals`` is the count and ``piotroski_f_scaled`` puts a
      partial score on the nine-point scale for ranking. Leverage uses total debt to
      year-end assets (a company with no debt in either year passes); dilution uses
      diluted weighted shares.
    - ``altman_z``: the original public-manufacturer Z-score, 1.2 WC/TA + 1.4 RE/TA +
      3.3 EBIT/TA + 0.6 MVE/TL + 1.0 Sales/TA (distress below 1.81, safe above 2.99).
      ``altman_z2``: Z'' for non-manufacturers, 6.56 WC/TA + 3.26 RE/TA + 6.72 EBIT/TA +
      1.05 book equity/TL (distress below 1.1, safe above 2.6). EBIT is approximated by
      operating income and total liabilities by assets less equity when not tagged.
      Neither is meaningful for financial companies.
    """
    ev = pl.col("market_cap") - pl.col("net_cash")
    pretax, tax = pl.col("pretax_income_fy"), pl.col("income_tax_fy")
    tax_rate = (
        pl.when((pretax > 0) & tax.is_not_null())
        .then((tax / pretax).clip(0.0, _TAX_RATE_CAP))
        .otherwise(STATUTORY_TAX_RATE)
    )
    invested = pl.col("equity_fye") + pl.col("total_debt_fye") - pl.col("cash_fye")
    invested_prior = pl.col("equity_fye1") + pl.col("total_debt_fye1") - pl.col("cash_fye1")
    avg_assets = _avg(pl.col("assets_fye"), pl.col("assets_fye1"))
    avg_equity = _avg(pl.col("equity_fye"), pl.col("equity_fye1"))
    out = df.with_columns(
        pl.when(ev > 0).then(ev).otherwise(None).alias("ev"),
        _ratio(pl.col("market_cap"), pl.col("net_income_ttm")).alias("pe_ttm"),
        _ratio(pl.col("fcf_fy"), pl.col("market_cap")).alias("fcf_yield_fy"),
        _ratio(-pl.col("net_cash"), pl.col("ebitda_fy")).alias("net_debt_to_ebitda"),
        tax_rate.alias("nopat_tax_rate"),
        _ratio(pl.col("operating_income_fy") * (1 - tax_rate), _avg(invested, invested_prior)).alias(
            "roic_fy"
        ),
        *dupont_five_step(
            net_income=pl.col("net_income_fy"),
            pretax_income=pretax,
            ebit=pl.col("operating_income_fy"),
            revenue=pl.col("revenue_fy"),
            assets=avg_assets,
            equity=avg_equity,
            suffix="_fy",
        ),
        _ratio(pl.col("fcf_fy"), pl.col("net_income_fy")).alias("fcf_conversion_fy"),
        _ratio(pl.col("net_income_fy") - pl.col("ocf_fy"), avg_assets).alias("accruals_ratio_fy"),
    )
    out = out.with_columns(
        _ratio(pl.col("ev"), pl.col("ebitda_fy")).alias("ev_ebitda_fy"),
        _ratio(pl.col("ev"), pl.col("revenue_ttm")).alias("ev_sales_ttm"),
    )

    ni, ni_prior = pl.col("net_income_fy"), pl.col("net_income_fy_prior")
    cfo = pl.col("ocf_fy")
    ta, ta1, ta2 = pl.col("assets_fye"), pl.col("assets_fye1"), pl.col("assets_fye2")
    roa = _ratio(ni, ta1)
    roa_prior = _ratio(ni_prior, ta2)
    lev = _ratio(pl.col("total_debt_fye"), ta)
    lev_prior = _ratio(pl.col("total_debt_fye1"), ta1)
    cr = _ratio(pl.col("assets_current_fye"), pl.col("liabilities_current_fye"))
    cr_prior = _ratio(pl.col("assets_current_fye1"), pl.col("liabilities_current_fye1"))
    turn = _ratio(pl.col("revenue_fy"), ta1)
    turn_prior = _ratio(pl.col("revenue_fy_prior"), ta2)
    shares, shares_prior = pl.col("diluted_shares_fy"), pl.col("diluted_shares_fy_prior")
    gm, gm_prior = pl.col("gross_margin_fy"), pl.col("gross_margin_fy_prior")
    debt_free = (lev == 0) & (lev_prior == 0)
    out = out.with_columns(
        _signal(roa > 0, roa).alias("f_roa_positive"),
        _signal(cfo > 0, cfo).alias("f_cfo_positive"),
        _signal(roa > roa_prior, roa, roa_prior).alias("f_roa_improving"),
        _signal(cfo > ni, cfo, ni).alias("f_accruals"),
        _signal((lev < lev_prior) | debt_free, lev, lev_prior).alias("f_leverage_falling"),
        _signal(cr > cr_prior, cr, cr_prior).alias("f_liquidity_improving"),
        _signal(shares <= shares_prior, shares, shares_prior).alias("f_no_dilution"),
        _signal(gm > gm_prior, gm, gm_prior).alias("f_margin_improving"),
        _signal(turn > turn_prior, turn, turn_prior).alias("f_turnover_improving"),
    )
    available = pl.sum_horizontal([pl.col(c).is_not_null().cast(pl.Int8) for c in PIOTROSKI_SIGNALS])
    total = pl.sum_horizontal([pl.col(c).fill_null(0) for c in PIOTROSKI_SIGNALS])
    enough = available >= MIN_PIOTROSKI_SIGNALS
    out = out.with_columns(
        available.cast(pl.Int64).alias("piotroski_signals"),
        pl.when(enough).then(total.cast(pl.Int64)).otherwise(None).alias("piotroski_f"),
        pl.when(enough).then(total * 9.0 / available).otherwise(None).alias("piotroski_f_scaled"),
    )

    liabilities = pl.coalesce(pl.col("liabilities_fye"), ta - pl.col("equity_fye"))
    working_capital = pl.col("assets_current_fye") - pl.col("liabilities_current_fye")
    ebit = pl.col("operating_income_fy")
    retained = pl.col("retained_earnings_fye")
    valid = (ta > 0) & (liabilities > 0)
    z = (
        1.2 * working_capital / ta
        + 1.4 * retained / ta
        + 3.3 * ebit / ta
        + 0.6 * pl.col("market_cap") / liabilities
        + 1.0 * pl.col("revenue_fy") / ta
    )
    z2 = (
        6.56 * working_capital / ta
        + 3.26 * retained / ta
        + 6.72 * ebit / ta
        + 1.05 * pl.col("equity_fye") / liabilities
    )
    return out.with_columns(
        pl.when(valid).then(z).otherwise(None).alias("altman_z"),
        pl.when(valid).then(z2).otherwise(None).alias("altman_z2"),
    )
