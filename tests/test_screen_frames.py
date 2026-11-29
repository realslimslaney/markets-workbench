"""Tests for screen.frames fiscal alignment and valuation snapshots (synthetic
FRAME_SCHEMA frames, no network)."""

from datetime import date, timedelta

import polars as pl
import pytest

from markets_workbench.screen.frames import (
    ANNUAL_TAGS,
    BALANCE_TAGS,
    FRAME_METRICS_SCHEMA,
    MARKET_CAP_CEILING,
    QUARTERLY_TAGS,
    SHARES_CEILING,
    SHARES_REASON_IMPLAUSIBLE,
    SNAPSHOT_SCHEMA,
    default_periods,
    derive_frame_metrics,
    frame_requests,
    frame_ttl,
    summarize_valuation_history,
    valuation_snapshots,
)
from markets_workbench.sec_edgar import FRAME_SCHEMA

#: The universe columns valuation_snapshots reads (the shape of screen.universe's frame,
#: written out so this file needs no universe module).
UNIVERSE_SCHEMA: dict[str, pl.DataType] = {
    name: pl.Utf8
    for name in ("ticker", "cik", "company_name", "sector", "industry", "theme")
    + ("alt_tickers", "source")
}

AS_OF = date(2026, 8, 21)
DEC = "0000000001"
SEP = "0000000002"
JAN = "0000000003"


def _obs(cik, tag, end, val, *, start=None, taxonomy="us-gaap", unit="USD", name="CO"):
    return {
        "cik": cik,
        "entity_name": name,
        "taxonomy": taxonomy,
        "tag": tag,
        "unit": unit,
        "frame": "CY",
        "start": start,
        "end": end,
        "val": float(val),
        "accn": "0000000000-26-000001",
    }


def _frame(records):
    return pl.DataFrame(records, schema=FRAME_SCHEMA)


def _annual(cik, tag, year_end: date, val, *, days=364):
    return _obs(cik, tag, year_end, val, start=year_end - timedelta(days=days))


def _quarter(cik, tag, end: date, val, *, days=90):
    return _obs(cik, tag, end, val, start=end - timedelta(days=days))


def _instant(cik, tag, end: date, val, *, taxonomy="us-gaap", unit="USD"):
    return _obs(cik, tag, end, val, taxonomy=taxonomy, unit=unit)


def _dec_fy_records():
    """Calendar-year filer, two current stubs, full cost/income/cash-flow coverage."""
    rev = "RevenueFromContractWithCustomerExcludingAssessedTax"
    q_ends = {
        date(2024, 3, 31): 80,
        date(2024, 6, 30): 85,
        date(2025, 3, 31): 90,
        date(2025, 6, 30): 95,
        date(2025, 9, 30): 100,
        date(2026, 3, 31): 110,
        date(2026, 6, 30): 120,
    }
    a_ends = {date(2023, 12, 31): 300, date(2024, 12, 31): 380, date(2025, 12, 31): 400}
    records = []
    for end, val in a_ends.items():
        records += [
            _annual(DEC, rev, end, val),
            _annual(DEC, "CostOfRevenue", end, val * 0.4),
            _annual(DEC, "NetIncomeLoss", end, val * 0.1),
        ]
    for end, val in q_ends.items():
        records += [
            _quarter(DEC, rev, end, val),
            _quarter(DEC, "CostOfRevenue", end, val * 0.4),
            _quarter(DEC, "NetIncomeLoss", end, val * 0.1),
        ]
    # Operating income is annual-only here: no quarters, so its TTM stays null.
    records.append(_annual(DEC, "OperatingIncomeLoss", date(2025, 12, 31), 80))
    for end, ocf, capex in (
        (date(2023, 12, 31), 50, 10),
        (date(2024, 12, 31), 60, 12),
        (date(2025, 12, 31), 70, 15),
    ):
        records += [
            _annual(DEC, "NetCashProvidedByUsedInOperatingActivities", end, ocf),
            _annual(DEC, "PaymentsToAcquirePropertyPlantAndEquipment", end, capex),
        ]
    fy = date(2025, 12, 31)
    records += [
        _annual(DEC, "ShareBasedCompensation", fy, 20),
        _annual(DEC, "ResearchAndDevelopmentExpense", fy, 40),
        _annual(DEC, "DepreciationAndAmortization", fy, 12),
        _annual(DEC, "PaymentsOfDividendsCommonStock", fy, 5),
        _annual(DEC, "PaymentsForRepurchaseOfCommonStock", fy, 9),
        # Balance sheet: the latest in-window instant wins.
        _instant(DEC, "CashAndCashEquivalentsAtCarryingValue", date(2025, 12, 31), 80),
        _instant(DEC, "CashAndCashEquivalentsAtCarryingValue", date(2026, 3, 31), 90),
        _instant(DEC, "CashAndCashEquivalentsAtCarryingValue", date(2026, 6, 30), 100),
        _instant(DEC, "ShortTermInvestments", date(2026, 6, 30), 50),
        _instant(DEC, "LongTermDebtNoncurrent", date(2026, 6, 30), 30),
        _instant(DEC, "LongTermDebtCurrent", date(2026, 6, 30), 5),
        # Shares: cover page dated after the quarter end, one year of history.
        _instant(
            DEC,
            "EntityCommonStockSharesOutstanding",
            date(2025, 7, 31),
            950,
            taxonomy="dei",
            unit="shares",
        ),
        _instant(
            DEC,
            "EntityCommonStockSharesOutstanding",
            date(2026, 1, 31),
            980,
            taxonomy="dei",
            unit="shares",
        ),
        _instant(
            DEC,
            "EntityCommonStockSharesOutstanding",
            date(2026, 7, 31),
            1000,
            taxonomy="dei",
            unit="shares",
        ),
        _instant(DEC, "CommonStockSharesOutstanding", date(2026, 6, 30), 990, unit="shares"),
    ]
    return records


def _sep_fy_records():
    """September fiscal year (AAPL-like): three current stubs against three prior stubs."""
    records = [
        _annual(SEP, "Revenues", date(2024, 9, 28), 380, days=363),
        _annual(SEP, "Revenues", date(2025, 9, 27), 400, days=363),
    ]
    for end, val in (
        (date(2024, 12, 28), 110),
        (date(2025, 3, 29), 90),
        (date(2025, 6, 28), 85),
        (date(2025, 12, 27), 120),
        (date(2026, 3, 28), 95),
        (date(2026, 6, 27), 90),
    ):
        records.append(_quarter(SEP, "Revenues", end, val))
    records += [
        _instant(SEP, "CashAndCashEquivalentsAtCarryingValue", date(2026, 6, 27), 100),
        _instant(
            SEP,
            "EntityCommonStockSharesOutstanding",
            date(2026, 7, 15),
            500,
            taxonomy="dei",
            unit="shares",
        ),
    ]
    return records


def _jan_fy_records():
    """January fiscal year (NVDA-like): two stubs; the prior-year Q3 sits outside the window."""
    records = [_annual(JAN, "Revenues", date(2026, 1, 25), 1000, days=363)]
    for end, val in (
        (date(2025, 4, 27), 200),
        (date(2025, 7, 27), 220),
        (date(2025, 10, 26), 250),
        (date(2026, 4, 26), 300),
        (date(2026, 7, 26), 320),
    ):
        records.append(_quarter(JAN, "Revenues", end, val))
    return records


def _row(metrics: pl.DataFrame, cik: str) -> dict:
    return metrics.filter(pl.col("cik") == cik).row(0, named=True)


def test_december_fiscal_year_full_alignment():
    metrics = derive_frame_metrics(_frame(_dec_fy_records()), as_of=AS_OF)
    assert metrics.columns == list(FRAME_METRICS_SCHEMA)
    row = _row(metrics, DEC)

    assert row["entity_name"] == "CO" and row["as_of"] == AS_OF
    assert row["fiscal_year_end"] == date(2025, 12, 31)
    assert row["latest_period_end"] == date(2026, 6, 30)
    assert row["latest_is_annual"] is False
    # TTM = FY + (Q1'26 + Q2'26) - (Q1'25 + Q2'25); prior TTM anchored on FY2024.
    assert row["revenue_ttm"] == pytest.approx(445.0)
    assert row["revenue_ttm_prior"] == pytest.approx(400.0)
    assert row["revenue_ttm_yoy"] == pytest.approx(445 / 400 - 1)
    assert row["revenue_q"] == 120.0 and row["revenue_q_prior"] == 95.0
    assert row["revenue_q_yoy"] == pytest.approx(120 / 95 - 1)
    assert (row["revenue_fy"], row["revenue_fy_prior"], row["revenue_fy_2"]) == (400.0, 380.0, 300.0)
    assert row["revenue_fy_yoy"] == pytest.approx(400 / 380 - 1)
    assert row["revenue_cagr_2y"] == pytest.approx((400 / 300) ** 0.5 - 1)
    # Gross profit from the revenue-minus-cost fallback, period by period.
    assert row["gross_profit_ttm"] == pytest.approx(267.0)
    assert row["gross_margin_ttm"] == pytest.approx(0.6)
    assert row["gross_profit_fy"] == pytest.approx(240.0)
    assert row["gross_profit_fy_yoy"] == pytest.approx(240 / 228 - 1)
    assert row["gross_margin_fy"] == pytest.approx(0.6)
    assert row["gross_margin_fy_prior"] == pytest.approx(0.6)
    # Annual-only operating income has no stubs to roll: null, never the stale FY.
    assert row["operating_income_ttm"] is None and row["operating_margin_ttm"] is None
    assert row["net_income_ttm"] == pytest.approx(44.5)
    assert row["net_margin_ttm"] == pytest.approx(0.1)
    # Cash-flow items at the fiscal year end; frames capex is a positive outflow.
    assert (row["ocf_fy"], row["capex_fy"], row["fcf_fy"]) == (70.0, 15.0, 55.0)
    assert row["fcf_margin_fy"] == pytest.approx(55 / 400)
    assert (row["fcf_fy_prior"], row["fcf_fy_2"]) == (48.0, 40.0)
    assert row["fcf_consistent"] is True
    assert row["sbc_fy"] == 20.0 and row["sbc_pct_revenue_fy"] == pytest.approx(0.05)
    assert row["rd_fy"] == 40.0 and row["rd_pct_revenue_fy"] == pytest.approx(0.10)
    assert row["da_fy"] == 12.0 and row["ebitda_fy"] == 92.0
    assert row["dividends_fy"] == 5.0 and row["buybacks_fy"] == 9.0
    # Balance sheet at the latest in-window instant; debt from components.
    assert row["cash"] == 100.0 and row["st_investments"] == 50.0
    assert row["total_debt"] == 35.0 and row["debt_source"] == "components"
    assert row["net_cash"] == 115.0 and row["balance_date"] == date(2026, 6, 30)
    # Shares: the July cover page beats the June balance-sheet count; prior a year back.
    assert row["shares"] == 1000.0 and row["shares_date"] == date(2026, 7, 31)
    assert row["shares_prior"] == 950.0
    assert row["dilution_yoy"] == pytest.approx(1000 / 950 - 1)


def test_debt_filed_only_as_a_current_portion_is_debt_not_zero():
    """A short-term borrower files DebtCurrent with no combined or noncurrent tag: that is
    its debt, and a valuation must see it (it is not 'none reported')."""
    cik = "0000000033"
    records = [
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _instant(cik, "CashAndCashEquivalentsAtCarryingValue", date(2026, 6, 30), 100.0),
        _instant(cik, "DebtCurrent", date(2026, 6, 30), 40.0),
        _instant(cik, "DebtCurrent", date(2025, 12, 31), 30.0),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["total_debt"] == 40.0 and row["debt_source"] == "current_only"
    assert row["net_cash"] == 60.0
    assert row["total_debt_fye"] == 30.0  # the fiscal-year figure takes it too


def test_september_and_january_fiscal_years_count_stubs_correctly():
    metrics = derive_frame_metrics(_frame(_sep_fy_records() + _jan_fy_records()), as_of=AS_OF)

    sep = _row(metrics, SEP)
    assert sep["fiscal_year_end"] == date(2025, 9, 27)
    assert sep["latest_period_end"] == date(2026, 6, 27)
    assert sep["revenue_ttm"] == pytest.approx(400 + (120 + 95 + 90) - (110 + 90 + 85))
    assert sep["revenue_fy_prior"] == 380.0
    assert sep["revenue_ttm_prior"] is None  # FY2024 has no stub quarters filed
    assert sep["revenue_q_yoy"] == pytest.approx(90 / 85 - 1)
    assert sep["cash"] == 100.0 and sep["debt_source"] == "none_reported"
    assert sep["total_debt"] == 0.0 and sep["net_cash"] == 100.0
    assert sep["shares"] == 500.0 and sep["dilution_yoy"] is None

    jan = _row(metrics, JAN)
    assert jan["fiscal_year_end"] == date(2026, 1, 25)
    assert jan["latest_period_end"] == date(2026, 7, 26)
    # Two current stubs vs the two prior stubs; the prior-year Q3 (Oct 2025) is excluded.
    assert jan["revenue_ttm"] == pytest.approx(1000 + (300 + 320) - (200 + 220))
    assert jan["revenue_q_yoy"] == pytest.approx(320 / 220 - 1)


def test_ttm_reason_explains_a_null_window():
    records = [
        _annual(DEC, "Revenues", date(2025, 12, 31), 400.0),
        _quarter(DEC, "Revenues", date(2026, 3, 31), 110.0),  # no prior-year Q1 filed
        _annual(DEC, "NetIncomeLoss", date(2025, 12, 31), 40.0),
        _quarter(DEC, "NetIncomeLoss", date(2026, 3, 31), 11.0),
        _quarter(DEC, "NetIncomeLoss", date(2025, 3, 31), 9.0),
    ]
    row = derive_frame_metrics(_frame(records), as_of=AS_OF).row(0, named=True)
    assert row["revenue_ttm"] is None
    assert row["net_income_ttm"] == pytest.approx(42.0)
    assert "revenue: stub quarters differ (1 current vs 0 prior)" in row["ttm_reason"]
    assert "net_income" not in row["ttm_reason"]
    assert "operating_income: fiscal year not filed" in row["ttm_reason"]

    none = derive_frame_metrics(_frame([_instant(DEC, "Assets", AS_OF, 1.0)]), as_of=AS_OF)
    assert none.item(0, "ttm_reason") == "no fiscal year filed"


def test_ten_k_latest_uses_fiscal_year_as_ttm():
    cik = "0000000004"
    records = [
        _annual(cik, "Revenues", date(2024, 12, 31), 380),
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2025, 3, 31), 90),
        _quarter(cik, "Revenues", date(2025, 6, 30), 95),
        _quarter(cik, "Revenues", date(2025, 9, 30), 100),
        # A quarter filed after as_of must not count.
        _quarter(cik, "Revenues", date(2026, 3, 31), 110),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=date(2026, 2, 15)), cik)

    assert row["latest_is_annual"] is True
    assert row["latest_period_end"] == date(2025, 12, 31)
    assert row["revenue_ttm"] == 400.0
    assert row["revenue_ttm_prior"] == 380.0
    assert row["revenue_ttm_yoy"] == pytest.approx(400 / 380 - 1)
    assert row["revenue_q"] is None and row["revenue_q_yoy"] is None


def test_a_discrete_prior_year_q4_is_not_a_stub():
    """Some issuers file a discrete Q4 (three months to the fiscal year end). It sits one
    year before the latest fiscal year end, outside the prior-year stubs, so TTM still
    reads FY + current stubs - the same stubs a year earlier."""
    cik = "0000000031"
    records = [
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2024, 12, 31), 95),  # discrete Q4 of FY2024
        _quarter(cik, "Revenues", date(2025, 3, 31), 90),
        _quarter(cik, "Revenues", date(2025, 6, 30), 100),
        _quarter(cik, "Revenues", date(2025, 12, 31), 105),  # discrete Q4 of FY2025
        _quarter(cik, "Revenues", date(2026, 3, 31), 110),
        _quarter(cik, "Revenues", date(2026, 6, 30), 120),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_ttm"] == pytest.approx(400 + 110 + 120 - 90 - 100)
    assert "revenue:" not in (row["ttm_reason"] or "")  # other items are simply not filed


def test_a_quarter_missing_from_both_years_leaves_ttm_null():
    """Q1 absent in both years: the Q2s pair a year apart, but summing them would assume
    Q1 did not change, so the window must hold every quarter since the fiscal year end."""
    cik = "0000000034"
    records = [
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2025, 6, 30), 100),
        _quarter(cik, "Revenues", date(2026, 6, 30), 120),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_ttm"] is None
    assert "revenue: stub quarters missing (1 of 2 since the fiscal year)" in row["ttm_reason"]


def test_stubs_of_equal_count_must_pair_a_year_apart():
    """Both current quarters are there, and the prior year has two quarters too, but its
    second ends in mid-May, six weeks from a year before June: refused, not summed."""
    cik = "0000000032"
    records = [
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2025, 3, 31), 90),
        _quarter(cik, "Revenues", date(2025, 5, 15), 95, days=75),  # not Q2 a year before
        _quarter(cik, "Revenues", date(2026, 3, 31), 110),
        _quarter(cik, "Revenues", date(2026, 6, 30), 120),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_ttm"] is None
    assert "revenue: stub quarters do not pair a year apart" in row["ttm_reason"]


def test_unbalanced_stubs_and_missing_anchor_yield_nulls():
    cik = "0000000005"
    records = [
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2025, 3, 31), 90),  # prior Q2 missing
        _quarter(cik, "Revenues", date(2026, 3, 31), 110),
        _quarter(cik, "Revenues", date(2026, 6, 30), 120),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_ttm"] is None
    assert row["revenue_fy"] == 400.0  # the fiscal year itself is still reported
    assert row["latest_period_end"] == date(2026, 6, 30)

    # Quarters only (no 10-K yet): no anchor, everything duration-based is null.
    only_quarters = [_quarter("0000000006", "Revenues", date(2026, 6, 30), 120)]
    row = _row(derive_frame_metrics(_frame(only_quarters), as_of=AS_OF), "0000000006")
    assert row["fiscal_year_end"] is None and row["revenue_ttm"] is None
    assert row["debt_source"] == "none_reported"

    empty = derive_frame_metrics(_frame([]), as_of=AS_OF)
    assert empty.is_empty() and empty.columns == list(FRAME_METRICS_SCHEMA)


def test_gross_profit_tag_preferred_over_fallback():
    cik = "0000000007"
    fy = date(2025, 12, 31)
    records = [
        _annual(cik, "Revenues", fy, 400),
        _annual(cik, "GrossProfit", fy, 250),
        _annual(cik, "CostOfGoodsAndServicesSold", fy, 160),  # would imply 240
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["gross_profit_fy"] == 250.0
    assert row["gross_margin_fy"] == pytest.approx(0.625)


def test_debt_precedence():
    at = date(2026, 6, 30)
    records = [
        _instant("0000000011", "LongTermDebt", at, 500),
        _instant("0000000011", "LongTermDebtNoncurrent", at, 999),
        _instant("0000000011", "CashAndCashEquivalentsAtCarryingValue", at, 100),
        _instant("0000000012", "LongTermDebtNoncurrent", at, 300),
        _instant("0000000012", "DebtCurrent", at, 40),
        _instant("0000000013", "LongTermDebtNoncurrent", at, 300),
        # Stale instant (before the 100-day window) must be ignored.
        _instant("0000000014", "LongTermDebtNoncurrent", date(2026, 3, 31), 300),
    ]
    metrics = derive_frame_metrics(_frame(records), as_of=AS_OF)
    by_cik = {row["cik"]: row for row in metrics.iter_rows(named=True)}

    assert by_cik["0000000011"]["total_debt"] == 500.0
    assert by_cik["0000000011"]["debt_source"] == "combined"
    assert by_cik["0000000011"]["net_cash"] == -400.0
    assert by_cik["0000000012"]["total_debt"] == 340.0
    assert by_cik["0000000012"]["debt_source"] == "components"
    assert by_cik["0000000013"]["total_debt"] == 300.0
    assert by_cik["0000000014"]["total_debt"] == 0.0
    assert by_cik["0000000014"]["debt_source"] == "none_reported"
    assert by_cik["0000000014"]["net_cash"] is None  # no cash reported either


def test_freshest_revenue_alias_has_precedence_and_older_alias_fills_gaps():
    # A real case: the contract-revenue tag carries 2024, Revenues carries 2025 on.
    cik = "0000000021"
    old = "RevenueFromContractWithCustomerExcludingAssessedTax"
    records = [
        _annual(cik, old, date(2023, 12, 31), 900),
        _annual(cik, old, date(2024, 12, 31), 950),
        _quarter(cik, old, date(2025, 3, 31), 200),
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _quarter(cik, "Revenues", date(2025, 3, 31), 210),  # both aliases: freshest wins
        _quarter(cik, "Revenues", date(2026, 3, 31), 110),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_fy"] == 400.0
    assert row["revenue_fy_prior"] == 950.0  # borrowed from the older alias
    assert row["revenue_fy_2"] == 900.0
    assert row["revenue_q_prior"] == 210.0  # the fresher alias's value for a shared period
    assert row["revenue_ttm"] == pytest.approx(400 + 110 - 210)


def test_revenue_falls_back_to_gross_profit_plus_cost():
    # CrowdStrike case: no revenue tag from the standard list at all.
    cik = "0000000022"
    records = [
        _annual(cik, "GrossProfit", date(2026, 1, 31), 360),
        _annual(cik, "CostOfGoodsAndServicesSold", date(2026, 1, 31), 120),
        _annual(cik, "GrossProfit", date(2025, 1, 31), 300),
        _annual(cik, "CostOfGoodsAndServicesSold", date(2025, 1, 31), 100),
        _quarter(cik, "GrossProfit", date(2026, 4, 30), 105),
        _quarter(cik, "CostOfGoodsAndServicesSold", date(2026, 4, 30), 35),
        _quarter(cik, "GrossProfit", date(2025, 4, 30), 80),
        _quarter(cik, "CostOfGoodsAndServicesSold", date(2025, 4, 30), 28),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_fy"] == 480.0
    assert row["revenue_ttm"] == pytest.approx(480 + 140 - 108)
    assert row["gross_margin_ttm"] == pytest.approx((360 + 105 - 80) / (480 + 140 - 108))


def test_shares_fall_back_to_diluted_weighted_average():
    # Meta case: per-class cover-page counts are dimensioned, so frames hold no instants.
    cik = "0000000023"
    records = [
        _quarter(
            cik,
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            date(2026, 6, 30),
            2_550,
            days=91,
        ),
        _quarter(
            cik,
            "WeightedAverageNumberOfDilutedSharesOutstanding",
            date(2025, 6, 30),
            2_600,
            days=91,
        ),
        _annual(cik, "WeightedAverageNumberOfDilutedSharesOutstanding", date(2025, 12, 31), 2_580),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["shares"] == 2_550.0 and row["shares_date"] == date(2026, 6, 30)
    assert row["shares_prior"] == 2_600.0
    assert row["dilution_yoy"] == pytest.approx(2_550 / 2_600 - 1)


def test_instants_reach_back_140_days_for_off_cycle_fiscal_years():
    # Nvidia case: latest balance date 117 days before an August 21 as-of date.
    cik = "0000000024"
    records = [
        _instant(cik, "CashAndCashEquivalentsAtCarryingValue", date(2026, 4, 26), 13_237),
        _instant(cik, "LongTermDebtNoncurrent", date(2026, 4, 26), 8_000),
        _instant(
            cik,
            "EntityCommonStockSharesOutstanding",
            date(2026, 2, 20),
            24_300,
            taxonomy="dei",
            unit="shares",
        ),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["cash"] == 13_237.0 and row["balance_date"] == date(2026, 4, 26)
    assert row["net_cash"] == 13_237.0 - 8_000.0
    assert row["shares"] == 24_300.0  # 182 days back, inside the 200-day share window


def test_non_positive_bases_yield_nulls():
    cik = "0000000022"
    records = [
        _annual(cik, "Revenues", date(2023, 12, 31), 0),
        _annual(cik, "Revenues", date(2024, 12, 31), -50),
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
        _annual(cik, "NetIncomeLoss", date(2025, 12, 31), -30),
        _annual(cik, "NetCashProvidedByUsedInOperatingActivities", date(2025, 12, 31), 10),
        _annual(cik, "PaymentsToAcquirePropertyPlantAndEquipment", date(2025, 12, 31), 25),
        _annual(cik, "NetCashProvidedByUsedInOperatingActivities", date(2024, 12, 31), 10),
        _annual(cik, "PaymentsToAcquirePropertyPlantAndEquipment", date(2024, 12, 31), 5),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["revenue_fy_yoy"] is None and row["revenue_cagr_2y"] is None
    assert row["net_margin_ttm"] == pytest.approx(-30 / 400)  # losses are information
    assert row["fcf_fy"] == -15.0 and row["fcf_margin_fy"] == pytest.approx(-15 / 400)
    assert row["fcf_consistent"] is None  # only two fiscal years of cash flow


def test_fcf_consistent_false_on_a_negative_year():
    cik = "0000000023"
    records = [
        _annual(cik, "Revenues", date(2023, 12, 31), 300),
        _annual(cik, "Revenues", date(2024, 12, 31), 380),
        _annual(cik, "Revenues", date(2025, 12, 31), 400),
    ]
    for end, ocf, capex in (
        (date(2023, 12, 31), 50, 10),
        (date(2024, 12, 31), 8, 12),
        (date(2025, 12, 31), 70, 15),
    ):
        records += [
            _annual(cik, "NetCashProvidedByUsedInOperatingActivities", end, ocf),
            _annual(cik, "PaymentsToAcquirePropertyPlantAndEquipment", end, capex),
        ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["fcf_consistent"] is False and row["fcf_fy_prior"] == -4.0


def test_shares_window_prefers_larger_count_and_ignores_far_future():
    cik = "0000000031"
    records = [
        _instant(cik, "CommonStockSharesOutstanding", date(2026, 6, 30), 700, unit="shares"),
        _instant(
            cik,
            "EntityCommonStockSharesOutstanding",
            date(2026, 6, 30),
            720,
            taxonomy="dei",
            unit="shares",
        ),
        # Beyond as_of + 75 days: not yet knowable at as_of.
        _instant(
            cik,
            "EntityCommonStockSharesOutstanding",
            date(2026, 12, 31),
            900,
            taxonomy="dei",
            unit="shares",
        ),
        # A year earlier, within the 45-day tolerance.
        _instant(cik, "CommonStockSharesOutstanding", date(2025, 7, 20), 800, unit="shares"),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), cik)
    assert row["shares"] == 720.0 and row["shares_date"] == date(2026, 6, 30)
    assert row["shares_prior"] == 800.0
    assert row["dilution_yoy"] == pytest.approx(720 / 800 - 1)
    assert row["shares_filed"] == 720.0 and row["shares_reason"] is None


def test_implausible_share_count_is_set_aside():
    # Akari case: an ADR whose balance sheet counts 140 billion ordinary shares.
    adr, normal = "0000000041", "0000000042"
    records = [
        _instant(adr, "CommonStockSharesOutstanding", date(2026, 6, 30), 140e9, unit="shares"),
        _instant(adr, "CommonStockSharesOutstanding", date(2025, 6, 30), 65e9, unit="shares"),
        _instant(normal, "CommonStockSharesOutstanding", date(2026, 6, 30), 24e9, unit="shares"),
    ]
    metrics = derive_frame_metrics(_frame(records), as_of=AS_OF)
    row = _row(metrics, adr)
    assert row["shares"] is None
    assert row["shares_filed"] == 140e9 and row["shares_date"] == date(2026, 6, 30)
    assert row["shares_reason"] == SHARES_REASON_IMPLAUSIBLE
    # both filed counts are in the same units, so dilution is still measured
    assert row["shares_prior"] == 65e9
    assert row["dilution_yoy"] == pytest.approx(140 / 65 - 1)
    kept = _row(metrics, normal)
    assert kept["shares"] == kept["shares_filed"] == 24e9  # under SHARES_CEILING
    assert kept["shares_reason"] is None
    assert SHARES_CEILING == 50e9


def test_valuation_snapshot_nulls_market_cap_above_the_ceiling():
    cik = "0000000043"
    records = [
        _instant(cik, "CommonStockSharesOutstanding", date(2026, 6, 30), 4e9, unit="shares"),
    ]
    universe = _universe().with_columns(pl.lit(cik).alias("cik")).head(1)
    closes = pl.DataFrame({"ticker": ["AAA"], "snapshot": [AS_OF], "close": [5_000.0]})
    snaps = valuation_snapshots(_frame(records), closes, universe, [AS_OF])
    row = snaps.row(0, named=True)
    assert row["shares"] == 4e9 and row["price"] == 5_000.0
    assert 4e9 * 5_000 > MARKET_CAP_CEILING and row["market_cap"] is None


def _universe():
    return pl.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "cik": [DEC, SEP],
            "company_name": ["A Co", "B Co"],
            "sector": ["Technology", "Healthcare"],
            "industry": ["Semiconductors", "Biotech"],
            "theme": ["Technology", "Other"],
            "alt_tickers": [None, None],
            "source": ["test", "test"],
        },
        schema=UNIVERSE_SCHEMA,
    )


def _closes():
    return pl.DataFrame(
        {
            "ticker": ["AAA", "AAA", "BBB"],
            "snapshot": [date(2025, 12, 31), date(2026, 6, 30), date(2026, 6, 30)],
            "close": [10.0, 12.0, 20.0],
        }
    )


def test_valuation_snapshots_align_statements_to_each_date():
    obs = _frame(_dec_fy_records() + _sep_fy_records())
    snaps = valuation_snapshots(obs, _closes(), _universe(), [date(2025, 12, 31), date(2026, 6, 30)])

    assert snaps.columns == list(SNAPSHOT_SCHEMA)
    assert snaps.height == 4
    rows = {(r["ticker"], r["snapshot"]): r for r in snaps.iter_rows(named=True)}

    early = rows[("AAA", date(2025, 12, 31))]
    # At year end the 10-K is the latest period: TTM = FY, January cover-page shares.
    assert early["revenue_ttm"] == 400.0 and early["shares"] == 980.0
    assert early["market_cap"] == pytest.approx(9800.0)
    assert early["net_cash"] == 80.0 and early["ev"] == pytest.approx(9720.0)
    assert early["ev_sales"] == pytest.approx(9720 / 400)
    assert early["theme"] == "Technology" and early["sector"] == "Technology"

    late = rows[("AAA", date(2026, 6, 30))]
    assert late["revenue_ttm"] == pytest.approx(445.0) and late["shares"] == 1000.0
    assert late["market_cap"] == pytest.approx(12000.0)
    assert late["ev"] == pytest.approx(12000 - 115)
    assert late["ev_sales"] == pytest.approx((12000 - 115) / 445)
    assert late["pe"] == pytest.approx(12000 / 44.5)
    assert late["fcf_yield"] == pytest.approx(55 / 12000)

    bbb_late = rows[("BBB", date(2026, 6, 30))]
    assert bbb_late["revenue_ttm"] == pytest.approx(420.0)
    assert bbb_late["market_cap"] == pytest.approx(10000.0)
    assert bbb_late["ev_sales"] == pytest.approx(9900 / 420)
    assert bbb_late["pe"] is None and bbb_late["fcf_yield"] is None  # no earnings or FCF filed

    bbb_early = rows[("BBB", date(2025, 12, 31))]
    assert bbb_early["price"] is None and bbb_early["market_cap"] is None

    empty = valuation_snapshots(obs, _closes(), _universe(), [])
    assert empty.is_empty() and empty.columns == list(SNAPSHOT_SCHEMA)


def test_summarize_valuation_history_aggregates():
    obs = _frame(_dec_fy_records() + _sep_fy_records())
    snaps = valuation_snapshots(obs, _closes(), _universe(), [date(2025, 12, 31), date(2026, 6, 30)])

    history = summarize_valuation_history(snaps)
    assert history.columns == [
        "snapshot",
        "n",
        "ev_sales_median",
        "ev_sales_cap_weighted",
        "ev_sales_p25",
        "ev_sales_p75",
        "share_ev_sales_gt_10",
        "pe_median_positive",
        "share_pe_gt_40",
        "fcf_yield_median",
    ]
    early, late = history.row(0, named=True), history.row(1, named=True)
    assert early["n"] == 2 and early["ev_sales_median"] == pytest.approx(24.3)
    assert early["ev_sales_cap_weighted"] == pytest.approx(24.3)  # BBB has no EV yet
    assert early["share_ev_sales_gt_10"] == 1.0
    assert early["pe_median_positive"] == pytest.approx(9800 / 40)  # FY2025 net income
    aaa, bbb = (12000 - 115) / 445, 9900 / 420
    assert late["ev_sales_median"] == pytest.approx((aaa + bbb) / 2)
    assert late["ev_sales_cap_weighted"] == pytest.approx((12000 - 115 + 9900) / (445 + 420))
    assert late["share_pe_gt_40"] == 1.0  # AAA at ~270x is the only positive earner

    by_theme = summarize_valuation_history(snaps, by="theme")
    assert by_theme.columns[:3] == ["snapshot", "theme", "n"]
    assert by_theme.height == 4
    tech_late = by_theme.filter(
        (pl.col("theme") == "Technology") & (pl.col("snapshot") == date(2026, 6, 30))
    ).row(0, named=True)
    assert tech_late["ev_sales_median"] == pytest.approx(aaa)


def test_frame_requests_and_default_periods():
    periods = default_periods(date(2026, 8, 21))
    assert periods["quarters"][0] == "CY2023Q1" and periods["quarters"][-1] == "CY2026Q2"
    assert len(periods["quarters"]) == 14
    assert periods["years"] == ["CY2022", "CY2023", "CY2024", "CY2025", "CY2026"]
    assert periods["balance_instants"] == [
        "CY2023Q3I",
        "CY2023Q4I",
        "CY2024Q1I",
        "CY2024Q2I",
        "CY2024Q3I",
        "CY2024Q4I",
        "CY2025Q1I",
        "CY2025Q2I",
        "CY2025Q3I",
        "CY2025Q4I",
        "CY2026Q1I",
        "CY2026Q2I",
    ]
    assert periods["share_instants"] == periods["balance_instants"][-8:] + ["CY2026Q3I"]

    requests = frame_requests(**periods)
    assert len(QUARTERLY_TAGS) == 9 and len(ANNUAL_TAGS) == 26 and len(BALANCE_TAGS) == 17
    # quarterly USD + annual USD + diluted shares (quarters and years) + balance + share instants
    assert len(requests) == 14 * 9 + 5 * 26 + 19 * 1 + 12 * 17 + 9 * 2
    assert requests[0] == (
        "us-gaap",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "USD",
        "CY2023Q1",
    )
    assert ("dei", "EntityCommonStockSharesOutstanding", "shares", "CY2026Q3I") in requests
    assert len(set(requests)) == len(requests)

    # First calendar quarter: the last complete quarter is the prior year's Q4.
    winter = default_periods(date(2026, 2, 1))
    assert winter["quarters"][-1] == "CY2025Q4"
    assert winter["share_instants"][-1] == "CY2026Q1I"


def test_frame_ttl_by_period_age():
    today = date(2026, 8, 21)
    assert frame_ttl("CY2026Q2", today=today) == timedelta(days=1)
    assert frame_ttl("CY2026Q2I", today=today) == timedelta(days=1)
    assert frame_ttl("CY2025Q4I", today=today) == timedelta(days=30)
    assert frame_ttl("CY2025", today=today) == timedelta(days=30)
    assert frame_ttl("CY2026", today=today) == timedelta(days=1)  # still filling in


def test_fiscal_year_end_fundamentals_for_the_corporate_lens():
    fy, fy1, fy2 = date(2025, 12, 31), date(2024, 12, 31), date(2023, 12, 31)
    records = _dec_fy_records() + [
        _annual(
            DEC,
            "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
            fy,
            50,
        ),
        _annual(DEC, "IncomeTaxExpenseBenefit", fy, 10),
        _annual(DEC, "InterestExpenseNonoperating", fy, 3),
        _annual(DEC, "WeightedAverageNumberOfDilutedSharesOutstanding", fy, 1000),
        _annual(DEC, "WeightedAverageNumberOfDilutedSharesOutstanding", fy1, 1010),
        _instant(DEC, "Assets", fy, 900),
        _instant(DEC, "Assets", fy1, 800),
        _instant(DEC, "Assets", fy2 + timedelta(days=5), 700),  # within the 20-day tolerance
        _instant(DEC, "AssetsCurrent", fy, 300),
        _instant(DEC, "LiabilitiesCurrent", fy, 150),
        # Equity falls back to the NCI-inclusive tag when the parent tag is absent.
        _instant(
            DEC, "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest", fy, 500
        ),
        _instant(DEC, "LongTermDebt", fy, 120),
        _instant(DEC, "LongTermDebtNoncurrent", fy1, 100),
        _instant(DEC, "LongTermDebtCurrent", fy1, 10),
    ]
    row = _row(derive_frame_metrics(_frame(records), as_of=AS_OF), DEC)
    assert row["operating_income_fy"] == 80.0
    assert row["net_income_fy"] == pytest.approx(40.0)
    assert row["net_income_fy_prior"] == pytest.approx(38.0)
    assert row["ocf_fy_prior"] == 60.0
    assert (row["pretax_income_fy"], row["income_tax_fy"], row["interest_expense_fy"]) == (50, 10, 3)
    assert (row["diluted_shares_fy"], row["diluted_shares_fy_prior"]) == (1000, 1010)
    assert (row["assets_fye"], row["assets_fye1"], row["assets_fye2"]) == (900, 800, 700)
    assert row["assets_current_fye"] == 300 and row["liabilities_current_fye"] == 150
    assert row["assets_current_fye1"] is None
    assert row["equity_fye"] == 500
    assert row["cash_fye"] == 80.0  # the Dec-2025 cash instant
    assert row["total_debt_fye"] == 120.0  # combined tag
    assert row["total_debt_fye1"] == 110.0  # noncurrent plus current portion
    assert row["total_debt_fye2"] is None  # nothing reported: null, not zero
