"""Tests for the EDGAR statement history (markets_workbench.equity.history).

A synthetic frames file holds two companies. Alpha files five December fiscal years,
moves its revenue from the contract-revenue tag to Revenues (with a stale value under the
old tag in the overlap year), has its 2023 capex from a Financial Statement Data Sets fill
and files no depreciation at all. Beta has 52/53-week years and files debt only as
noncurrent plus current portions. Network-free.
"""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from markets_workbench.equity import history as h
from markets_workbench.sec_edgar import FRAME_SCHEMA

ALPHA, BETA = "0000000001", "0000000002"
OLD_REVENUE = "RevenueFromContractWithCustomerExcludingAssessedTax"
CAPEX = "PaymentsToAcquirePropertyPlantAndEquipment"
YEARS = [2021, 2022, 2023, 2024, 2025]


def _fact(
    cik: str,
    tag: str,
    end: date,
    val: float,
    *,
    days: int | None = 364,
    taxonomy: str = "us-gaap",
    unit: str = "USD",
) -> dict:
    """One frames row; ``days`` None is an instant, 364 a fiscal year, 90 a quarter."""
    return {
        "cik": cik,
        "entity_name": {ALPHA: "Alpha Corp", BETA: "Beta Inc"}[cik],
        "taxonomy": taxonomy,
        "tag": tag,
        "unit": unit,
        "frame": "FSDS" if taxonomy == "fsds" else f"CY{end.year}",
        "start": None if days is None else end - timedelta(days=days),
        "end": end,
        "val": val,
        "accn": "0000000000-00-000000",
    }


def _alpha() -> list[dict]:
    rows = []
    for i, year in enumerate(YEARS):
        end = date(year, 12, 31)
        rows += [
            _fact(ALPHA, "OperatingIncomeLoss", end, 10.0 + 2 * i),
            _fact(ALPHA, "NetIncomeLoss", end, 7.0 + i),
            _fact(ALPHA, "NetCashProvidedByUsedInOperatingActivities", end, 15.0 + i),
            _fact(ALPHA, "CashAndCashEquivalentsAtCarryingValue", end, 20.0 + 2 * i, days=None),
            _fact(ALPHA, "LongTermDebt", end, 50.0 - 2 * i, days=None),
            _fact(ALPHA, "StockholdersEquity", end, 60.0 + 4 * i, days=None),
            _fact(
                ALPHA,
                "WeightedAverageNumberOfDilutedSharesOutstanding",
                end,
                1000.0 - 10 * i,
                unit="shares",
            ),
        ]
        if year == 2023:
            rows.append(_fact(ALPHA, CAPEX, end, 7.0, taxonomy="fsds"))
        else:
            rows.append(_fact(ALPHA, CAPEX, end, 5.0 + i))
    # The revenue tag changed in 2023; the old tag's 2023 value is stale.
    rows += [
        _fact(ALPHA, OLD_REVENUE, date(2021, 12, 31), 100.0),
        _fact(ALPHA, OLD_REVENUE, date(2022, 12, 31), 110.0),
        _fact(ALPHA, OLD_REVENUE, date(2023, 12, 31), 999.0),
        _fact(ALPHA, "Revenues", date(2023, 12, 31), 121.0),
        _fact(ALPHA, "Revenues", date(2024, 12, 31), 133.1),
        _fact(ALPHA, "Revenues", date(2025, 12, 31), 146.41),
        # Quarters are not fiscal years, and a cover-page share count is not used.
        _fact(ALPHA, "Revenues", date(2026, 3, 31), 40.0, days=90),
        _fact(
            ALPHA,
            "EntityCommonStockSharesOutstanding",
            date(2026, 1, 31),
            950.0,
            days=None,
            taxonomy="dei",
            unit="shares",
        ),
    ]
    return rows


def _beta() -> list[dict]:
    rows = []
    ends = [date(2023, 12, 30), date(2024, 12, 28), date(2026, 1, 3)]
    for i, end in enumerate(ends):
        rows += [
            _fact(BETA, "Revenues", end, 200.0 + 10 * i, days=364 if i < 2 else 371),
            _fact(BETA, "LongTermDebtNoncurrent", end, 30.0 + i, days=None),
            _fact(BETA, "CashAndCashEquivalentsAtCarryingValue", end, 5.0 + i, days=None),
        ]
    rows.append(_fact(BETA, "LongTermDebtCurrent", ends[-1], 3.0, days=None))
    return rows


def synthetic_frames() -> pl.DataFrame:
    """The two companies as a frames file (also used by the Excel model tests)."""
    return pl.DataFrame(_alpha() + _beta(), schema=FRAME_SCHEMA)


@pytest.fixture(scope="module")
def frames() -> pl.DataFrame:
    return synthetic_frames()


def _item(history: pl.DataFrame, item: str) -> pl.DataFrame:
    return history.filter(pl.col("item") == item).sort("fiscal_year")


def test_shape_and_columns(frames):
    history = h.statement_history(frames, ALPHA)
    assert history.schema == pl.Schema(h.HISTORY_SCHEMA)
    assert history.height == len(h.HISTORY_ITEMS) * len(YEARS)
    assert history.get_column("item").unique(maintain_order=True).to_list() == [
        item.key for item in h.HISTORY_ITEMS
    ]
    assert _item(history, "revenue").get_column("fiscal_year").to_list() == YEARS
    assert _item(history, "revenue").get_column("period_end").to_list() == [
        date(year, 12, 31) for year in YEARS
    ]


def test_alias_chain_takes_the_fresher_tag_year_by_year(frames):
    revenue = _item(h.statement_history(frames, ALPHA), "revenue")
    assert revenue.get_column("value").to_list() == [100.0, 110.0, 121.0, 133.1, 146.41]
    assert revenue.get_column("tag").to_list() == [OLD_REVENUE] * 2 + ["Revenues"] * 3


def test_taxonomy_and_source_mark_the_fsds_fill(frames):
    capex = _item(h.statement_history(frames, ALPHA), "capex")
    assert capex.get_column("value").to_list() == [5.0, 6.0, 7.0, 8.0, 9.0]
    assert capex.get_column("taxonomy").to_list() == ["us-gaap", "us-gaap", "fsds"] + ["us-gaap"] * 2
    assert capex.get_column("source").to_list() == ["xbrl", "xbrl", "fsds", "xbrl", "xbrl"]
    assert set(capex.get_column("tag")) == {CAPEX}


def test_missing_item_is_a_null_row(frames):
    da = _item(h.statement_history(frames, ALPHA), "da")
    assert da.height == len(YEARS)
    for column in ("value", "tag", "taxonomy", "source"):
        assert da.get_column(column).null_count() == len(YEARS)


def test_balances_and_shares(frames):
    history = h.statement_history(frames, ALPHA)
    assert _item(history, "equity").get_column("value").to_list() == [60.0, 64.0, 68.0, 72.0, 76.0]
    debt = _item(history, "total_debt")
    assert debt.get_column("value").to_list() == [50.0, 48.0, 46.0, 44.0, 42.0]
    assert set(debt.get_column("tag")) == {"LongTermDebt"}
    shares = _item(history, "shares")
    assert shares.get_column("value").to_list() == [1000.0, 990.0, 980.0, 970.0, 960.0]
    assert set(shares.get_column("tag")) == {"WeightedAverageNumberOfDilutedSharesOutstanding"}


def test_debt_components_and_52_53_week_years(frames):
    history = h.statement_history(frames, int(BETA))  # an unpadded CIK
    revenue = _item(history, "revenue")
    assert revenue.get_column("fiscal_year").to_list() == [2023, 2024, 2025]
    assert revenue.get_column("period_end").to_list()[-1] == date(2026, 1, 3)
    debt = _item(history, "total_debt")
    assert debt.get_column("value").to_list() == [30.0, 31.0, 35.0]
    assert debt.get_column("tag").to_list() == [
        "LongTermDebtNoncurrent",
        "LongTermDebtNoncurrent",
        "LongTermDebtNoncurrent + LongTermDebtCurrent",
    ]
    assert debt.get_column("source").to_list() == ["xbrl"] * 3
    assert _item(history, "net_income").get_column("value").null_count() == 3


def test_a_year_with_only_the_current_portion_counts_it_as_the_debt(frames):
    """A short-term borrower files only the current portion. The screen counts it as total
    debt, so the history does too, instead of leaving the year empty."""
    last = date(2026, 1, 3)
    noncurrent_last = (
        (pl.col("cik") == BETA)
        & (pl.col("tag") == "LongTermDebtNoncurrent")
        & (pl.col("end") == last)
    )
    debt = _item(h.statement_history(frames.filter(~noncurrent_last), BETA), "total_debt")
    assert debt.get_column("value").to_list() == [30.0, 31.0, 3.0]
    assert debt.get_column("tag").to_list() == [
        "LongTermDebtNoncurrent",
        "LongTermDebtNoncurrent",
        "LongTermDebtCurrent",
    ]


def test_years_keeps_the_latest(frames):
    history = h.statement_history(frames, ALPHA, years=3)
    assert history.get_column("fiscal_year").unique().sort().to_list() == [2023, 2024, 2025]


def test_unknown_cik_is_empty(frames):
    history = h.statement_history(frames, "0000000009")
    assert history.is_empty() and history.schema == pl.Schema(h.HISTORY_SCHEMA)
    ratios = h.history_ratios(history)
    assert ratios.is_empty() and ratios.schema == pl.Schema(h.RATIO_SCHEMA)


def test_ratios_by_hand(frames):
    ratios = h.history_ratios(h.statement_history(frames, ALPHA))
    assert ratios.get_column("fiscal_year").to_list() == YEARS
    by_year = {row["fiscal_year"]: row for row in ratios.iter_rows(named=True)}
    first, fy24 = by_year[2021], by_year[2024]
    assert first["revenue_growth"] is None and first["roe_avg_equity"] is None
    assert first["ebit_margin"] == pytest.approx(10.0 / 100.0)
    assert fy24["revenue_growth"] == pytest.approx(133.1 / 121.0 - 1)
    assert fy24["ebit_margin"] == pytest.approx(16.0 / 133.1)
    assert fy24["capex_pct_revenue"] == pytest.approx(8.0 / 133.1)
    assert fy24["da_pct_revenue"] is None  # no D&A filed
    assert fy24["fcf"] == pytest.approx(18.0 - 8.0)
    assert fy24["net_debt"] == pytest.approx(44.0 - 26.0)
    assert fy24["roe_avg_equity"] == pytest.approx(10.0 / ((72.0 + 68.0) / 2))
    assert by_year[2023]["fcf"] == pytest.approx(17.0 - 7.0)  # the FSDS capex
    assert by_year[2023]["revenue_growth"] == pytest.approx(121.0 / 110.0 - 1)
    beta = h.history_ratios(h.statement_history(frames, BETA))
    assert beta.get_column("net_debt").to_list() == pytest.approx([25.0, 25.0, 28.0])
    assert beta.get_column("roe_avg_equity").null_count() == 3


def test_ratios_need_the_year_before(frames):
    gapped = frames.filter(~((pl.col("cik") == ALPHA) & (pl.col("end") == date(2022, 12, 31))))
    ratios = h.history_ratios(h.statement_history(gapped, ALPHA))
    assert ratios.get_column("fiscal_year").to_list() == [2021, 2023, 2024, 2025]
    growth = ratios.get_column("revenue_growth").to_list()
    assert growth[1] is None  # 2023 follows 2021, not 2022
    assert growth[2] == pytest.approx(133.1 / 121.0 - 1)
    assert ratios.get_column("roe_avg_equity").to_list()[1] is None


def test_non_positive_denominators_give_null():
    history = pl.DataFrame(
        {
            "item": ["revenue", "revenue", "equity", "equity", "net_income", "net_income"],
            "label": [""] * 6,
            "fiscal_year": [2024, 2025] * 3,
            "period_end": [date(2024, 12, 31), date(2025, 12, 31)] * 3,
            "value": [0.0, 50.0, -10.0, 5.0, 1.0, 2.0],
            "tag": [""] * 6,
            "taxonomy": ["us-gaap"] * 6,
            "source": ["xbrl"] * 6,
        },
        schema=h.HISTORY_SCHEMA,
    )
    ratios = h.history_ratios(history)
    assert ratios.get_column("ebit_margin").null_count() == 2  # no operating income
    assert ratios.get_column("revenue_growth").to_list() == [None, None]  # prior revenue 0
    assert ratios.get_column("roe_avg_equity").to_list() == [None, None]  # average -2.5


def test_tags_used_lists_each_tag_with_its_years(frames):
    used = h.tags_used(h.statement_history(frames, ALPHA))
    revenue = used.filter(pl.col("item") == "revenue")
    assert revenue.get_column("tag").to_list() == [OLD_REVENUE, "Revenues"]
    assert revenue.get_column("fiscal_years").to_list() == [[2021, 2022], [2023, 2024, 2025]]
    capex = used.filter(pl.col("item") == "capex")
    assert capex.select("source", "fiscal_years").rows() == [
        ("xbrl", [2021, 2022, 2024, 2025]),
        ("fsds", [2023]),
    ]
    assert "da" not in used.get_column("item").to_list()


def test_as_of_drops_later_periods_before_years_and_aliases(frames):
    # Cut at FY2023 end: the later Revenues periods are gone, so both revenue tags are
    # last filed on 2023-12-31 and declaration order gives the old tag's 2023 value.
    cut = _item(h.statement_history(frames, ALPHA, as_of=date(2023, 12, 31)), "revenue")
    assert cut.get_column("fiscal_year").to_list() == [2021, 2022, 2023]
    assert cut.get_column("value").to_list() == [100.0, 110.0, 999.0]
    assert cut.get_column("tag").to_list() == [OLD_REVENUE] * 3
    # One more fiscal year inside the cutoff makes Revenues the freshest tag again.
    later = _item(h.statement_history(frames, ALPHA, as_of=date(2025, 1, 31)), "revenue")
    assert later.get_column("fiscal_year").to_list() == [2021, 2022, 2023, 2024]
    assert later.get_column("value").to_list()[2:] == [121.0, 133.1]
    # No cutoff, or one after every period, keeps everything.
    full = h.statement_history(frames, ALPHA)
    assert h.statement_history(frames, ALPHA, as_of=date(2030, 1, 1)).equals(full)


def test_load_frames(tmp_path, frames):
    assert h.load_frames(tmp_path) is None
    frames.write_parquet(tmp_path / h.FRAMES_FILENAME)
    loaded = h.load_frames(str(tmp_path))
    assert loaded is not None and loaded.equals(frames)
