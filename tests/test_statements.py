"""Statement derivation and history-window tests with synthetic data, no network."""

from datetime import date, timedelta

import polars as pl
import pytest

from markets_workbench import statements
from markets_workbench.statements import (
    EXTENDED_METRICS_SCHEMA,
    METRICS_SCHEMA,
    SUMMARY_SCHEMA,
    RAW_SCHEMA,
    derive_extended_metrics,
    derive_statement_metrics,
)


def _long_frame(ticker: str, freq: str, periods: list[date], items: dict[str, list[float | None]]):
    """Build a tidy long frame from per-item value lists aligned to ``periods``."""
    records = []
    for item, values in items.items():
        for period, value in zip(periods, values):
            if value is None:
                continue  # fetch drops null values; pivot re-creates them as nulls
            records.append(
                {"ticker": ticker, "freq": freq, "period_end": period, "item": item, "value": value}
            )
    return pl.DataFrame(records, schema=RAW_SCHEMA)


QUARTERS = [
    date(2025, 3, 31),
    date(2025, 6, 30),
    date(2025, 9, 30),
    date(2025, 12, 31),
    date(2026, 3, 31),
]


def test_derive_metrics_healthy_company_quarterly():
    raw = _long_frame(
        "GROW",
        "quarterly",
        QUARTERS,
        {
            "revenue": [100.0, 110.0, 120.0, 130.0, 125.0],
            "gross_profit": [60.0, 66.0, 72.0, 78.0, 75.0],
            "operating_income": [30.0, 33.0, 36.0, 39.0, 37.5],
            "net_income": [20.0, 22.0, 24.0, 26.0, 25.0],
            "eps_diluted": [1.0, 1.1, 1.2, 1.3, 1.25],
            "free_cash_flow": [15.0, 16.0, 17.0, 18.0, 17.5],
            "total_debt": [50.0, 50.0, 50.0, 50.0, 50.0],
            "cash": [30.0, 32.0, 34.0, 36.0, 38.0],
        },
    )
    metrics = derive_statement_metrics(raw)

    assert metrics.height == 5
    assert metrics.columns == list(METRICS_SCHEMA)
    # Ascending period order.
    assert metrics.get_column("period_end").to_list() == QUARTERS

    latest = metrics.row(-1, named=True)
    # Quarterly YoY compares against 4 quarters back: 125 / 100 - 1.
    assert abs(latest["revenue_growth_yoy"] - 0.25) < 1e-12
    # Only the 5th quarter has 4 quarters of history.
    assert metrics.get_column("revenue_growth_yoy").to_list()[:4] == [None] * 4
    assert abs(latest["gross_margin"] - 0.6) < 1e-12
    assert abs(latest["operating_margin"] - 0.3) < 1e-12
    assert abs(latest["net_margin"] - 0.2) < 1e-12
    assert latest["net_debt"] == 50.0 - 38.0


def test_derive_metrics_annual_yoy_shifts_one_period():
    years = [date(2023, 12, 31), date(2024, 12, 31), date(2025, 12, 31)]
    raw = _long_frame("ANN", "annual", years, {"revenue": [100.0, 120.0, 150.0]})
    metrics = derive_statement_metrics(raw)

    growth = metrics.get_column("revenue_growth_yoy").to_list()
    assert growth[0] is None
    assert abs(growth[1] - 0.20) < 1e-12
    assert abs(growth[2] - 0.25) < 1e-12


@pytest.mark.parametrize(
    "freq, dates, revenue, expected",
    [
        (
            "quarterly",
            [
                date(2023, 12, 31),
                date(2024, 3, 31),
                date(2024, 6, 30),
                # No 2024 Q3 statement: a four-row shift crosses more than a year.
                date(2024, 12, 31),
                date(2025, 3, 31),
                date(2025, 6, 30),
                date(2025, 9, 30),
                date(2025, 12, 31),
            ],
            [100, 110, 120, 130, 140, 150, 160, 169],
            [None] * 7 + [0.30],
        ),
        (
            "annual",
            [date(2022, 12, 31), date(2024, 12, 31), date(2025, 12, 31)],
            [100, 120, 150],
            [None, None, 0.25],
        ),
    ],
)
def test_yoy_rejects_missing_interior_periods_and_recovers(freq, dates, revenue, expected):
    raw = _long_frame("GAP", freq, dates, {"revenue": revenue})
    result = derive_statement_metrics(raw)

    assert result["period_end"].to_list() == dates
    assert result["revenue"].to_list() == revenue
    growth = result["revenue_growth_yoy"].to_list()
    assert growth[:-1] == expected[:-1]
    assert growth[-1] == pytest.approx(expected[-1])


@pytest.mark.parametrize("freq", ["quarterly", "annual"])
@pytest.mark.parametrize("weeks", [52, 53])
def test_yoy_accepts_52_and_53_week_fiscal_years(freq, weeks):
    start = date(2023, 9, 30)
    offsets = [0, 13, 26, 39, weeks] if freq == "quarterly" else [0, weeks]
    dates = [start + timedelta(weeks=offset) for offset in offsets]
    revenue = [100.0] * (len(dates) - 1) + [125.0]
    raw = _long_frame("WEEK", freq, dates, {"revenue": revenue})

    growth = derive_statement_metrics(raw)["revenue_growth_yoy"].to_list()
    assert growth[:-1] == [None] * (len(dates) - 1)
    assert growth[-1] == pytest.approx(0.25)


def test_derive_metrics_negative_earnings_pass_through():
    # A loss-making grower: real revenue, deeply negative income and EPS.
    raw = _long_frame(
        "LOSS",
        "quarterly",
        QUARTERS[:1],
        {"revenue": [10.0], "net_income": [-40.0], "eps_diluted": [-0.18]},
    )
    row = derive_statement_metrics(raw).row(0, named=True)

    assert row["net_margin"] == -4.0  # negative margins are real information, not errors
    assert row["eps_diluted"] == -0.18
    assert row["gross_margin"] is None  # item absent entirely
    assert row["net_debt"] is None


def test_derive_metrics_missing_gross_profit_yields_null_margin():
    # AXP case: financials report no Gross Profit line.
    raw = _long_frame(
        "BANK",
        "quarterly",
        QUARTERS[:2],
        {"revenue": [100.0, 110.0], "net_income": [20.0, 22.0]},
    )
    metrics = derive_statement_metrics(raw)

    assert metrics.get_column("gross_margin").to_list() == [None, None]
    assert metrics.get_column("net_margin").to_list() == [0.2, 0.2]


def test_derive_metrics_fcf_prefers_reported_row_else_ocf_plus_capex():
    raw_reported = _long_frame(
        "HAS",
        "quarterly",
        QUARTERS[:1],
        {"free_cash_flow": [42.0], "operating_cash_flow": [100.0], "capex": [-30.0]},
    )
    assert derive_statement_metrics(raw_reported).item(0, "free_cash_flow") == 42.0

    # capex arrives negative from yfinance, so FCF is a sum, not a difference.
    raw_derived = _long_frame(
        "CALC",
        "quarterly",
        QUARTERS[:1],
        {"operating_cash_flow": [100.0], "capex": [-30.0]},
    )
    assert derive_statement_metrics(raw_derived).item(0, "free_cash_flow") == 70.0

    # Missing capex means FCF can't be derived — null, not OCF.
    raw_partial = _long_frame("PART", "quarterly", QUARTERS[:1], {"operating_cash_flow": [100.0]})
    assert derive_statement_metrics(raw_partial).item(0, "free_cash_flow") is None


def test_derive_metrics_zero_or_missing_revenue_is_null_safe():
    raw = _long_frame(
        "ZERO",
        "quarterly",
        QUARTERS[:2],
        {"revenue": [0.0, None], "net_income": [-5.0, -6.0]},
    )
    metrics = derive_statement_metrics(raw)

    assert metrics.get_column("net_margin").to_list() == [None, None]
    assert metrics.get_column("revenue_growth_yoy").to_list() == [None, None]


def test_derive_metrics_empty_input_returns_empty_schema():
    out = derive_statement_metrics(pl.DataFrame(schema=RAW_SCHEMA))

    assert out.is_empty()
    assert out.columns == list(METRICS_SCHEMA)


@pytest.mark.parametrize("source", ["edgar", "yfinance", "fallback"])
@pytest.mark.parametrize(
    "freq, dates, revenue, periods, expected_growth",
    [
        (
            "quarterly",
            [date(2024, 3, 31), date(2024, 6, 30), date(2024, 9, 30), date(2024, 12, 31)] + QUARTERS,
            [80.0, 100.0, 125.0, 160.0, 100.0, 125.0, 150.0, 200.0, 130.0],
            5,
            [0.25, 0.25, 0.20, 0.25, 0.30],
        ),
        (
            "annual",
            [date(year, 12, 31) for year in range(2021, 2026)],
            [100.0, 110.0, 132.0, 165.0, 198.0],
            4,
            [0.10, 0.20, 0.25, 0.20],
        ),
    ],
)
def test_summary_calculates_yoy_before_limiting_display_periods(
    monkeypatch, source, freq, dates, revenue, periods, expected_growth
):
    def fetch(ticker, *, freq, periods):
        scale = 2 if ticker == "SECOND" else 1
        raw = _long_frame(ticker, freq, dates, {"revenue": [v * scale for v in revenue]})
        return raw.filter(pl.col("period_end").is_in(dates[-periods:]))

    def unused(*args, **kwargs):
        pytest.fail("Unexpected source fetch")

    def unavailable(*args, **kwargs):
        return pl.DataFrame(schema=RAW_SCHEMA)

    monkeypatch.setattr(
        statements.sec_edgar,
        "fetch_statement_items",
        fetch if source == "edgar" else unavailable if source == "fallback" else unused,
    )
    monkeypatch.setattr(statements, "fetch_statement_items", unused if source == "edgar" else fetch)

    result = statements.get_statement_summary(
        ["SECOND", "FIRST"],
        freq=freq,
        periods=periods,
        source="yfinance" if source == "yfinance" else "edgar",
    )

    assert result.schema == SUMMARY_SCHEMA
    expected_source = "edgar" if source == "edgar" else "yfinance"
    assert set(result["source"].to_list()) == {expected_source}
    for ticker, scale in [("FIRST", 1), ("SECOND", 2)]:
        company = result.filter(pl.col("ticker") == ticker)
        assert company["period_end"].to_list() == dates[-periods:]
        assert company["revenue"].to_list() == [v * scale for v in revenue[-periods:]]
        assert company["revenue_growth_yoy"].to_list() == pytest.approx(expected_growth)
    assert result["ticker"].to_list() == ["FIRST"] * periods + ["SECOND"] * periods


def test_summary_keeps_genuine_history_gaps_and_isolates_failed_tickers(monkeypatch):
    def fetch(ticker, **kwargs):
        if ticker == "FAILED":
            raise RuntimeError("Source unavailable")
        return _long_frame(ticker, "quarterly", QUARTERS, {"revenue": [100, 110, 120, 130, 125]})

    monkeypatch.setattr(statements.sec_edgar, "fetch_statement_items", fetch)
    monkeypatch.setattr(statements, "fetch_statement_items", fetch)

    result = statements.get_statement_summary(["FAILED", "NEW"], periods=5)
    assert result["ticker"].to_list() == ["NEW"] * 5
    assert result["revenue_growth_yoy"].to_list() == [None, None, None, None, 0.25]
    assert result["gross_margin"].null_count() == 5
    assert result["net_debt"].null_count() == 5

    empty = statements.get_statement_summary(["FAILED"], periods=5)
    assert empty.is_empty()
    assert empty.schema == SUMMARY_SCHEMA


def test_summary_labels_each_ticker_with_its_own_source(monkeypatch):
    def edgar(ticker, **kwargs):
        if ticker == "FALLBACK":
            return pl.DataFrame(schema=RAW_SCHEMA)
        return _long_frame(ticker, "quarterly", QUARTERS, {"revenue": [100, 110, 120, 130, 125]})

    def yahoo(ticker, **kwargs):
        return _long_frame(ticker, "quarterly", QUARTERS, {"revenue": [50, 55, 60, 65, 70]})

    monkeypatch.setattr(statements.sec_edgar, "fetch_statement_items", edgar)
    monkeypatch.setattr(statements, "fetch_statement_items", yahoo)

    result = statements.get_statement_summary(["EDGAR", "FALLBACK"], periods=5)
    by = dict(result.group_by("ticker").agg(pl.col("source").first()).rows())
    assert by == {"EDGAR": "edgar", "FALLBACK": "yfinance"}

    kept, dropped = statements.split_publishable(result)
    assert kept["ticker"].unique().to_list() == ["EDGAR"]
    assert dropped == ["FALLBACK"]
    assert kept.schema == SUMMARY_SCHEMA


def test_yahoo_requests_are_paced_but_the_first_and_edgar_ones_are_not(monkeypatch):
    """Bulk yfinance use waits YF_PAUSE_SECONDS between Yahoo requests, never before the
    first one and never for a ticker EDGAR answered."""
    pauses: list[float] = []
    monkeypatch.setattr(statements.time, "sleep", pauses.append)

    def edgar(ticker, **kwargs):
        if ticker.startswith("Y"):
            return pl.DataFrame(schema=RAW_SCHEMA)
        return _long_frame(ticker, "quarterly", QUARTERS, {"revenue": [100, 110, 120, 130, 125]})

    def yahoo(ticker, **kwargs):
        return _long_frame(ticker, "quarterly", QUARTERS, {"revenue": [50, 55, 60, 65, 70]})

    monkeypatch.setattr(statements.sec_edgar, "fetch_statement_items", edgar)
    monkeypatch.setattr(statements, "fetch_statement_items", yahoo)
    statements.get_statement_summary(["E1", "Y1", "E2", "Y2", "Y3"], periods=5)
    assert pauses == [statements.YF_PAUSE_SECONDS] * 2


def test_split_publishable_rejects_unlabeled_frames():
    unlabeled = pl.DataFrame(schema=METRICS_SCHEMA).vstack(
        pl.DataFrame({"ticker": ["X"], "freq": ["quarterly"]}).select(
            [
                pl.col(c) if c in ("ticker", "freq") else pl.lit(None).cast(t).alias(c)
                for c, t in METRICS_SCHEMA.items()
            ]
        )
    )
    kept, dropped = statements.split_publishable(unlabeled)
    assert kept.is_empty() and dropped == ["X"]


# ------------------------------------------------------------- extended metrics


def test_derive_extended_metrics_ratios_and_dilution():
    raw = _long_frame(
        "GROW",
        "quarterly",
        QUARTERS,
        {
            "revenue": [100.0, 110.0, 120.0, 130.0, 125.0],
            "operating_income": [30.0, 33.0, 36.0, 39.0, 37.5],
            "net_income": [20.0, 22.0, 24.0, 26.0, 25.0],
            "operating_cash_flow": [40.0, 44.0, 48.0, 52.0, 50.0],
            "capex": [-10.0, -11.0, -12.0, -13.0, -12.5],
            "share_based_compensation": [8.0, 8.8, 9.6, 10.4, 10.0],
            "research_and_development": [15.0, 16.5, 18.0, 19.5, 18.75],
            "depreciation_amortization": [5.0, 5.5, 6.0, 6.5, None],
            "diluted_shares": [1000.0, 1010.0, 1020.0, 1030.0, 1020.0],
            "stockholders_equity": [200.0, 210.0, 220.0, 230.0, 240.0],
            "total_assets": [400.0, 420.0, 440.0, 460.0, 480.0],
        },
    )
    out = derive_extended_metrics(raw)

    assert out.columns == list(EXTENDED_METRICS_SCHEMA)
    assert out.get_column("period_end").to_list() == QUARTERS
    first = out.row(0, named=True)
    assert first["free_cash_flow"] == 30.0  # OCF + capex (capex negative)
    assert abs(first["fcf_margin"] - 0.30) < 1e-12
    assert abs(first["sbc_pct_revenue"] - 0.08) < 1e-12
    assert abs(first["rd_pct_revenue"] - 0.15) < 1e-12
    assert first["ebitda"] == 35.0
    assert abs(first["ebitda_margin"] - 0.35) < 1e-12
    assert abs(first["roe"] - 0.10) < 1e-12
    assert abs(first["roa"] - 0.05) < 1e-12
    assert first["dilution_yoy"] is None  # no quarter four back yet

    latest = out.row(-1, named=True)
    assert abs(latest["dilution_yoy"] - 0.02) < 1e-12  # 1020 / 1000 - 1
    assert latest["ebitda"] is None and latest["ebitda_margin"] is None  # D&A missing


def test_derive_extended_metrics_annual_dilution_and_null_guards():
    years = [date(2023, 12, 31), date(2024, 12, 31), date(2025, 12, 31)]
    raw = _long_frame(
        "ANN",
        "annual",
        years,
        {
            "revenue": [100.0, 0.0, 150.0],
            "free_cash_flow": [12.0, 14.0, 20.0],
            "diluted_shares": [500.0, 490.0, 480.0],
            "net_income": [10.0, 11.0, 12.0],
            "stockholders_equity": [100.0, -5.0, 120.0],
        },
    )
    out = derive_extended_metrics(raw)

    # Annual rows shift one period, and buybacks show as negative dilution.
    assert out.get_column("dilution_yoy").to_list()[0] is None
    assert abs(out.get_column("dilution_yoy").to_list()[1] - (-0.02)) < 1e-12
    # Zero revenue and negative equity produce nulls, never inf or nonsense ratios.
    middle = out.row(1, named=True)
    assert middle["fcf_margin"] is None
    assert middle["roe"] is None
    assert out.item(2, "free_cash_flow") == 20.0  # reported row preferred as-is


def test_derive_extended_metrics_empty_and_core_schema_untouched():
    empty = derive_extended_metrics(pl.DataFrame(schema=RAW_SCHEMA))
    assert empty.is_empty() and empty.columns == list(EXTENDED_METRICS_SCHEMA)

    raw = _long_frame(
        "BOTH",
        "quarterly",
        QUARTERS[:1],
        {"revenue": [100.0], "net_income": [20.0], "share_based_compensation": [7.0]},
    )
    core = derive_statement_metrics(raw)
    # Extended items in the long frame must not widen the core summary (its
    # consumers build METRICS_SCHEMA frames from dicts, which Polars rejects when a
    # schema column is absent).
    assert core.columns == list(METRICS_SCHEMA)
    assert derive_extended_metrics(raw).item(0, "sbc_pct_revenue") == 0.07
