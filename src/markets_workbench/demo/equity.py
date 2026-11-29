"""Synthetic SEC filings and prices for three fictional companies, for the Start page offline.

In demo mode (``MW_DEMO=1``) :mod:`markets_workbench.equity.start` reads company facts,
submissions, daily prices and the 10-year Treasury yield from here instead of SEC EDGAR,
the price backend and FRED. The companies are made up: Acme Industrial Corp. (ACME) and
Bolt Motion Systems Inc. (BLTZ) make industrial machinery, so each is the other's peer, and
Cora Software Inc. (CORA) sells software and carries no debt. Each has calendar fiscal years
with 10-K figures for 2023 to 2025 (the 2023 report also carries 2022 as comparatives) and
10-Q quarters for 2025 and 2026 (each with the prior year's quarter), laid out as the SEC
Company Facts API serves them. Prices are a seeded geometric Brownian motion that moves with
a synthetic SPY by a chosen beta. ACME's price, revenue, debt and share count are close to
those of the example files in ``examples/workspace/``. Nothing here is market data, and
every value is fixed, so a demo run gives the same rows every time.
"""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import polars as pl

from markets_workbench import fred
from markets_workbench.demo import AS_OF, PAR_YIELDS

#: The benchmark of the beta, a synthetic stand-in for the S&P 500 ETF.
BENCHMARK = "SPY"
#: Fiscal years with a 10-K (calendar years). Each report also carries the year before.
FISCAL_YEARS = (2023, 2024, 2025)
#: Years whose first three quarters are filed on 10-Q, each with the prior year's quarter.
QUARTER_YEARS = (2025, 2026)
#: Share of a year's flows in its first, second and third quarter; the fourth has the rest.
QUARTER_WEIGHTS = (0.235, 0.245, 0.255)
#: Years of daily bars before :data:`AS_OF`.
PRICE_YEARS = 3
#: The 10-year Treasury yield in percent, as FRED's DGS10 quotes it: the demo curve's point.
TEN_YEAR_PERCENT = round(PAR_YIELDS[10.0] * 100, 4)
#: Share counts and cash grow from their level at this date.
_ANCHOR = date(2025, 12, 31)
_TRADING_DAYS_PER_YEAR = 252
_SPY = {"last_close": 590.0, "drift": 0.08, "vol": 0.16, "volume": 70e6, "seed": 5}

#: Income-statement concepts a 10-Q reports for the quarter; cash flows come on 10-K only.
_QUARTER_CONCEPTS = (
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "CostOfRevenue",
    "GrossProfit",
    "OperatingIncomeLoss",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeTaxExpenseBenefit",
    "NetIncomeLoss",
    "ResearchAndDevelopmentExpense",
)
_DILUTED = "WeightedAverageNumberOfDilutedSharesOutstanding"
_COVER = "EntityCommonStockSharesOutstanding"


@dataclass(frozen=True)
class Company:
    """One fictional company: its identity and the ratios its filings are built from.

    Money is in dollars and rates are annual decimals. ``revenue`` and ``operating_margin``
    are by calendar year; 2026 has no 10-K, only its first three quarters on 10-Q. Debt,
    cash and the balance sheet scale with the year's revenue. ``debt_layout`` picks the
    debt concepts filed: ``components`` (noncurrent plus current), ``combined`` (one total)
    or ``none``. ``shares`` is the cover-page count at the end of 2025. The prices are drawn
    with slope ``beta`` on SPY, and each ``seed`` was chosen so that the two-year weekly
    estimate of :func:`markets_workbench.equity.start.weekly_beta` lands within 0.01 of it.
    """

    ticker: str
    name: str
    cik: str
    sic: str
    sic_description: str
    revenue: dict[int, float]
    operating_margin: dict[int, float]
    gross_margin: float
    tax_rate: float
    da_pct: float
    capex_pct: float
    sbc_pct: float
    rd_pct: float
    debt_pct: float
    debt_layout: str
    interest_rate: float
    cash_pct: float
    st_investments_pct: float
    assets_pct: float
    current_assets_pct: float
    current_liabilities_pct: float
    equity_pct: float
    retained_pct: float
    shares: float
    share_growth: float
    dividend_per_share: float
    buybacks: float
    last_close: float
    beta: float
    idio_vol: float
    volume: float
    seed: int

    def shares_at(self, day: date) -> float:
        """Shares outstanding on ``day``: the 2025 year-end count grown at ``share_growth``."""
        years = (day - _ANCHOR).days / 365.25
        return self.shares * (1 + self.share_growth) ** years

    def diluted(self, start: date, end: date) -> float:
        """Diluted weighted-average shares over a period: the midpoint count plus 1 percent."""
        return self.shares_at(start + (end - start) / 2) * 1.01

    def debt(self, year: int) -> float:
        return self.revenue[year] * self.debt_pct


#: The three demo companies by ticker. CIKs sit above any number the SEC has assigned.
COMPANIES: dict[str, Company] = {
    company.ticker: company
    for company in (
        Company(
            ticker="ACME",
            name="Acme Industrial Corp.",
            cik="0009990001",
            sic="3560",
            sic_description="General Industrial Machinery & Equipment",
            revenue={2022: 7.68e9, 2023: 8.20e9, 2024: 8.75e9, 2025: 9.35e9, 2026: 9.98e9},
            operating_margin={2022: 0.120, 2023: 0.124, 2024: 0.127, 2025: 0.130, 2026: 0.132},
            gross_margin=0.33,
            tax_rate=0.24,
            da_pct=0.035,
            capex_pct=0.040,
            sbc_pct=0.010,
            rd_pct=0.020,
            debt_pct=0.25,
            debt_layout="components",
            interest_rate=0.058,
            cash_pct=0.067,
            st_investments_pct=0.0,
            assets_pct=1.15,
            current_assets_pct=0.38,
            current_liabilities_pct=0.20,
            equity_pct=0.40,
            retained_pct=0.85,
            shares=406e6,
            share_growth=-0.008,
            dividend_per_share=0.96,
            buybacks=200e6,
            last_close=48.20,
            beta=1.10,
            idio_vol=0.22,
            volume=3.2e6,
            seed=116,
        ),
        Company(
            ticker="BLTZ",
            name="Bolt Motion Systems Inc.",
            cik="0009990002",
            sic="3560",
            sic_description="General Industrial Machinery & Equipment",
            revenue={2022: 1.42e9, 2023: 1.60e9, 2024: 1.85e9, 2025: 2.15e9, 2026: 2.45e9},
            operating_margin={2022: 0.095, 2023: 0.100, 2024: 0.115, 2025: 0.125, 2026: 0.130},
            gross_margin=0.41,
            tax_rate=0.23,
            da_pct=0.050,
            capex_pct=0.070,
            sbc_pct=0.020,
            rd_pct=0.060,
            debt_pct=0.42,
            debt_layout="combined",
            interest_rate=0.065,
            cash_pct=0.105,
            st_investments_pct=0.0,
            assets_pct=1.30,
            current_assets_pct=0.42,
            current_liabilities_pct=0.22,
            equity_pct=0.45,
            retained_pct=0.55,
            shares=85e6,
            share_growth=0.005,
            dividend_per_share=0.40,
            buybacks=0.0,
            last_close=46.10,
            beta=1.35,
            idio_vol=0.30,
            volume=1.1e6,
            seed=118,
        ),
        Company(
            ticker="CORA",
            name="Cora Software Inc.",
            cik="0009990003",
            sic="7372",
            sic_description="Services-Prepackaged Software",
            revenue={2022: 0.64e9, 2023: 0.80e9, 2024: 0.98e9, 2025: 1.20e9, 2026: 1.45e9},
            operating_margin={2022: 0.04, 2023: 0.08, 2024: 0.12, 2025: 0.16, 2026: 0.18},
            gross_margin=0.78,
            tax_rate=0.18,
            da_pct=0.030,
            capex_pct=0.020,
            sbc_pct=0.090,
            rd_pct=0.220,
            debt_pct=0.0,
            debt_layout="none",
            interest_rate=0.0,
            cash_pct=0.62,
            st_investments_pct=0.28,
            assets_pct=1.60,
            current_assets_pct=0.70,
            current_liabilities_pct=0.45,
            equity_pct=0.55,
            retained_pct=0.15,
            shares=210e6,
            share_growth=0.02,
            dividend_per_share=0.0,
            buybacks=50e6,
            last_close=31.40,
            beta=1.20,
            idio_vol=0.38,
            volume=2.5e6,
            seed=7,
        ),
    )
}
#: The demo tickers, in the order the Start page offers them.
TICKERS: tuple[str, ...] = tuple(COMPANIES)
_BY_CIK = {company.cik: company for company in COMPANIES.values()}


def today() -> date:
    """The demo's "today": :data:`AS_OF`, so a demo row is the same on any day."""
    return AS_OF


# ------------------------------------------------------------------ filings


@dataclass(frozen=True)
class _Filing:
    form: str
    fy: int
    fp: str
    period_end: date
    filed: date
    accession: str

    @property
    def cover(self) -> date:
        """The cover page's share-count date, a week before filing."""
        return self.filed - timedelta(days=8)


def _quarter(year: int, quarter: int) -> tuple[date, date]:
    start = date(year, 3 * quarter - 2, 1)
    end = date(year, 3 * quarter, 31 if quarter in (1, 4) else 30)
    return start, end


def _filings(company: Company) -> list[_Filing]:
    """Every 10-K and 10-Q filed by :data:`AS_OF`, oldest first."""
    planned = [
        ("10-K", year, "FY", date(year, 12, 31), date(year + 1, 2, 20)) for year in FISCAL_YEARS
    ]
    for year in QUARTER_YEARS:
        for quarter in (1, 2, 3):
            end = _quarter(year, quarter)[1]
            planned.append(("10-Q", year, f"Q{quarter}", end, end + timedelta(days=36)))
    planned = sorted((p for p in planned if p[4] <= AS_OF), key=lambda p: p[4])
    return [
        _Filing(form, fy, fp, end, filed, f"{company.cik}-{filed.year % 100:02d}-{index:06d}")
        for index, (form, fy, fp, end, filed) in enumerate(planned, start=1)
    ]


def _annual_flows(company: Company, year: int) -> dict[str, float]:
    """A fiscal year's income statement and cash flows by us-gaap concept, dollars."""
    revenue = company.revenue[year]
    gross = revenue * company.gross_margin
    operating = revenue * company.operating_margin[year]
    interest = company.debt(year) * company.interest_rate
    pretax = operating - interest
    tax = pretax * company.tax_rate
    net = pretax - tax
    da = revenue * company.da_pct
    sbc = revenue * company.sbc_pct
    flows = {
        "RevenueFromContractWithCustomerExcludingAssessedTax": revenue,
        "CostOfRevenue": revenue - gross,
        "GrossProfit": gross,
        "OperatingIncomeLoss": operating,
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": pretax,
        "IncomeTaxExpenseBenefit": tax,
        "NetIncomeLoss": net,
        "ResearchAndDevelopmentExpense": revenue * company.rd_pct,
        "ShareBasedCompensation": sbc,
        "DepreciationDepletionAndAmortization": da,
        # Working capital absorbs half a percent of revenue each year.
        "NetCashProvidedByUsedInOperatingActivities": net + da + sbc - 0.005 * revenue,
        "PaymentsToAcquirePropertyPlantAndEquipment": revenue * company.capex_pct,
    }
    if interest > 0:
        flows["InterestExpense"] = interest
    if company.dividend_per_share > 0:
        diluted = company.diluted(date(year, 1, 1), date(year, 12, 31))
        flows["PaymentsOfDividends"] = company.dividend_per_share * diluted
    if company.buybacks > 0:
        flows["PaymentsForRepurchaseOfCommonStock"] = company.buybacks
    return flows


def _balance(company: Company, day: date) -> dict[str, float]:
    """The balance sheet on ``day`` by us-gaap concept, scaled to that year's revenue."""
    revenue = company.revenue[day.year]
    assets = revenue * company.assets_pct
    equity = assets * company.equity_pct
    values = {
        "CashAndCashEquivalentsAtCarryingValue": revenue * company.cash_pct,
        "Assets": assets,
        "AssetsCurrent": assets * company.current_assets_pct,
        "LiabilitiesCurrent": revenue * company.current_liabilities_pct,
        "Liabilities": assets - equity,
        "StockholdersEquity": equity,
        "RetainedEarningsAccumulatedDeficit": equity * company.retained_pct,
    }
    if company.st_investments_pct > 0:
        values["ShortTermInvestments"] = revenue * company.st_investments_pct
    debt = company.debt(day.year)
    if company.debt_layout == "components":
        values["LongTermDebtNoncurrent"] = debt * 0.88
        values["LongTermDebtCurrent"] = debt * 0.12
    elif company.debt_layout == "combined":
        values["LongTermDebt"] = debt
    return values


@functools.cache
def _facts_document(ticker: str) -> dict:
    """The Company Facts document for one demo company (``data.sec.gov`` layout)."""
    company = COMPANIES[ticker]
    facts: dict[str, dict] = {"dei": {}, "us-gaap": {}}

    def add(
        taxonomy: str, concept: str, unit: str, value: float, end: date, filing: _Filing, start=None
    ) -> None:
        entry = {
            "end": end.isoformat(),
            "val": round(value),
            "accn": filing.accession,
            "fy": filing.fy,
            "fp": filing.fp,
            "form": filing.form,
            "filed": filing.filed.isoformat(),
        }
        if start is not None:
            entry = {"start": start.isoformat(), **entry}
        concept_body = facts[taxonomy].setdefault(concept, {"label": concept, "units": {}})
        concept_body["units"].setdefault(unit, []).append(entry)

    for filing in _filings(company):
        if filing.form == "10-K":
            for year in (filing.fy, filing.fy - 1):
                start, end = date(year, 1, 1), date(year, 12, 31)
                for concept, value in _annual_flows(company, year).items():
                    add("us-gaap", concept, "USD", value, end, filing, start)
                add("us-gaap", _DILUTED, "shares", company.diluted(start, end), end, filing, start)
                for concept, value in _balance(company, end).items():
                    add("us-gaap", concept, "USD", value, end, filing)
        else:
            quarter = int(filing.fp[1])
            for year in (filing.fy, filing.fy - 1):
                start, end = _quarter(year, quarter)
                weight = QUARTER_WEIGHTS[quarter - 1]
                flows = _annual_flows(company, year)
                for concept in _QUARTER_CONCEPTS:
                    add("us-gaap", concept, "USD", flows[concept] * weight, end, filing, start)
                add("us-gaap", _DILUTED, "shares", company.diluted(start, end), end, filing, start)
            for day in (filing.period_end, date(filing.fy - 1, 12, 31)):
                for concept, value in _balance(company, day).items():
                    add("us-gaap", concept, "USD", value, day, filing)
        cover = filing.cover
        add("dei", _COVER, "shares", company.shares_at(cover), cover, filing)
    return {"cik": int(company.cik), "entityName": company.name, "facts": facts}


def resolve_cik(ticker: str) -> str | None:
    """The demo company's 10-digit CIK, or None for any other ticker."""
    company = COMPANIES.get(ticker.strip().upper())
    return None if company is None else company.cik


def company_facts(cik: str) -> dict:
    """The demo company's Company Facts document (a copy); {} for an unknown CIK, as a failed
    SEC fetch returns."""
    company = _BY_CIK.get(cik)
    return {} if company is None else copy.deepcopy(_facts_document(company.ticker))


def submissions(cik: str) -> dict:
    """The demo company's submissions document: name, SIC code and its filings."""
    company = _BY_CIK.get(cik)
    if company is None:
        return {}
    filings = sorted(_filings(company), key=lambda f: f.filed, reverse=True)
    return {
        "cik": company.cik.lstrip("0"),
        "entityType": "operating",
        "sic": company.sic,
        "sicDescription": company.sic_description,
        "name": company.name,
        "tickers": [company.ticker],
        "exchanges": [],
        "fiscalYearEnd": "1231",
        "filings": {
            "recent": {
                "accessionNumber": [f.accession for f in filings],
                "filingDate": [f.filed.isoformat() for f in filings],
                "form": [f.form for f in filings],
                "primaryDocument": [
                    f"{company.ticker.lower()}-{f.period_end:%Y%m%d}.htm" for f in filings
                ],
            }
        },
    }


# ------------------------------------------------------------------ prices and rates

_PRICE_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "ticker": pl.Utf8,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Int64,
}


def _trading_days(start: date, end: date) -> list[date]:
    """Weekdays from ``start`` through ``end`` (the demo has no holidays)."""
    return [
        start + timedelta(days=offset)
        for offset in range((end - start).days + 1)
        if (start + timedelta(days=offset)).weekday() < 5
    ]


def _bars(
    ticker: str, days: list[date], returns: np.ndarray, last_close: float, volume: float, seed: int
) -> pl.DataFrame:
    """Daily bars whose closes follow ``returns`` (log) and end at ``last_close``."""
    rng = np.random.default_rng(seed + 1000)
    path = np.concatenate([[0.0], np.cumsum(returns)])
    close = last_close * np.exp(path - path[-1])
    previous = np.concatenate([[close[0]], close[:-1]])
    count = len(days)
    open_ = previous * np.exp(rng.normal(0.0, 0.003, count))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.0, 0.006, count)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.0, 0.006, count)))
    traded = np.round(volume * np.exp(rng.normal(0.0, 0.25, count)))
    return pl.DataFrame(
        {
            "date": days,
            "ticker": [ticker] * count,
            "open": np.round(open_, 2),
            "high": np.round(high, 2),
            "low": np.round(low, 2),
            "close": np.round(close, 2),
            "volume": traded.astype(np.int64),
        },
        schema=_PRICE_SCHEMA,
    )


@functools.cache
def _price_frame() -> pl.DataFrame:
    """Every demo ticker's daily bars and SPY's, :data:`PRICE_YEARS` years to :data:`AS_OF`.

    SPY is a geometric Brownian motion; each company's daily log return is its ``beta``
    times SPY's plus its own noise at ``idio_vol``.
    """
    days = _trading_days(AS_OF - timedelta(days=round(365.25 * PRICE_YEARS)), AS_OF)
    steps = len(days) - 1
    dt = 1 / _TRADING_DAYS_PER_YEAR
    drift, vol = _SPY["drift"], _SPY["vol"]
    shocks = np.random.default_rng(_SPY["seed"]).standard_normal(steps)
    market = (drift - vol**2 / 2) * dt + vol * math.sqrt(dt) * shocks
    frames = [_bars(BENCHMARK, days, market, _SPY["last_close"], _SPY["volume"], _SPY["seed"])]
    for company in COMPANIES.values():
        noise = np.random.default_rng(company.seed).standard_normal(steps)
        returns = company.beta * market + company.idio_vol * math.sqrt(dt) * noise
        frames.append(
            _bars(company.ticker, days, returns, company.last_close, company.volume, company.seed)
        )
    return pl.concat(frames)


def prices(stocks: str | list, start: date, end: date, source: str | None = None) -> pl.DataFrame:
    """Daily bars in the shape of :func:`markets_workbench.read.get_prices`, for the demo
    tickers and SPY only; ``source`` is ignored."""
    symbols = [stocks] if isinstance(stocks, str) else list(stocks)
    wanted = [s.strip().upper() for s in symbols]
    return _price_frame().filter(
        pl.col("ticker").is_in(wanted) & pl.col("date").is_between(start, end)
    )


def latest_closes(
    stocks: str | list, *, lookback_days: int = 10, source: str | None = None
) -> dict[str, float]:
    """The last close on or before :data:`AS_OF` per ticker, as
    :func:`markets_workbench.read.get_latest_closes` returns it."""
    frame = prices(stocks, AS_OF - timedelta(days=lookback_days), AS_OF)
    return dict(frame.sort("date").group_by("ticker").agg(pl.col("close").last()).iter_rows())


def fred_series(series_ids: list[str]) -> pl.DataFrame:
    """DGS10 at :data:`TEN_YEAR_PERCENT` over the two weeks to :data:`AS_OF`, in the shape of
    :func:`markets_workbench.fred.get_fred_series`; other series have no rows."""
    rows = [
        {"date": day, "series": "DGS10", "value": TEN_YEAR_PERCENT}
        for day in _trading_days(AS_OF - timedelta(days=14), AS_OF)
        if "DGS10" in series_ids
    ]
    return pl.DataFrame(rows, schema=fred.FRED_SERIES_SCHEMA)
