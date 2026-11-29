"""Add a company by ticker: its SEC filings and prices as one row of the workspace screen.

The Start page turns a ticker into one row of ``<workspace>/screen.csv``, in the shape
:func:`markets_workbench.equity.valuation_config.scaffold` seeds a valuation file from.
:func:`company_row` builds it:

1. The company's SEC company facts become the observations
   :func:`markets_workbench.screen.frames.derive_frame_metrics` reads
   (:func:`facts_to_observations`); the frame metrics then pass through the corporate lens,
   :func:`markets_workbench.equity.lenses.corporate_metrics`.
2. The market inputs join them: the latest close, the latest filed share count when the
   filings have none near the as-of date, a two-year weekly beta against SPY
   (:func:`weekly_beta`, raw, as the scaffold expects) and the 10-year Treasury yield from
   FRED as the risk-free rate (:func:`risk_free_rate`, 4.2 percent when FRED has nothing).
3. The labels: ``theme`` corporate, ``passes_filters`` true, ``composite`` 0, the sector
   from the SEC profile (its SIC description, else "Unknown") and ``source``, the price
   backend, which is the row's most restrictive input (:mod:`markets_workbench.provenance`),
   or ``demo``.

:func:`upsert_row` writes the row to ``screen.csv``, replacing the company's earlier row and
keeping every other one, and :func:`write_valuation_file` seeds
``<workspace>/valuation/<TICKER>.toml`` from it, refusing to replace a file that exists.

Every network call goes through a :class:`Sources` bundle whose fields default to the real
fetchers, so tests pass their own; in demo mode :func:`default_sources` returns the fictional
companies of :mod:`markets_workbench.demo.equity`, and nothing touches the network.
"""

from __future__ import annotations

import io
import logging
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench import fred, read, sec_edgar, settings, utils
from markets_workbench.calculations import safe_ratio
from markets_workbench.equity import lenses
from markets_workbench.equity import valuation_config as vc
from markets_workbench.equity.peer_groups import LENS_CORPORATE
from markets_workbench.screen import frames

logger = logging.getLogger(__name__)

#: The beta's benchmark.
BENCHMARK = "SPY"
#: Years of weekly returns in the beta.
BETA_YEARS = 2
#: Fewest weekly returns a beta is reported on; a newer listing gets none.
MIN_BETA_WEEKS = 52
#: FRED series of the risk-free rate: the 10-year Treasury constant-maturity yield, percent.
RISK_FREE_SERIES = "DGS10"
#: Risk-free rate when FRED returns nothing (no key, no network), annual decimal.
DEFAULT_RISK_FREE = 0.042
#: Equity risk premium written into each row, annual decimal.
DEFAULT_EQUITY_RISK_PREMIUM = 0.045
#: The sector of a filer whose SEC profile has no SIC description.
UNKNOWN_SECTOR = "Unknown"
SCREEN_FILE = "screen.csv"
VALUATION_FOLDER = "valuation"
#: Columns a row starts with; the frame metrics and the corporate lens follow.
LEAD_COLUMNS: tuple[str, ...] = (
    "ticker",
    "company_name",
    "sector",
    "theme",
    "as_of",
    "passes_filters",
    "composite",
    "source",
    "cik",
    "sic",
    "close",
    "shares",
    "market_cap",
    "beta",
    "beta_weeks",
    "risk_free",
    "risk_free_date",
    "equity_risk_premium",
)
#: Columns of :func:`listing`, when the screen has them.
LISTING_COLUMNS: tuple[str, ...] = (
    "ticker",
    "company_name",
    "sector",
    "as_of",
    "close",
    "market_cap",
    "revenue_ttm",
    "source",
)
#: What a valuation file cannot run without, by name, with the columns that supply it.
_NEEDED: dict[str, tuple[str, ...]] = {
    "price": ("close",),
    "share count": ("shares", "diluted_shares_fy"),
    "revenue TTM": ("revenue_ttm",),
    "revenue growth": ("revenue_cagr_2y", "revenue_ttm_yoy"),
    "EBIT margin": ("ebit_margin_fy", "operating_margin_ttm"),
    "beta": ("beta",),
}
_TICKER = re.compile(r"[A-Z0-9][A-Z0-9.\-]{0,9}")


class StartError(ValueError):
    """A ticker the Start page cannot add: not a ticker, not an SEC filer, or no filings
    with the figures the workbench reads."""


# ------------------------------------------------------------------ sources


def _refresh(cik: str) -> None:
    """Drop the in-process copies of the company's SEC documents and of the risk-free series,
    so a workbench that stays up rechecks their disk caches, and so their TTLs, on each add."""
    sec_edgar.forget_cik(cik)
    fred.forget_fred_series([RISK_FREE_SERIES])


def _no_refresh(cik: str) -> None:
    """Nothing to drop: the demo data is fixed."""


@dataclass(frozen=True)
class Sources:
    """Everything :func:`company_row` reads from outside: fetchers, the clock and a label.

    Each field defaults to the real call, so ``Sources()`` reads SEC EDGAR, the price
    backend of :func:`markets_workbench.read.get_prices` and FRED. A test replaces the
    fields it needs, and :func:`demo_sources` replaces all of them. ``refresh`` runs before
    the company's documents are read; ``label`` is the row's ``source``, and None names the
    price backend in use (``MW_PRICE_SOURCE``, else yfinance).
    """

    resolve_cik: Callable[[str], str | None] = sec_edgar.resolve_cik
    company_facts: Callable[[str], dict] = sec_edgar.fetch_company_facts
    submissions: Callable[[str], dict] = sec_edgar.fetch_submissions
    latest_closes: Callable[..., dict[str, float]] = read.get_latest_closes
    prices: Callable[..., pl.DataFrame] = read.get_prices
    fred_series: Callable[[list[str]], pl.DataFrame] = fred.get_fred_series
    refresh: Callable[[str], None] = _refresh
    today: Callable[[], date] = date.today
    label: str | None = None

    def source_label(self) -> str:
        """The row's ``source``: :attr:`label`, else the configured price backend."""
        return self.label or utils.get_env(read.PRICE_SOURCE_ENV) or "yfinance"


def demo_sources() -> Sources:
    """The fictional companies, prices and Treasury yield of :mod:`markets_workbench.demo.equity`."""
    from markets_workbench import demo
    from markets_workbench.demo import equity as demo_equity

    return Sources(
        resolve_cik=demo_equity.resolve_cik,
        company_facts=demo_equity.company_facts,
        submissions=demo_equity.submissions,
        latest_closes=demo_equity.latest_closes,
        prices=demo_equity.prices,
        fred_series=demo_equity.fred_series,
        refresh=_no_refresh,
        today=demo_equity.today,
        label=demo.SOURCE,
    )


def default_sources() -> Sources:
    """:func:`demo_sources` in demo mode (``MW_DEMO=1``), else the real fetchers."""
    return demo_sources() if settings.demo_enabled() else Sources()


def demo_tickers() -> tuple[str, ...]:
    """The demo companies' tickers in demo mode, else none."""
    if not settings.demo_enabled():
        return ()
    from markets_workbench.demo import equity as demo_equity

    return demo_equity.TICKERS


# ------------------------------------------------------------------ filings (pure)

_QUARTER, _ANNUAL, _INSTANT = "quarter", "annual", "instant"


def _concepts() -> list[tuple[str, str, frozenset[str]]]:
    """(us-gaap tag, unit, period kinds) for every concept ``derive_frame_metrics`` reads,
    with the periods the screen requests from the frames API for it."""
    quarterly = set(frames.QUARTERLY_TAGS)
    both = frozenset({_QUARTER, _ANNUAL})
    concepts = [
        (tag, "USD", both if tag in quarterly else frozenset({_ANNUAL}))
        for tag in dict.fromkeys(frames.ANNUAL_TAGS)
    ]
    concepts += [(tag, "shares", both) for tag in frames.DILUTED_SHARES_TAGS]
    concepts += [(tag, "USD", frozenset({_INSTANT})) for tag in dict.fromkeys(frames.BALANCE_TAGS)]
    return concepts


_CONCEPTS = _concepts()


def _period_kind(start: date | None, end: date) -> str | None:
    """``instant``, ``quarter`` (70 to 100 days), ``annual`` (340 to 380) or None (year to date)."""
    if start is None:
        return _INSTANT
    days = (end - start).days
    if frames._QUARTER_DAYS[0] <= days <= frames._QUARTER_DAYS[1]:
        return _QUARTER
    if frames._ANNUAL_DAYS[0] <= days <= frames._ANNUAL_DAYS[1]:
        return _ANNUAL
    return None


def _share_counts(facts: dict, taxonomy: str, tag: str) -> dict[date, float]:
    """Shares outstanding per date: the latest filing's facts for that date, summed.

    A multi-class issuer files one count per class at the same date, and the sum stands for
    the total, as in :func:`markets_workbench.sec_edgar.get_shares_outstanding`. Only 10-K
    and 10-Q facts count.
    """
    units = ((facts.get("facts") or {}).get(taxonomy) or {}).get(tag, {}).get("units") or {}
    by_end: dict[str, dict[str, list[float]]] = {}
    for fact in units.get("shares") or []:
        end, filed, value = fact.get("end"), fact.get("filed"), fact.get("val")
        if fact.get("form") not in sec_edgar._ACCEPTED_FORMS or not end or not filed or value is None:
            continue
        by_end.setdefault(end, {}).setdefault(filed, []).append(float(value))
    return {date.fromisoformat(end): sum(filings[max(filings)]) for end, filings in by_end.items()}


def latest_share_count(facts: dict) -> tuple[date, float] | None:
    """The latest filed share count and its date, whatever its age (pure).

    Cover page and balance sheet counts (``screen.frames.SHARE_TAGS``) are read as in
    :func:`facts_to_observations`; when both report the latest date the larger wins, as in
    ``derive_frame_metrics``. None when the company files neither.
    """
    by_end: dict[date, float] = {}
    for taxonomy, tag in frames.SHARE_TAGS:
        for end, value in _share_counts(facts, taxonomy, tag).items():
            by_end[end] = max(value, by_end.get(end, value))
    if not by_end:
        return None
    end = max(by_end)
    return end, by_end[end]


def facts_to_observations(facts: dict, cik: str) -> pl.DataFrame:
    """A Company Facts document as ``sec_edgar.FRAME_SCHEMA`` rows for one filer (pure).

    Only the concepts ``derive_frame_metrics`` reads are kept, each for the periods the
    screen requests from the frames API: quarters and fiscal years for the income-statement
    tags and diluted shares, fiscal years for the cash-flow tags, instants for the balance
    sheet, so year-to-date facts drop out. Facts are deduplicated as
    :func:`markets_workbench.sec_edgar._tag_observations` does (10-K and 10-Q only, the
    latest filing wins); share counts sum the classes of a multi-class issuer
    (:func:`latest_share_count`). ``frame`` and ``accn`` are null. Empty typed frame when
    the document has none of the concepts.
    """
    name = facts.get("entityName")
    records: list[dict[str, Any]] = []

    def add(taxonomy: str, tag: str, unit: str, start: date | None, end: date, value: float) -> None:
        records.append(
            {
                "cik": cik,
                "entity_name": name,
                "taxonomy": taxonomy,
                "tag": tag,
                "unit": unit,
                "frame": None,
                "start": start,
                "end": end,
                "val": value,
                "accn": None,
            }
        )

    for tag, unit, kinds in _CONCEPTS:
        for obs in sec_edgar._tag_observations(facts, tag, unit):
            if _period_kind(obs["start"], obs["end"]) in kinds:
                add("us-gaap", tag, unit, obs["start"], obs["end"], obs["val"])
    for taxonomy, tag in frames.SHARE_TAGS:
        for end, value in _share_counts(facts, taxonomy, tag).items():
            add(taxonomy, tag, "shares", None, end, value)
    if not records:
        return pl.DataFrame(schema=sec_edgar.FRAME_SCHEMA)
    return pl.DataFrame(records, schema=sec_edgar.FRAME_SCHEMA).sort("tag", "end")


# ------------------------------------------------------------------ market inputs (pure)


def weekly_beta(
    prices: pl.DataFrame,
    ticker: str,
    benchmark: str = BENCHMARK,
    *,
    min_weeks: int = MIN_BETA_WEEKS,
) -> tuple[float | None, int]:
    """Raw OLS beta of weekly log returns on the benchmark's, and the number of weeks (pure).

    ``prices`` has [date, ticker, close] rows for both symbols (the shape of
    :func:`markets_workbench.read.get_prices`). Each week (Monday to Sunday) closes on its
    last daily close; weeks where either symbol has none drop out, so every return spans the
    same days for both. Beta = cov(stock, benchmark) / var(benchmark). Not Blume-adjusted:
    the valuation file's ``[wacc]`` applies :func:`markets_workbench.equity.lenses.blume_adjusted_beta`.
    None with fewer than ``min_weeks`` returns or a benchmark that does not move.
    """
    needed = {"date", "ticker", "close"}
    if prices.is_empty() or not needed <= set(prices.columns):
        return None, 0

    def weekly(symbol: str, name: str) -> pl.DataFrame:
        return (
            prices.filter((pl.col("ticker") == symbol) & (pl.col("close") > 0))
            .sort("date")
            .group_by(pl.col("date").dt.truncate("1w").alias("week"), maintain_order=True)
            .agg(pl.col("close").last().alias(name))
        )

    returns = (
        weekly(ticker, "stock")
        .join(weekly(benchmark, "market"), on="week", how="inner")
        .sort("week")
        .select(
            pl.col("stock").log().diff().alias("y"),
            pl.col("market").log().diff().alias("x"),
        )
        .drop_nulls()
    )
    weeks = returns.height
    if weeks < min_weeks:
        return None, weeks
    variance = returns.get_column("x").var()
    if variance is None or not variance > 0:
        return None, weeks
    beta = returns.select(pl.cov("x", "y")).item() / variance
    return (beta if math.isfinite(beta) else None), weeks


def risk_free_rate(
    fred_series: Callable[[list[str]], pl.DataFrame] = fred.get_fred_series,
    *,
    as_of: date | None = None,
    fallback: float = DEFAULT_RISK_FREE,
) -> tuple[float, date | None]:
    """The latest DGS10 yield on or before ``as_of`` as a decimal, and its date.

    FRED quotes DGS10 in percent, so 4.18 becomes 0.0418. ``(fallback, None)`` when the
    series has no value: no FRED key, no network, or a failing fetcher.
    """
    try:
        frame = fred_series([RISK_FREE_SERIES])
    except Exception as exc:  # the real fetcher degrades by itself; an injected one may not
        logger.warning(f"FRED {RISK_FREE_SERIES} fetch failed: {exc}")
        return fallback, None
    if frame is None or frame.is_empty():
        return fallback, None
    rows = frame.filter((pl.col("series") == RISK_FREE_SERIES) & pl.col("value").is_not_null())
    if as_of is not None:
        rows = rows.filter(pl.col("date") <= as_of)
    if rows.is_empty():
        return fallback, None
    latest = rows.sort("date").row(-1, named=True)
    return round(latest["value"] / 100, 6), latest["date"]


# ------------------------------------------------------------------ the row


def normalize_ticker(text: str) -> str:
    """``text`` as an upper-case ticker; StartError when it is empty or not a ticker."""
    symbol = (text or "").strip().upper()
    if not symbol:
        raise StartError("Type a ticker first.")
    if not _TICKER.fullmatch(symbol):
        raise StartError(
            f"{symbol!r} is not a ticker: use up to 10 letters, digits, dots and dashes."
        )
    return symbol


def _resolve_cik(sources: Sources, symbol: str) -> tuple[str, str]:
    """(CIK, ticker as SEC lists it). The SEC ticker map writes a share class with a dash
    (BRK-B), as yfinance does, so BRK.B is tried that way and the row keeps the dash."""
    for candidate in dict.fromkeys([symbol, symbol.replace(".", "-")]):
        cik = sources.resolve_cik(candidate)
        if cik:
            return cik, candidate
    raise StartError(
        f"SEC EDGAR lists no company with ticker {symbol}. Check the ticker; if it is right, "
        "SEC EDGAR may be unreachable, so try again in a few minutes."
    )


def _profile(sources: Sources, symbol: str, cik: str) -> dict:
    try:
        submissions = sources.submissions(cik) or {}
    except Exception as exc:  # the profile only names the company and its sector
        logger.warning(f"SEC submissions for {symbol} failed: {exc}")
        return {}
    return sec_edgar._profile_from_submissions(symbol, cik, submissions) if submissions else {}


def _price_history(sources: Sources, symbol: str, as_of: date) -> pl.DataFrame:
    start = as_of - timedelta(days=round(365.25 * BETA_YEARS) + 7)
    try:
        history = sources.prices(list(dict.fromkeys([symbol, BENCHMARK])), start, as_of)
    except Exception as exc:  # no beta then; the row says so
        logger.warning(f"Price history for {symbol} failed: {exc}")
        return pl.DataFrame()
    return history if isinstance(history, pl.DataFrame) else pl.DataFrame()


def _finite(value: Any) -> float | None:
    """``value`` as a finite float, else None; a boolean is None, not 0 or 1."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _positive(value: Any) -> float | None:
    number = _finite(value)
    return number if number is not None and number > 0 else None


def _latest_close(sources: Sources, symbol: str, history: pl.DataFrame) -> float | None:
    """The backend's latest close, else the last close of the beta's price history."""
    try:
        closes = sources.latest_closes([symbol]) or {}
    except Exception as exc:
        logger.warning(f"Latest close for {symbol} failed: {exc}")
        closes = {}
    close = _positive(closes.get(symbol))
    if close is None and not history.is_empty() and {"ticker", "close"} <= set(history.columns):
        own = history.filter((pl.col("ticker") == symbol) & (pl.col("close") > 0)).sort("date")
        close = _positive(own.get_column("close")[-1]) if own.height else None
    return close


def _plain(value: Any) -> Any:
    """A row value as CSV and TOML take it: dates as ISO text, non-finite floats as None."""
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def company_row(
    ticker: str,
    *,
    sources: Sources | None = None,
    as_of: date | None = None,
    equity_risk_premium: float = DEFAULT_EQUITY_RISK_PREMIUM,
) -> dict[str, Any]:
    """One company's screen row: SEC filings, market inputs and labels (see the module notes).

    ``sources`` defaults to :func:`default_sources` and ``as_of`` to its clock. The row
    holds :data:`LEAD_COLUMNS` first, then every ``derive_frame_metrics`` column and the
    corporate lens, then ``pb`` (market cap over fiscal-year-end equity, a peer multiple)
    and ``preferred_used_q`` (null: preferred stock is not read, so the scaffold seeds 0).
    Dates are ISO text. A value the sources cannot supply is None; :func:`missing_inputs`
    names the ones a valuation file needs.

    Raises StartError for text that is not a ticker, a ticker SEC EDGAR does not list, or
    filings without the US GAAP figures the workbench reads (a filer that reports under
    IFRS), and :class:`markets_workbench.sec_edgar.EdgarUnavailable` when SEC EDGAR returns
    no company facts.
    """
    sources = sources or default_sources()
    as_of = as_of or sources.today()
    cik, symbol = _resolve_cik(sources, normalize_ticker(ticker))
    sources.refresh(cik)
    facts = sources.company_facts(cik)
    if not facts:
        raise sec_edgar.EdgarUnavailable(
            f"SEC EDGAR returned no company facts for {symbol} (CIK {cik}). Try again in a "
            "few minutes."
        )
    observations = facts_to_observations(facts, cik)
    if observations.is_empty():
        raise StartError(
            f"{symbol}'s filings carry none of the US GAAP figures the workbench reads from "
            "10-K and 10-Q reports. A foreign filer reporting under IFRS cannot be added."
        )
    metrics = frames.derive_frame_metrics(observations, as_of=as_of)
    if metrics["shares"][0] is None and metrics["shares_filed"][0] is None:
        latest = latest_share_count(facts)
        if latest is not None and latest[1] <= frames.SHARES_CEILING:
            metrics = metrics.with_columns(
                pl.lit(latest[1], dtype=pl.Float64).alias("shares"),
                pl.lit(latest[0], dtype=pl.Date).alias("shares_date"),
            )

    profile = _profile(sources, symbol, cik)
    history = _price_history(sources, symbol, as_of)
    close = _latest_close(sources, symbol, history)
    beta, weeks = weekly_beta(history, symbol)
    risk_free, risk_free_date = risk_free_rate(sources.fred_series, as_of=as_of)

    market_cap = pl.col("close") * pl.col("shares")
    frame = metrics.with_columns(
        pl.lit(symbol).alias("ticker"), pl.lit(close, dtype=pl.Float64).alias("close")
    ).with_columns(
        pl.when(market_cap <= frames.MARKET_CAP_CEILING)
        .then(market_cap)
        .otherwise(None)
        .alias("market_cap")
    )
    frame = lenses.corporate_metrics(frame).with_columns(
        safe_ratio(pl.col("market_cap"), pl.col("equity_fye")).alias("pb"),
        pl.lit(None, dtype=pl.Float64).alias("preferred_used_q"),
        pl.lit(profile.get("registrant_name") or facts.get("entityName") or symbol).alias(
            "company_name"
        ),
        pl.lit(profile.get("sic_description") or UNKNOWN_SECTOR).alias("sector"),
        pl.lit(LENS_CORPORATE).alias("theme"),
        pl.lit(as_of.isoformat()).alias("as_of"),
        pl.lit(True).alias("passes_filters"),
        pl.lit(0.0).alias("composite"),
        pl.lit(sources.source_label()).alias("source"),
        pl.lit(profile.get("sic"), dtype=pl.String).alias("sic"),
        pl.lit(beta, dtype=pl.Float64).alias("beta"),
        pl.lit(weeks, dtype=pl.Int64).alias("beta_weeks"),
        pl.lit(risk_free, dtype=pl.Float64).alias("risk_free"),
        pl.lit(risk_free_date, dtype=pl.Date).alias("risk_free_date"),
        pl.lit(equity_risk_premium, dtype=pl.Float64).alias("equity_risk_premium"),
    )
    lead = [column for column in LEAD_COLUMNS if column in frame.columns]
    frame = frame.select(*lead, pl.exclude(lead))
    return {key: _plain(value) for key, value in frame.row(0, named=True).items()}


def _first(row: Mapping[str, Any], *columns: str) -> float | None:
    for column in columns:
        value = _finite(row.get(column))
        if value is not None:
            return value
    return None


def key_numbers(row: Mapping[str, Any]) -> dict[str, float | None]:
    """The Start page's cards: price, market cap, revenue TTM, EBIT margin, beta and the
    risk-free rate. The margin is the one the scaffold seeds: fiscal-year EBIT margin, else
    the trailing operating margin."""
    return {
        "price": _finite(row.get("close")),
        "market_cap": _finite(row.get("market_cap")),
        "revenue_ttm": _finite(row.get("revenue_ttm")),
        "ebit_margin": _first(row, "ebit_margin_fy", "operating_margin_ttm"),
        "beta": _finite(row.get("beta")),
        "risk_free": _finite(row.get("risk_free")),
    }


def missing_inputs(row: Mapping[str, Any]) -> list[str]:
    """Inputs a valuation file needs that the row lacks; the scaffold comments them out."""
    return [name for name, columns in _NEEDED.items() if _first(row, *columns) is None]


# ------------------------------------------------------------------ the workspace


def screen_path(workspace: Path | None = None) -> Path:
    """``<workspace>/screen.csv``; the workspace defaults to :func:`settings.workspace_dir`."""
    return Path(workspace or settings.workspace_dir()) / SCREEN_FILE


def valuation_dir(workspace: Path | None = None) -> Path:
    """``<workspace>/valuation``, the folder of the valuation files."""
    return Path(workspace or settings.workspace_dir()) / VALUATION_FOLDER


def _as_text(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` with every value as the text Polars writes to CSV, nulls kept."""
    return pl.read_csv(io.BytesIO(frame.write_csv().encode("utf-8")), infer_schema=False)


def upsert_row(path: Path, row: Mapping[str, Any]) -> pl.DataFrame:
    """Write ``row`` to the screen CSV at ``path``, replacing any row with its ticker.

    Every other row is kept as written, in its place; the row takes the place of the one it
    replaces, else goes last. Columns are the union of the file's and the row's, the file's
    first. The file is read and written as text, so no value is reparsed, and replaced in
    one step, so a failed write leaves the old file. Returns the new file read back with
    every row used for type inference, as the workbench pages read it.
    """
    ticker = str(row.get("ticker") or "").strip().upper()
    if not ticker:
        raise ValueError("the row has no ticker")
    path = Path(path)
    new = _as_text(pl.DataFrame([{key: _plain(value) for key, value in row.items()}]))
    if path.is_file():
        old = pl.read_csv(path, infer_schema=False)
        if "ticker" not in old.columns:
            raise ValueError(f"{path} has no ticker column")
        old = old.with_row_index("_row")
        same = (pl.col("ticker").str.strip_chars().str.to_uppercase() == ticker).fill_null(False)
        replaced = old.filter(same).get_column("_row").to_list()
        kept = old.filter(~same)
        at = replaced[0] if replaced else old.height
        parts = [
            kept.filter(pl.col("_row") < at).drop("_row"),
            new,
            kept.filter(pl.col("_row") > at).drop("_row"),
        ]
        frame = pl.concat(parts, how="diagonal")
    else:
        frame = new
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(f"{path.name}.tmp")
    frame.write_csv(staging)
    staging.replace(path)
    return pl.read_csv(path, infer_schema_length=None)


def add_company(
    ticker: str,
    *,
    workspace: Path | None = None,
    sources: Sources | None = None,
    as_of: date | None = None,
    equity_risk_premium: float = DEFAULT_EQUITY_RISK_PREMIUM,
) -> dict[str, Any]:
    """:func:`company_row` saved to ``<workspace>/screen.csv`` with :func:`upsert_row`."""
    row = company_row(ticker, sources=sources, as_of=as_of, equity_risk_premium=equity_risk_premium)
    upsert_row(screen_path(workspace), row)
    return row


def write_valuation_file(
    row: Mapping[str, Any], directory: Path | None = None, *, overwrite: bool = False
) -> tuple[Path, list[str]]:
    """Seed ``<directory>/<TICKER>.toml`` from a screen row; returns the path and the notes.

    :func:`~markets_workbench.equity.valuation_config.scaffold` seeds the values at the
    row's own risk-free rate and equity risk premium (the defaults when it has none) and
    :func:`~markets_workbench.equity.valuation_config.write_scaffold` writes them, so an
    existing file raises FileExistsError unless ``overwrite``. The comments on the price
    source and the two rates name where this row took them. ``directory`` defaults to
    :func:`valuation_dir`.
    """
    ticker = str(row.get("ticker") or "").strip().upper()
    if not ticker:
        raise ValueError("the row has no ticker")
    risk_free = _finite(row.get("risk_free"))
    premium = _finite(row.get("equity_risk_premium"))
    data = vc.scaffold(
        row,
        risk_free=DEFAULT_RISK_FREE if risk_free is None else risk_free,
        equity_risk_premium=DEFAULT_EQUITY_RISK_PREMIUM if premium is None else premium,
        as_of=row.get("as_of"),
    )
    sources = data["sources"]
    if row.get("source"):
        data["company"]["price_source"] = str(row["source"])
        sources["company.price_source"] = "the price backend of the Start page's row"
    rate_date = row.get("risk_free_date")
    if risk_free is None:
        sources["wacc.risk_free"] = f"default {DEFAULT_RISK_FREE}; the screen row has no rate"
    elif rate_date:
        sources["wacc.risk_free"] = f"FRED {RISK_FREE_SERIES} 10-year Treasury yield on {rate_date}"
    else:
        sources["wacc.risk_free"] = (
            f"default {DEFAULT_RISK_FREE}; FRED returned no {RISK_FREE_SERIES} value"
        )
    sources["wacc.equity_risk_premium"] = "the Start page's equity risk premium"
    folder = Path(directory) if directory is not None else valuation_dir()
    path = vc.write_scaffold(folder / f"{ticker}.toml", data, overwrite=overwrite)
    return path, list(data["notes"])


def listing(frame: pl.DataFrame) -> pl.DataFrame:
    """The screen's companies for display: :data:`LISTING_COLUMNS` it has, by ticker."""
    if frame.is_empty() or "ticker" not in frame.columns:
        return pl.DataFrame(schema={"ticker": pl.String})
    return frame.select([c for c in LISTING_COLUMNS if c in frame.columns]).sort("ticker")
