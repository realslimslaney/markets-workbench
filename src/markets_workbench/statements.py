"""Financial-statement summaries (SEC EDGAR primary, yfinance burn-in fallback).

Network fetching (:func:`fetch_statement_items`, :func:`get_statement_summary`) is kept
separate from pure derivation (:func:`derive_statement_metrics`) so the metric math is
unit-testable with synthetic frames. Fetch failures degrade to empty frames with the
correct schema, and callers render "unavailable" rather than crash.
"""

from __future__ import annotations

import logging
import math
import time

import polars as pl
import yfinance as yf

# Module (not attribute) import: sec_edgar imports this module for RAW_SCHEMA, and
# binding modules while deferring attribute access to runtime keeps the cycle legal.
from markets_workbench import sec_edgar

logger = logging.getLogger(__name__)
#: Pause between per-ticker yfinance requests in one call (Yahoo rate-limits bulk use).
YF_PAUSE_SECONDS = 0.1

#: Canonical metric -> (statement, ordered yfinance row labels to try). Labels vary by
#: company: financials (AXP) report no Gross Profit; some tickers use alternate names.
STATEMENT_ITEMS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("income", ["Total Revenue", "Operating Revenue"]),
    "gross_profit": ("income", ["Gross Profit"]),
    "operating_income": ("income", ["Operating Income", "Total Operating Income As Reported"]),
    "net_income": ("income", ["Net Income", "Net Income Common Stockholders"]),
    "eps_diluted": ("income", ["Diluted EPS"]),
    "operating_cash_flow": (
        "cashflow",
        ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"],
    ),
    # yfinance reports capex as a NEGATIVE outflow, so FCF = OCF + capex.
    "capex": ("cashflow", ["Capital Expenditure"]),
    "free_cash_flow": ("cashflow", ["Free Cash Flow"]),
    "total_debt": ("balance", ["Total Debt"]),
    "cash": (
        "balance",
        ["Cash And Cash Equivalents", "Cash Cash Equivalents And Short Term Investments"],
    ),
    # Growth-quality items (growth screen); consumed by derive_extended_metrics only.
    "share_based_compensation": ("cashflow", ["Stock Based Compensation"]),
    "research_and_development": ("income", ["Research And Development"]),
    "depreciation_amortization": (
        "cashflow",
        ["Depreciation And Amortization", "Depreciation Amortization Depletion"],
    ),
    "diluted_shares": ("income", ["Diluted Average Shares"]),
    "stockholders_equity": ("balance", ["Stockholders Equity", "Common Stock Equity"]),
    "total_assets": ("balance", ["Total Assets"]),
}

RAW_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "freq": pl.Utf8,
    "period_end": pl.Date,
    "item": pl.Utf8,
    "value": pl.Float64,
}

METRIC_COLUMNS = [
    "revenue",
    "revenue_growth_yoy",
    "gross_margin",
    "operating_margin",
    "net_margin",
    "net_income",
    "eps_diluted",
    "free_cash_flow",
    "net_debt",
]

METRICS_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "freq": pl.Utf8,
    "period_end": pl.Date,
    **{col: pl.Float64 for col in METRIC_COLUMNS},
}

#: Growth-quality metrics derived alongside the core summary (growth screen). Kept in a
#: :func:`get_statement_summary` output: METRICS_SCHEMA plus the ``source`` of each
#: ticker's statements (``edgar`` or ``yfinance``), for the provenance guard.
SUMMARY_SCHEMA: dict[str, pl.DataType] = {**METRICS_SCHEMA, "source": pl.Utf8}

#: separate schema so METRICS_SCHEMA consumers are untouched.
EXTENDED_METRIC_COLUMNS = [
    "operating_cash_flow",
    "capex",
    "free_cash_flow",
    "share_based_compensation",
    "research_and_development",
    "depreciation_amortization",
    "diluted_shares",
    "stockholders_equity",
    "total_assets",
    "fcf_margin",
    "sbc_pct_revenue",
    "rd_pct_revenue",
    "ebitda",
    "ebitda_margin",
    "roe",
    "roa",
    "dilution_yoy",
]

EXTENDED_METRICS_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "freq": pl.Utf8,
    "period_end": pl.Date,
    **{col: pl.Float64 for col in EXTENDED_METRIC_COLUMNS},
}


def fetch_statement_items(ticker: str, *, freq: str = "quarterly", periods: int = 5) -> pl.DataFrame:
    """Fetch the :data:`STATEMENT_ITEMS` line items for one ticker (network).

    Args:
        ticker: Ticker symbol.
        freq: "quarterly" or "annual".
        periods: Most-recent periods to keep per statement.

    Returns:
        Tidy long frame [ticker, freq, period_end, item, value]. Missing line items are
        simply absent; a whole-ticker failure returns an empty frame (never raises).
    """
    if freq not in ("quarterly", "annual"):
        raise ValueError(f"freq must be 'quarterly' or 'annual', got {freq!r}")

    try:
        stock = yf.Ticker(ticker)
        prefix = "quarterly_" if freq == "quarterly" else ""
        frames = {
            "income": getattr(stock, f"{prefix}income_stmt"),
            "balance": getattr(stock, f"{prefix}balance_sheet"),
            "cashflow": getattr(stock, f"{prefix}cashflow"),
        }
    except Exception as exc:
        logger.warning(f"Could not fetch {freq} statements for {ticker}: {exc}")
        return pl.DataFrame(schema=RAW_SCHEMA)

    records = []
    for item, (statement, labels) in STATEMENT_ITEMS.items():
        pdf = frames.get(statement)
        if pdf is None or pdf.empty:
            continue
        label = next((lbl for lbl in labels if lbl in pdf.index), None)
        if label is None:
            continue
        row = pdf.loc[label]
        for period, value in row.items():
            value = (
                None if value is None or (isinstance(value, float) and math.isnan(value)) else value
            )
            if value is None:
                continue
            records.append(
                {
                    "ticker": ticker,
                    "freq": freq,
                    "period_end": period.date(),
                    "item": item,
                    "value": float(value),
                }
            )

    if not records:
        logger.warning(f"No {freq} statement items found for {ticker}")
        return pl.DataFrame(schema=RAW_SCHEMA)

    out = pl.DataFrame(records, schema=RAW_SCHEMA)
    keep = (
        out.select("period_end").unique().sort("period_end", descending=True).head(periods)
    ).get_column("period_end")
    return out.filter(pl.col("period_end").is_in(keep)).sort(["ticker", "item", "period_end"])


def _wide_items(raw: pl.DataFrame) -> pl.DataFrame:
    """Pivot a RAW_SCHEMA long frame wide per (ticker, freq, period_end) with every
    :data:`STATEMENT_ITEMS` key present as a Float64 column (null when never reported)."""
    wide = raw.pivot(on="item", index=["ticker", "freq", "period_end"], values="value")
    missing = [item for item in STATEMENT_ITEMS if item not in wide.columns]
    return wide.with_columns([pl.lit(None, dtype=pl.Float64).alias(item) for item in missing]).sort(
        ["ticker", "freq", "period_end"]
    )


def _prior_period(column: str) -> pl.Expr:
    """Same-period-prior-year value: shift 4 for quarterly rows, 1 for annual rows."""
    return (
        pl.when(pl.col("freq") == "quarterly")
        .then(pl.col(column).shift(4).over(["ticker", "freq"]))
        .otherwise(pl.col(column).shift(1).over(["ticker", "freq"]))
    )


def derive_extended_metrics(raw: pl.DataFrame) -> pl.DataFrame:
    """Growth-quality metrics from the same long frame as :func:`derive_statement_metrics`.

    Pure. Per (ticker, freq, period_end): the raw items pass through; free_cash_flow is
    the reported row when present, else operating cash flow + capex (capex negative per
    the RAW_SCHEMA contract); fcf_margin, sbc_pct_revenue, rd_pct_revenue and ebitda_margin
    are null when revenue <= 0 (ebitda itself is null when D&A is missing); roe and roa
    are per-period ratios (not annualized) and null when equity or assets <= 0;
    dilution_yoy compares diluted shares with the same period a year earlier. Sorted by
    ticker then period_end ascending; empty input -> empty EXTENDED_METRICS_SCHEMA frame.
    """
    if raw.is_empty():
        return pl.DataFrame(schema=EXTENDED_METRICS_SCHEMA)

    wide = _wide_items(raw)

    def _pct_of_revenue(numerator: pl.Expr) -> pl.Expr:
        return pl.when(pl.col("revenue") > 0).then(numerator / pl.col("revenue")).otherwise(None)

    def _ratio(numerator: str, denominator: str) -> pl.Expr:
        return (
            pl.when(pl.col(denominator) > 0)
            .then(pl.col(numerator) / pl.col(denominator))
            .otherwise(None)
        )

    prior_shares = _prior_period("diluted_shares")
    return (
        wide.with_columns(
            pl.coalesce(
                pl.col("free_cash_flow"),
                pl.col("operating_cash_flow") + pl.col("capex"),
            ).alias("free_cash_flow"),
            (pl.col("operating_income") + pl.col("depreciation_amortization")).alias("ebitda"),
        )
        .with_columns(
            _pct_of_revenue(pl.col("free_cash_flow")).alias("fcf_margin"),
            _pct_of_revenue(pl.col("share_based_compensation")).alias("sbc_pct_revenue"),
            _pct_of_revenue(pl.col("research_and_development")).alias("rd_pct_revenue"),
            _pct_of_revenue(pl.col("ebitda")).alias("ebitda_margin"),
            _ratio("net_income", "stockholders_equity").alias("roe"),
            _ratio("net_income", "total_assets").alias("roa"),
            pl.when(prior_shares > 0)
            .then(pl.col("diluted_shares") / prior_shares - 1)
            .otherwise(None)
            .alias("dilution_yoy"),
        )
        .select("ticker", "freq", "period_end", *EXTENDED_METRIC_COLUMNS)
        .sort(["ticker", "period_end"])
    )


def derive_statement_metrics(raw: pl.DataFrame) -> pl.DataFrame:
    """Derive summary metrics from a long statement-items frame (pure, no network).

    Pivots :func:`fetch_statement_items` output wide per (ticker, freq, period_end) and
    derives: revenue, revenue_growth_yoy (shift 4 for quarterly, 1 for annual, per
    ticker, only when the comparison spans 350-380 days), gross/operating/net margins
    (null when revenue is null or <= 0; negative numerators pass through, as for a loss-making grower),
    eps_diluted, free_cash_flow (yfinance's own row
    when present, else operating cash flow + capex), and net_debt (total debt - cash;
    null if either side is missing). Sorted by ticker then period_end ascending.
    """
    if raw.is_empty():
        return pl.DataFrame(schema=METRICS_SCHEMA)

    wide = _wide_items(raw)

    def _margin(numerator: str) -> pl.Expr:
        return (
            pl.when(pl.col("revenue") > 0).then(pl.col(numerator) / pl.col("revenue")).otherwise(None)
        )

    def _prior_year(column: str) -> pl.Expr:
        return (
            pl.when(pl.col("freq") == "quarterly")
            .then(pl.col(column).shift(4).over(["ticker", "freq"]))
            .otherwise(pl.col(column).shift(1).over(["ticker", "freq"]))
        )

    prior_revenue = _prior_year("revenue")
    # Missing interior periods must not turn a multi-year/quarter gap into YoY.
    # Allow calendar-year and 52/53-week fiscal-year comparisons (364/371 days).
    comparable_period = (
        (pl.col("period_end") - _prior_year("period_end")).dt.total_days().is_between(350, 380)
    )

    return (
        wide.with_columns(
            pl.when((prior_revenue > 0) & comparable_period)
            .then(pl.col("revenue") / prior_revenue - 1)
            .otherwise(None)
            .alias("revenue_growth_yoy"),
            _margin("gross_profit").alias("gross_margin"),
            _margin("operating_income").alias("operating_margin"),
            _margin("net_income").alias("net_margin"),
            pl.coalesce(
                pl.col("free_cash_flow"),
                pl.col("operating_cash_flow") + pl.col("capex"),
            ).alias("free_cash_flow"),
            (pl.col("total_debt") - pl.col("cash")).alias("net_debt"),
        )
        .select("ticker", "freq", "period_end", *METRIC_COLUMNS)
        .sort(["ticker", "period_end"])
    )


def get_statement_summary(
    tickers: list[str], *, freq: str = "quarterly", periods: int = 5, source: str = "edgar"
) -> pl.DataFrame:
    """Fetch and derive statement metrics for multiple tickers (network).

    ``source="edgar"`` (default) uses SEC EDGAR company facts, falling back to the
    yfinance fetch per ticker when EDGAR returns nothing (missing CIK, outage). The
    yfinance path is burn-in scaffolding slated for removal;
    ``source="yfinance"`` forces it directly. Each ticker is fetched independently
    (one failure never poisons the batch). Returns :func:`derive_statement_metrics`
    output plus a ``source`` column (``edgar`` or ``yfinance``, per ticker), limited to
    the latest ``periods`` per ticker; empty :data:`SUMMARY_SCHEMA` frame if every fetch
    fails. Fetch an extra year of history before deriving YoY growth so the first
    displayed period also has a prior-year comparison when the source supplies it.

    Anything you share must pass the result through :func:`split_publishable` first:
    yfinance rows are for your own analysis only (see ``provenance``).
    """
    history_periods = periods + (4 if freq == "quarterly" else 1)
    frames = []
    sources: dict[str, str] = {}
    yahoo_requests = 0
    for ticker in tickers:
        raw = pl.DataFrame(schema=RAW_SCHEMA)
        if source == "edgar":
            try:
                raw = sec_edgar.fetch_statement_items(ticker, freq=freq, periods=history_periods)
            except Exception as exc:
                logger.warning(f"EDGAR statement fetch failed for {ticker}: {exc}")
            if raw.is_empty():
                logger.warning(f"No EDGAR statements for {ticker}; falling back to yfinance")
            else:
                sources[ticker] = "edgar"
        if raw.is_empty():
            if yahoo_requests:  # pace bulk Yahoo requests, which it rate-limits
                time.sleep(YF_PAUSE_SECONDS)
            yahoo_requests += 1
            try:
                raw = fetch_statement_items(ticker, freq=freq, periods=history_periods)
            except Exception as exc:
                logger.warning(f"Statement fetch failed for {ticker}: {exc}")
            if not raw.is_empty():
                sources[ticker] = "yfinance"
        frames.append(raw)
    usable = [f for f in frames if not f.is_empty()]
    if not usable:
        return pl.DataFrame(schema=SUMMARY_SCHEMA)
    return (
        derive_statement_metrics(pl.concat(usable))
        .group_by(["ticker", "freq"], maintain_order=True)
        .tail(periods)
        .sort(["ticker", "period_end"])
        .with_columns(
            pl.col("ticker")
            .replace_strict(sources, default=None, return_dtype=pl.Utf8)
            .alias("source")
        )
    )


def split_publishable(summary: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Rows that may be shared, and the tickers whose statements were held back.

    ``summary`` is :func:`get_statement_summary` output. Rows whose ``source`` is not
    publishable (the yfinance fallback) are dropped; the returned ticker list names
    every ticker that lost all of its rows, so the page can say so. A frame with no
    ``source`` column is treated as unlabeled and dropped entirely.
    """
    from markets_workbench import provenance

    if "source" not in summary.columns:
        return pl.DataFrame(schema=SUMMARY_SCHEMA), sorted(
            summary.get_column("ticker").unique().to_list() if "ticker" in summary.columns else []
        )
    kept = provenance.filter_publishable(summary)
    before = set(summary.get_column("ticker").unique().to_list())
    after = set(kept.get_column("ticker").unique().to_list())
    return kept, sorted(before - after)
