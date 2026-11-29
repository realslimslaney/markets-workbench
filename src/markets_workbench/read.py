"""Daily prices and dividends: yfinance by default, Databento when you choose it."""

from __future__ import annotations

import logging
import time
from datetime import date, timedelta

import polars as pl
import yfinance as yf

from markets_workbench import databento_prices, utils

logger = logging.getLogger(__name__)

#: Pause between per-ticker yfinance requests in one call (Yahoo rate-limits bulk use).
YF_PAUSE_SECONDS = 0.1

#: Env var that picks the price backend when get_prices() gets no explicit source.
PRICE_SOURCE_ENV = "MW_PRICE_SOURCE"
#: Columns of :func:`get_dividends`.
DIVIDEND_SCHEMA = {"date": pl.Date, "ticker": pl.String, "dividend": pl.Float64}
#: The backends :func:`get_prices` knows.
PRICE_SOURCES = ("yfinance", "databento")


def get_prices(stocks: str | list, start: date, end: date, source: str | None = None) -> pl.DataFrame:
    """Daily OHLCV prices from the configured backend.

    Source resolution: the ``source`` argument, then the ``MW_PRICE_SOURCE`` environment
    variable (``.env`` works), then ``"yfinance"``, which needs no key. ``"databento"``
    needs ``DATABENTO_API_KEY`` and spends against ``MW_DATABENTO_DAILY_BUDGET``.

    Args:
        stocks: Single ticker string or list of ticker symbols
        start: Start date for data fetch
        end: End date for data fetch (inclusive)
        source: "yfinance" or "databento" (None = env var / default)

    Returns:
        Polars DataFrame with columns: [date, ticker, open, high, low, close, volume]
    """
    source = source or utils.get_env(PRICE_SOURCE_ENV) or "yfinance"
    symbols = [stocks] if isinstance(stocks, str) else list(stocks)
    if source == "yfinance":
        return clean_yf_tickers(symbols, start, end)
    if source == "databento":
        return databento_prices.get_prices(symbols, start, end)
    raise ValueError(f"Unknown price source {source!r}; expected one of {PRICE_SOURCES}.")


def get_latest_closes(
    stocks: str | list, *, lookback_days: int = 10, source: str | None = None
) -> dict[str, float]:
    """Most recent non-null close per ticker, from one batched price fetch.

    Degrades to {} with a warning on fetch failure; tickers with no bars in the lookback
    window are simply absent from the result.

    Args:
        stocks: Single ticker string or list of ticker symbols
        lookback_days: Days back from today to search for the latest bar
        source: "yfinance" or "databento" (None = env var / default)

    Returns:
        Mapping of ticker -> latest close.
    """
    symbols = [stocks] if isinstance(stocks, str) else list(stocks)
    if not symbols:
        return {}
    try:
        prices = get_prices(
            symbols, date.today() - timedelta(days=lookback_days), date.today(), source=source
        )
    except Exception as exc:
        logger.warning(f"Latest-close fetch failed for {symbols}: {exc}")
        return {}
    return dict(
        prices.filter(pl.col("close").is_not_null())
        .sort("date")
        .group_by("ticker")
        .agg(pl.col("close").last())
        .iter_rows()
    )


def clean_yf_tickers(stocks: str | list, start: date, end: date) -> pl.DataFrame:
    """Daily OHLCV from yfinance as a Polars frame.

    Closes are split-adjusted but not dividend-adjusted (``auto_adjust=False``), matching
    Databento's official prints. Add dividends from :func:`get_dividends` for a total
    return; an adjusted close would count them twice.

    Args:
        stocks: Single ticker string or list of ticker symbols (e.g., "AAPL" or ["AAPL", "MSFT"])
        start: Start date for data fetch
        end: End date for data fetch

    Returns:
        Polars DataFrame with columns: [date, ticker, open, high, low, close, volume]
    """
    df = yf.download(
        stocks,
        group_by="Ticker",
        start=start,
        end=(end + timedelta(days=1)),
        auto_adjust=False,
        progress=False,
    )
    df = df.stack(level=0, future_stack=True).rename_axis(["Date", "Ticker"]).reset_index(level=1)
    return (
        pl.concat(
            [pl.DataFrame({"date": df.index.date.tolist()}), pl.from_pandas(df)],
            how="horizontal",
        )
        .rename(
            {
                "Ticker": "ticker",
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume",
            }
        )
        # auto_adjust=False also returns "Adj Close"; keep the shared OHLCV schema.
        .select("date", "ticker", "open", "high", "low", "close", "volume")
    )


def get_dividends(stocks: str | list, start: date, end: date) -> pl.DataFrame:
    """Dividends paid within a date range, from yfinance.

    Args:
        stocks: Single ticker string or list of ticker symbols
        start: Start date for dividend data
        end: End date for dividend data

    Returns:
        Polars DataFrame with columns: [date, ticker, dividend], one row per payment,
        sorted by ticker and date. Empty (with those columns) when nothing was paid.
    """
    tickers = yf.Tickers(stocks)
    frames = []
    for position, (stock, ticker) in enumerate(tickers.tickers.items()):
        if position:  # each .dividends is one Yahoo request
            time.sleep(YF_PAUSE_SECONDS)
        paid = ticker.dividends
        if paid is None or len(paid) == 0:
            continue
        days = paid.index.date
        kept = paid.loc[(days >= start) & (days <= end)]
        if len(kept):
            frames.append(
                pl.DataFrame(
                    {
                        "date": list(kept.index.date),
                        "ticker": stock,
                        "dividend": kept.to_numpy(dtype="float64"),
                    },
                    schema=DIVIDEND_SCHEMA,
                )
            )
    if not frames:
        return pl.DataFrame(schema=DIVIDEND_SCHEMA)
    return pl.concat(frames).sort("ticker", "date")
