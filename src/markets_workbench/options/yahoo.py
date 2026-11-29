"""Option chains from Yahoo Finance through yfinance (network).

Yahoo gives bid, ask, last, volume, open interest and its own implied volatility for each
contract, and no greeks. Its IV is unreliable away from the money, so it is kept only as
``source_iv`` for comparison; :func:`markets_workbench.options.chains.enrich` solves IV from
the bid-ask mid. yfinance scrapes Yahoo: private use only (``provenance``).
"""

from __future__ import annotations

import time
from datetime import UTC, date, datetime

import pandas as pd

from markets_workbench.datasource import Throttle
from markets_workbench.options.snapshot import ChainSnapshot, ChainUnavailable, finish, finite

#: One request per expiry; AGENTS.md asks for a pause between yfinance calls.
_throttle = Throttle(0.1)


def _quote_time(value) -> datetime | None:
    """A trade time in UTC; None for a contract that has never traded, which yfinance
    gives as ``NaT`` (a ``datetime`` subclass, so it must be caught first)."""
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if not isinstance(value, datetime):
        return None
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _rows(table, ticker: str, expiry: date, right: str) -> list[dict]:
    """One side of one expiry (a pandas frame from ``option_chain``) as schema rows."""
    if table is None or len(table) == 0:
        return []
    return [
        {
            "ticker": ticker,
            "expiry": expiry,
            "strike": finite(rec.get("strike")),
            "right": right,
            "contract": rec.get("contractSymbol"),
            "bid": finite(rec.get("bid")),
            "ask": finite(rec.get("ask")),
            "last": finite(rec.get("lastPrice")),
            "volume": finite(rec.get("volume")),
            "open_interest": finite(rec.get("openInterest")),
            "source_iv": finite(rec.get("impliedVolatility")),
            "quote_time": _quote_time(rec.get("lastTradeDate")),
            "source": "yfinance",
        }
        for rec in table.to_dict("records")
    ]


def chain(ticker: str) -> ChainSnapshot:
    """Every listed expiry of ``ticker``.

    Raises :class:`~markets_workbench.options.snapshot.ChainUnavailable` when Yahoo lists no
    expiries, and ``RuntimeError`` when it gives no underlying price.
    """
    import yfinance as yf

    ticker = ticker.strip().upper()
    started = time.perf_counter()
    handle = yf.Ticker(ticker)
    _throttle()
    expiries = list(handle.options or ())
    if not expiries:
        raise ChainUnavailable(f"No listed options for {ticker} on Yahoo.")
    rows: list[dict] = []
    underlying = None
    for text in expiries:
        _throttle()
        sides = handle.option_chain(text)
        expiry = date.fromisoformat(text)
        rows += _rows(sides.calls, ticker, expiry, "call")
        rows += _rows(sides.puts, ticker, expiry, "put")
        underlying = underlying or finite((sides.underlying or {}).get("regularMarketPrice"))
    if underlying is None:
        try:
            underlying = finite(handle.fast_info["last_price"])
        except Exception:  # fast_info raises several types when Yahoo has no quote
            underlying = None
    if underlying is None:
        raise RuntimeError(f"Yahoo returned no underlying price for {ticker}.")
    return finish(ticker, rows, underlying, started, "yfinance")
