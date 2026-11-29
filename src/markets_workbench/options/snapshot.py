"""The option chain every source returns: one frame shape plus the fetch's timing (pure).

:mod:`markets_workbench.options.yahoo`, :mod:`markets_workbench.options.schwab` and
:mod:`markets_workbench.options.opra` all return a :class:`ChainSnapshot` whose frame
follows :data:`CHAIN_SCHEMA`; :mod:`markets_workbench.options.chains` prices it whatever its
source. The three market sources are restricted (``provenance.RESTRICTED_SOURCES``): use
the quotes for your own analysis and do not republish them. ``demo`` is the synthetic chain
of :mod:`markets_workbench.demo`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime

import polars as pl


@dataclass(frozen=True)
class Source:
    """How a source is named on the page and how fresh its quotes are."""

    label: str
    delay_note: str


SOURCES: dict[str, Source] = {
    "yfinance": Source("yfinance", "Yahoo quotes, may be delayed"),
    "schwab": Source("Schwab", "Schwab quotes, real time with a market data entitlement"),
    "opra": Source(
        "Databento OPRA",
        "OPRA quotes at the close of the last session Databento has released, not live",
    ),
    "demo": Source("Demo", "Synthetic chain priced from a known smile; no network"),
}

CHAIN_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String,
    "expiry": pl.Date,
    "strike": pl.Float64,
    "right": pl.String,  # "call" or "put"
    "contract": pl.String,
    "bid": pl.Float64,
    "ask": pl.Float64,
    "last": pl.Float64,
    "volume": pl.Float64,
    "open_interest": pl.Float64,
    "source_iv": pl.Float64,  # annual decimal
    "source_delta": pl.Float64,
    "source_gamma": pl.Float64,
    "source_theta": pl.Float64,  # per calendar day
    "source_vega": pl.Float64,  # per volatility point
    "source_rho": pl.Float64,  # per rate point
    "quote_time": pl.Datetime("us", "UTC"),
    "source": pl.String,
}


class ChainUnavailable(RuntimeError):
    """The source lists no options for the ticker (not yet listed, or not optionable)."""


@dataclass(frozen=True)
class ChainSnapshot:
    """One fetch of a chain: the contracts, the underlying price and the fetch's timing.

    ``fetched_at`` is when the fetch finished (UTC); ``load_seconds`` how long it took;
    ``latest_quote`` the newest quote or trade time in the frame, which shows how stale
    the source's quotes are. ``priced_from`` is ``"quotes"`` for a fetch as returned, or
    ``"closing trades"`` for the after-hours view of
    :func:`markets_workbench.options.quality.closing_trades`.
    """

    ticker: str
    frame: pl.DataFrame
    underlying: float
    fetched_at: datetime
    load_seconds: float
    source: str
    latest_quote: datetime | None = None
    priced_from: str = "quotes"

    @property
    def label(self) -> str:
        return SOURCES[self.source].label

    @property
    def delay_note(self) -> str:
        return SOURCES[self.source].delay_note


def empty_chain() -> pl.DataFrame:
    """A chain with no contracts, in :data:`CHAIN_SCHEMA`."""
    return pl.DataFrame(schema=CHAIN_SCHEMA)


def finite(value) -> float | None:
    """``value`` as a float, or None when it is missing, not a number or not finite."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def finish(
    ticker: str, rows: list[dict], underlying: float, started: float, source: str
) -> ChainSnapshot:
    """Wrap fetched rows: stamp the fetch time, its duration since ``started`` (a
    :func:`time.perf_counter` reading) and the newest quote time."""
    frame = pl.DataFrame(rows, schema=CHAIN_SCHEMA) if rows else empty_chain()
    return ChainSnapshot(
        ticker=ticker,
        frame=frame,
        underlying=underlying,
        fetched_at=datetime.now(UTC),
        load_seconds=time.perf_counter() - started,
        source=source,
        latest_quote=frame.get_column("quote_time").max() if rows else None,
    )
