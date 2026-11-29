"""How far an option chain's quotes can be trusted, and an after-hours view from the
closing trades (pure).

A quote is usable when both sides are quoted and the spread is at most
:data:`~markets_workbench.options.chains.MAX_SPREAD` of the mid
(:func:`~markets_workbench.options.chains.usable_quote`); only usable quotes are priced.
:func:`assess` grades a priced chain on the contracts near the money, where the smile,
at-the-money IV and the headline numbers come from:

- **not reliable**: under :data:`USABLE_SHARE` of the near-the-money contracts have a usable
  quote, or one side (calls or puts) is almost unquoted (under :data:`SIDE_SHARE`), so half
  of the smile is missing;
- **use with care**: under :data:`RELIABLE_SHARE` usable, a median spread above
  :data:`WIDE_MEDIAN_SPREAD` of the mid, or prices taken from closing trades;
- **reliable**: otherwise.

Yahoo drops most bids and asks overnight (on 2026-11-19 at 00:30 ET, 0 to 2% of
near-the-money contracts still had a two-sided quote), so a chain fetched after hours is
usually not reliable. :func:`closing_trades` then prices the chain from the trades of the
last :data:`CLOSE_WINDOW` before the 16:00 ET close, and :func:`choose` picks that view
automatically after hours when the quotes are unusable.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime, time, timedelta

import polars as pl

from markets_workbench.options import chains, live, pricing
from markets_workbench.options.snapshot import ChainSnapshot

#: "Near the money": strikes within this share of the spot.
NEAR_BAND = 0.20
#: Shares of the near-the-money contracts with a usable quote for each verdict.
RELIABLE_SHARE = 0.60
USABLE_SHARE = 0.30
#: Below this share of usable quotes on one side, that half of the smile is missing.
SIDE_SHARE = 0.15
#: A median spread above this share of the mid calls for care.
WIDE_MEDIAN_SPREAD = 0.25
#: Trades in this window before the close price the after-hours view. Index ETF options
#: trade to 16:15 ET, so trades up to then count too.
CLOSE_WINDOW = timedelta(minutes=30)
LATE_TRADES = timedelta(minutes=15)
SESSION_CLOSE = time(16, 0)
#: Choices for where prices come from: the page's "Prices from" control.
MODES = ("auto", "quotes", "closing trades")


@dataclass(frozen=True)
class Quality:
    """A verdict on a priced chain and the facts behind it."""

    verdict: str
    reasons: tuple[str, ...]
    near_contracts: int
    near_usable: int
    call_share: float | None
    put_share: float | None
    median_spread: float | None
    priced_from: str = "quotes"

    @property
    def near_share(self) -> float | None:
        """Share of the near-the-money contracts with a usable quote."""
        return None if self.near_contracts == 0 else self.near_usable / self.near_contracts


def _near(spot: float) -> pl.Expr:
    return (pl.col("strike") / spot - 1).abs() <= NEAR_BAND + 1e-9


def assess(priced: ChainSnapshot, *, market_open: bool | None = None) -> Quality:
    """Grade a priced chain (:func:`~markets_workbench.options.chains.enrich`) on its
    near-the-money quotes; ``market_open`` adds a note when the quotes are from a closed
    session."""
    frame = priced.frame
    near = frame.filter(_near(priced.underlying)) if not frame.is_empty() else frame
    reasons: list[str] = []
    if near.is_empty():
        verdict = "not reliable"
        reasons.append(f"no contracts within {NEAR_BAND:.0%} of the spot")
        counts = (0, 0, None, None, None)
    else:
        usable = int(near.get_column("usable").sum())
        calls = near.filter(pl.col("right") == "call").get_column("usable").mean()
        puts = near.filter(pl.col("right") == "put").get_column("usable").mean()
        spread = near.filter(pl.col("usable")).get_column("spread_pct").median()
        share = usable / near.height
        counts = (near.height, usable, calls, puts, spread)
        reasons.append(
            f"{usable} of {near.height} contracts within {NEAR_BAND:.0%} of the spot have a "
            "usable quote"
        )
        # A side with no contracts at all (None) is missing coverage, not a pass.
        thin_sides = [
            name
            for name, side in (("put", puts), ("call", calls))
            if side is None or side < SIDE_SHARE
        ]
        for name, side in (("put", puts), ("call", calls)):
            if side is None:
                reasons.append(
                    f"no {name} contracts near the money, so that side of the smile is missing"
                )
            elif name in thin_sides:
                reasons.append(
                    f"almost no usable {name} quotes near the money, so that side of the smile "
                    "is missing"
                )
        wide = spread is not None and spread > WIDE_MEDIAN_SPREAD
        if wide:
            reasons.append(f"median spread {spread:.0%} of the mid")
        if share < USABLE_SHARE or thin_sides:
            verdict = "not reliable"
        elif share < RELIABLE_SHARE or wide or priced.priced_from != "quotes":
            verdict = "use with care"
        else:
            verdict = "reliable"
    if priced.priced_from == "closing trades":
        reasons.append(
            "priced from trades in the last 30 minutes of the session, so spreads are unknown"
        )
    if market_open is False:
        reasons.append("market closed: prices are from the last session")
    return Quality(verdict, tuple(reasons), *counts, priced_from=priced.priced_from)


#: The per-expiry liquidity table :func:`by_expiry` returns.
LIQUIDITY_SCHEMA: dict[str, pl.DataType] = {
    "expiry": pl.Date,
    "days": pl.Float64,
    "contracts": pl.Int64,
    "usable_share": pl.Float64,
    "near_usable_share": pl.Float64,
    "near_median_spread": pl.Float64,
    "volume": pl.Float64,
    "open_interest": pl.Float64,
    "status": pl.String,
}


def by_expiry(priced: ChainSnapshot) -> pl.DataFrame:
    """One row per expiry: contracts, the share with a usable quote (all, and near the
    money), the median near-the-money spread, volume and open interest, and ``thin`` where
    under :data:`USABLE_SHARE` of the near-the-money contracts are usable."""
    frame = priced.frame
    if frame.is_empty():
        return pl.DataFrame(schema=LIQUIDITY_SCHEMA)
    near = _near(priced.underlying)
    return (
        frame.group_by("expiry")
        .agg(
            pl.col("days").first(),
            pl.len().cast(pl.Int64).alias("contracts"),
            pl.col("usable").mean().alias("usable_share"),
            pl.col("usable").filter(near).mean().alias("near_usable_share"),
            pl.col("spread_pct").filter(near & pl.col("usable")).median().alias("near_median_spread"),
            pl.col("volume").sum(),
            pl.col("open_interest").sum(),
        )
        .with_columns(
            pl.when(pl.col("near_usable_share").fill_null(0.0) < USABLE_SHARE)
            .then(pl.lit("thin"))
            .otherwise(pl.lit("ok"))
            .alias("status")
        )
        .select(list(LIQUIDITY_SCHEMA))
        .cast(LIQUIDITY_SCHEMA)
        .sort("expiry")
    )


def session_close(snapshot: ChainSnapshot) -> datetime | None:
    """16:00 ET on the day of the chain's newest trade or quote, in UTC; None without one."""
    newest = snapshot.frame.get_column("quote_time").max() if not snapshot.frame.is_empty() else None
    if newest is None:
        return None
    day = pricing.as_utc(newest).astimezone(pricing.EASTERN).date()
    return datetime.combine(day, SESSION_CLOSE, tzinfo=pricing.EASTERN).astimezone(UTC)


#: Sources whose ``quote_time`` is the time of the contract's ``last`` trade: Yahoo's
#: lastTradeDate, and OPRA's one-minute bucket that holds the trade. Schwab's is the quote's
#: own update time while its ``last`` may be days old, so a Schwab chain is never priced from
#: closing trades (its quotes stay the view).
TRADE_TIMED_SOURCES = frozenset({"yfinance", "opra", "demo"})


def closing_trades(snapshot: ChainSnapshot) -> ChainSnapshot | None:
    """The chain as it closed: each contract that traded in the :data:`CLOSE_WINDOW`
    before the session close (or up to :data:`LATE_TRADES` after it) is priced at its last
    trade, set as both bid and ask; the rest get no price. Time to expiry runs from the
    close. None when there is no close, no contract traded near it, or the source does not
    time its trades (:data:`TRADE_TIMED_SOURCES`)."""
    if snapshot.source not in TRADE_TIMED_SOURCES:
        return None
    close = session_close(snapshot)
    if close is None:
        return None
    traded = (
        (pl.col("quote_time") >= close - CLOSE_WINDOW)
        & (pl.col("quote_time") <= close + LATE_TRADES)
        & (pl.col("last") > 0)
    ).fill_null(False)
    frame = snapshot.frame.with_columns(
        pl.when(traded).then(pl.col("last")).alias("bid"),
        pl.when(traded).then(pl.col("last")).alias("ask"),
    )
    if frame.get_column("bid").drop_nulls().is_empty():
        return None
    return replace(snapshot, frame=frame, fetched_at=close, priced_from="closing trades")


def quotes_usable(snapshot: ChainSnapshot) -> bool:
    """Whether at least :data:`USABLE_SHARE` of the near-the-money contracts of a fetch, as
    returned, have a usable quote (cheap: no pricing)."""
    frame = snapshot.frame
    if frame.is_empty():
        return False
    near = frame.filter(_near(snapshot.underlying))
    if near.is_empty():
        return False
    return near.select(chains.usable_quote().mean()).item() >= USABLE_SHARE


def choose(snapshot: ChainSnapshot, *, mode: str = "auto", now: datetime) -> ChainSnapshot:
    """The view of a fetch to price: as fetched (``"quotes"``), from its closing trades
    (``"closing trades"``, as fetched when there are none), or ``"auto"``: the quotes while
    the market is open or while they stay usable, else the closing trades."""
    if mode not in MODES:
        raise ValueError(f"unknown prices mode {mode!r}; expected one of {MODES}")
    if mode == "quotes":
        return snapshot
    if mode == "auto" and (live.market_open(now) or quotes_usable(snapshot)):
        return snapshot
    return closing_trades(snapshot) or snapshot
