"""Synthetic option chains priced from a known smile, for tests and offline demos.

:func:`snapshot` has bid and ask symmetric around the model price, so the recovered implied
volatility is known exactly. :func:`noisy_snapshot` has wide, skewed, rounded quotes and
zero bids across many expiries, like a real chain.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from markets_workbench.options import pricing
from markets_workbench.options.snapshot import CHAIN_SCHEMA, ChainSnapshot

SPOT = 100.0
RATE = 0.04
#: 15:00 Eastern on a Wednesday (20:00 UTC in November).
FETCHED = datetime(2026, 11, 18, 20, 0, tzinfo=UTC)
EXPIRY_DAYS = (7, 30, 91)
STRIKES = tuple(float(k) for k in range(70, 135, 5))


def smile(log_moneyness: float, years: float) -> float:
    """A downward skew with curvature, a little lower further out."""
    return 0.45 - 0.15 * log_moneyness + 0.30 * log_moneyness**2 - 0.05 * years


def expiries(fetched: datetime = FETCHED, days: Sequence[int] = EXPIRY_DAYS) -> list[date]:
    """Expiry dates ``days`` after the Eastern-time date of ``fetched``."""
    base = fetched.astimezone(pricing.EASTERN).date()
    return [base + timedelta(days=d) for d in days]


def _row(expiry, k, right, bid, ask, price, sigma, fetched, source, volume, oi) -> dict:
    return {
        "ticker": "TEST",
        "expiry": expiry,
        "strike": k,
        "right": right,
        "contract": f"TEST{expiry:%y%m%d}{right[0].upper()}{int(k * 1000):08d}",
        "bid": bid,
        "ask": ask,
        "last": price,
        "volume": volume,
        "open_interest": oi,
        "source_iv": sigma,
        "quote_time": fetched,
        "source": source,
    }


def chain_frame(
    *,
    fetched: datetime = FETCHED,
    spot: float = SPOT,
    rate: float = RATE,
    source: str = "yfinance",
    days: Sequence[int] = EXPIRY_DAYS,
    strikes: Sequence[float] = STRIKES,
    noise: np.random.Generator | None = None,
) -> pl.DataFrame:
    """Every strike and expiry, both sides. Without ``noise`` bid and ask sit symmetric
    around the model price (the mid is the model price); with it the spread is wide and
    skewed, quotes are rounded to the cent and far wings lose their bid."""
    rows = []
    for expiry in expiries(fetched, days):
        t = pricing.year_fraction(fetched, expiry)
        forward = spot * math.exp(rate * t)
        for k in strikes:
            sigma = smile(math.log(k / forward), t)
            for right in ("call", "put"):
                price = float(pricing.bsm_price(spot, k, t, rate, 0.0, sigma, right == "call"))
                if noise is None:
                    bid, ask = price * 0.98 - 0.005, price * 1.02 + 0.005
                else:
                    half = price * noise.uniform(0.005, 0.04) + 0.01
                    skew = noise.uniform(-0.5, 0.5) * half
                    bid, ask = round(max(price - half + skew, 0.0), 2), round(price + half + skew, 2)
                volume = 10.0 if right == "call" else 8.0
                oi = 100.0 if right == "call" else 120.0
                rows.append(
                    _row(expiry, k, right, bid, ask, price, sigma, fetched, source, volume, oi)
                )
    return pl.DataFrame(rows, schema=CHAIN_SCHEMA)


def snapshot(
    *, fetched: datetime = FETCHED, spot: float = SPOT, source: str = "yfinance", **kwargs
) -> ChainSnapshot:
    """The :func:`chain_frame` of the ticker TEST as a snapshot fetched at ``fetched``, with
    the underlying at ``spot``. Other keywords go to :func:`chain_frame`."""
    return ChainSnapshot(
        ticker="TEST",
        frame=chain_frame(fetched=fetched, spot=spot, source=source, **kwargs),
        underlying=spot,
        fetched_at=fetched,
        load_seconds=1.25,
        source=source,
        latest_quote=fetched,
    )


#: Days to expiry of the noisy chain: weeklies to two years.
NOISY_DAYS = (1, 2, 6, 9, 14, 21, 30, 44, 65, 93, 156, 247, 366, 765)


def noisy_snapshot(seed: int = 0) -> ChainSnapshot:
    """A snapshot over :data:`NOISY_DAYS` and strikes 40 to 192.5 in steps of 2.5, with the
    wide, skewed, rounded quotes of a real chain; ``seed`` fixes the noise."""
    strikes = tuple(float(k) for k in np.arange(40.0, 195.0, 2.5))
    return snapshot(days=NOISY_DAYS, strikes=strikes, noise=np.random.default_rng(seed))
