"""Implied volatility, greeks and term-structure summaries of an option chain (pure).

:func:`enrich` solves each contract's implied volatility from its bid-ask mid
and computes the greeks with :mod:`markets_workbench.options.pricing`, whatever the source.
:func:`term_structure` and :func:`summary` reduce a priced chain to one row per expiry and
one headline row. The fetch itself lives in :mod:`markets_workbench.options.sources`.

Conventions (``docs/explanation/methodology.md`` section on option chains):

- Moneyness and "at the money" are measured against the forward F = S e^((r-q)T), so a
  strike is out of the money for the cheaper side of put-call forward parity.
- Each strike's greeks use one volatility, the out-of-the-money contract's IV
  (``strike_iv``), for the call and the put alike: European prices at a common volatility
  satisfy put-call parity, and deep in-the-money quotes are wide and carry early-exercise
  value.
- The 25-delta risk reversal is call IV minus put IV, in volatility points; negative means
  puts are priced richer.
- The expected move is the at-the-money straddle over spot, the move either way that
  breaks a long straddle even; under the model it is about 0.8 of the one-standard-deviation
  move IV x sqrt(days / 365), shown beside it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from typing import Literal

import numpy as np
import polars as pl

from markets_workbench.options import pricing
from markets_workbench.options.snapshot import ChainSnapshot

RateFn = Callable[[float], float]
#: A continuous dividend yield, or "parity" to back one out of each expiry's quotes.
DividendYield = float | Literal["parity"]

#: The 30-day constant-maturity point of the headline IV.
CONSTANT_MATURITY_DAYS = 30
#: Delta of the risk reversal wings.
WING_DELTA = 0.25
#: Expiries drawn by default (the smile on the page), in days.
DEFAULT_EXPIRY_DAYS = (7, 30, 90, 365)
GREEKS = ("delta", "gamma", "vega", "theta", "rho")
#: The widest bid-ask spread, as a share of the mid, that still prices a contract. A wider
#: quote (bid 0.05, ask 0.20, say) says little about value, so it gets no implied volatility.
MAX_SPREAD = 0.50

#: Columns :func:`enrich` adds.
ENRICHED_COLUMNS: dict[str, pl.DataType] = {
    "mid": pl.Float64,
    "spread_pct": pl.Float64,
    "usable": pl.Boolean,
    "years": pl.Float64,
    "days": pl.Float64,
    "rate": pl.Float64,
    "dividend_yield": pl.Float64,
    "forward": pl.Float64,
    "log_moneyness": pl.Float64,
    "otm": pl.Boolean,
    "iv": pl.Float64,
    "strike_iv": pl.Float64,
    **{g: pl.Float64 for g in GREEKS},
}

#: The per-expiry term structure :func:`term_structure` returns.
TERM_SCHEMA: dict[str, pl.DataType] = {
    "expiry": pl.Date,
    "days": pl.Float64,
    "atm_iv": pl.Float64,
    "risk_reversal_25d": pl.Float64,
    "straddle": pl.Float64,
    "expected_move_pct": pl.Float64,
    "one_sd_move_pct": pl.Float64,
    "parity_q": pl.Float64,
    "call_volume": pl.Float64,
    "put_volume": pl.Float64,
    "call_oi": pl.Float64,
    "put_oi": pl.Float64,
}

#: One priced chain's headline row (:func:`summary`).
SUMMARY_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String,
    "fetched_at": pl.Datetime("us", "UTC"),
    "source": pl.String,
    "underlying": pl.Float64,
    "expiries": pl.Int64,
    "contracts": pl.Int64,
    "atm_iv_30d": pl.Float64,
    "front_expiry": pl.Date,
    "front_atm_iv": pl.Float64,
    "front_expected_move_pct": pl.Float64,
    "front_one_sd_move_pct": pl.Float64,
    "risk_reversal_25d_30d": pl.Float64,
    "put_call_volume": pl.Float64,
    "put_call_oi": pl.Float64,
    "total_volume": pl.Float64,
    "total_oi": pl.Float64,
}


# ---------------------------------------------------------------------------- pricing
def mid_price() -> pl.Expr:
    """The bid-ask midpoint when both sides are quoted (bid above zero, ask at or above
    the bid); null otherwise."""
    bid, ask = pl.col("bid"), pl.col("ask")
    return pl.when((bid > 0) & (ask >= bid)).then((bid + ask) / 2)


def usable_quote() -> pl.Expr:
    """True for a two-sided quote whose spread is at most :data:`MAX_SPREAD` of its mid: the
    quotes the page and the history price from."""
    spread = (pl.col("ask") - pl.col("bid")) / mid_price()
    return (mid_price().is_not_null() & (spread <= MAX_SPREAD)).fill_null(False)


def rate_from_curve(spots, default: float = pricing.DEFAULT_RATE) -> RateFn | float:
    """The continuous rate at each expiry from a Treasury
    :class:`~markets_workbench.fixed_income.curve.SpotCurve` (semiannual spots), or the flat
    ``default`` when there is no curve."""
    if spots is None:
        return default
    return lambda t: pricing.continuous_rate(spots.spot(max(t, 1 / pricing.DAYS_PER_YEAR)))


def _pairs(frame: pl.DataFrame) -> pl.DataFrame:
    """Call and put mids side by side at each expiry and strike where both have a usable
    quote."""
    keep = ["expiry", "strike", "years", "rate", *(c for c in ("forward",) if c in frame.columns)]
    quoted = frame.filter(pl.col("usable"))
    calls = quoted.filter(pl.col("right") == "call").select(*keep, pl.col("mid").alias("call_mid"))
    puts = quoted.filter(pl.col("right") == "put").select(
        "expiry", "strike", pl.col("mid").alias("put_mid")
    )
    return calls.join(puts, on=["expiry", "strike"])


def _nearest_pair(pairs: pl.DataFrame, reference: pl.Expr) -> pl.DataFrame:
    """Per expiry, the pair whose strike is nearest ``reference`` (ties: the lower strike)."""
    return (
        pairs.with_columns((pl.col("strike") - reference).abs().alias("_gap"))
        .sort("expiry", "_gap", "strike")
        .group_by("expiry", maintain_order=True)
        .first()
        .drop("_gap")
    )


def _parity_yield(frame: pl.DataFrame, spot: float) -> pl.DataFrame:
    """[expiry, parity_q]: the yield put-call parity implies at the quoted pair nearest the
    spot (the forward is unknown until the yield is)."""
    near = _nearest_pair(_pairs(frame), pl.lit(spot))
    q = pricing.implied_q(
        near.get_column("call_mid").to_numpy(),
        near.get_column("put_mid").to_numpy(),
        spot,
        near.get_column("strike").to_numpy(),
        near.get_column("years").to_numpy(),
        near.get_column("rate").to_numpy(),
    )
    return near.select("expiry").with_columns(pl.Series("parity_q", q).fill_nan(None))


def enrich(
    snapshot: ChainSnapshot,
    *,
    rate: RateFn | float = pricing.DEFAULT_RATE,
    dividend_yield: DividendYield = 0.0,
) -> ChainSnapshot:
    """Add our mid, IV and greeks to every contract.

    ``rate`` is a continuously compounded annual rate, or a function of years to expiry
    giving one (:func:`rate_from_curve`). ``dividend_yield`` is a continuous annual yield,
    or ``"parity"`` to take each expiry's from put-call parity at the quoted pair nearest
    the spot (zero where an expiry has no pair); on a newly listed stock that mostly
    measures the cost of borrowing it.

    The mid is the bid-ask midpoint when both sides are quoted (bid above zero, ask at or
    above the bid), and ``spread_pct`` the spread over it. Only a ``usable`` quote, one
    whose spread is at most :data:`MAX_SPREAD` of the mid, gets an ``iv``; parity pairs
    and the straddle use usable quotes too. ``strike_iv`` is the strike's
    out-of-the-money IV, shared by its call and put, and the greeks use it; a strike whose
    out-of-the-money contract has no IV falls back to the contract's own. Expired contracts
    (no time left) are dropped, and so is any second contract at the same expiry, strike and
    side: the sources return one standard contract each, and a duplicate would make the
    call-put pairing many-to-many.
    """
    frame = snapshot.frame.unique(["expiry", "strike", "right"], keep="first", maintain_order=True)
    if frame.is_empty():
        return replace(
            snapshot,
            frame=frame.with_columns(pl.lit(None, d).alias(c) for c, d in ENRICHED_COLUMNS.items()),
        )
    s = snapshot.underlying
    expiries = frame.get_column("expiry").unique().to_list()
    years = {e: pricing.year_fraction(snapshot.fetched_at, e) for e in expiries}
    rate_of = rate if callable(rate) else (lambda _t, _r=float(rate): _r)
    rates = {e: float(rate_of(t)) for e, t in years.items()}

    frame = frame.with_columns(
        mid_price().alias("mid"),
        ((pl.col("ask") - pl.col("bid")) / mid_price()).alias("spread_pct"),
        usable_quote().alias("usable"),
        pl.col("expiry").replace_strict(years, return_dtype=pl.Float64).alias("years"),
        pl.col("expiry").replace_strict(rates, return_dtype=pl.Float64).alias("rate"),
    ).filter(pl.col("years") > 0)

    if dividend_yield == "parity":
        frame = (
            frame.join(_parity_yield(frame, s), on="expiry", how="left", maintain_order="left")
            .with_columns(pl.col("parity_q").fill_null(0.0).alias("dividend_yield"))
            .drop("parity_q")
        )
    else:
        frame = frame.with_columns(pl.lit(float(dividend_yield)).alias("dividend_yield"))

    frame = frame.with_columns(
        (pl.col("years") * pricing.DAYS_PER_YEAR).alias("days"),
        (s * ((pl.col("rate") - pl.col("dividend_yield")) * pl.col("years")).exp()).alias("forward"),
    ).with_columns(
        (pl.col("strike") / pl.col("forward")).log().alias("log_moneyness"),
        pl.when(pl.col("right") == "call")
        .then(pl.col("strike") >= pl.col("forward"))
        .otherwise(pl.col("strike") < pl.col("forward"))
        .alias("otm"),
    )

    def column(name: str) -> np.ndarray:
        return frame.get_column(name).fill_null(np.nan).to_numpy()

    is_call = (frame.get_column("right") == "call").to_numpy()
    inputs = (s, column("strike"), column("years"), column("rate"), column("dividend_yield"))
    price = frame.select(pl.when(pl.col("usable")).then(pl.col("mid"))).to_series()
    iv = pricing.implied_vol(price.fill_null(np.nan).to_numpy(), *inputs, is_call)
    frame = frame.with_columns(pl.Series("iv", iv).fill_nan(None))
    otm_iv = (
        frame.filter(pl.col("otm") & pl.col("iv").is_not_null())
        .group_by("expiry", "strike")
        .agg(pl.col("iv").first().alias("strike_iv"))
    )
    # Left order kept, one row per contract, so the arrays above still line up.
    frame = frame.join(
        otm_iv, on=["expiry", "strike"], how="left", maintain_order="left"
    ).with_columns(pl.coalesce("strike_iv", "iv").alias("strike_iv"))
    g = pricing.greeks(*inputs, column("strike_iv"), is_call)
    frame = frame.with_columns(pl.Series(name, g[name]).fill_nan(None) for name in GREEKS)
    return replace(snapshot, frame=frame.sort("expiry", "strike", "right"))


# ---------------------------------------------------------------------------- term structure
def term_structure(snapshot: ChainSnapshot) -> pl.DataFrame:
    """One row per expiry of an enriched snapshot, in :data:`TERM_SCHEMA`.

    ``atm_iv``: IV at the forward, linear in log-moneyness between the nearest
    out-of-the-money contracts on each side (one side alone when the other has none).
    ``risk_reversal_25d``: call IV less put IV at the out-of-the-money contracts whose
    deltas are nearest +0.25 and -0.25. ``straddle``: call plus put mid at the quoted strike
    nearest the forward; ``expected_move_pct`` is it over spot and ``one_sd_move_pct`` is
    ``atm_iv`` x sqrt(days / 365). ``parity_q``: the parity yield (:func:`enrich`). Volume
    and open interest are summed by side, a null counting as zero.
    """
    frame = snapshot.frame
    if frame.is_empty() or "iv" not in frame.columns:
        return pl.DataFrame(schema=TERM_SCHEMA)
    s = snapshot.underlying
    lm = pl.col("log_moneyness")
    otm = pl.col("otm") & pl.col("iv").is_not_null()
    below, above = otm & (lm < 0), otm & (lm >= 0)

    def wing(right: str, target: float) -> pl.Expr:
        mask = otm & (pl.col("right") == right)
        return (
            pl.col("iv").filter(mask).sort_by((pl.col("delta").filter(mask) - target).abs()).first()
        )

    def side(column: str, right: str) -> pl.Expr:
        return pl.col(column).filter(pl.col("right") == right).sum().cast(pl.Float64)

    per_expiry = frame.group_by("expiry").agg(
        pl.col("days").first(),
        lm.filter(below).max().alias("x0"),
        pl.col("iv").filter(below).sort_by(lm.filter(below)).last().alias("y0"),
        lm.filter(above).min().alias("x1"),
        pl.col("iv").filter(above).sort_by(lm.filter(above)).first().alias("y1"),
        (wing("call", WING_DELTA) - wing("put", -WING_DELTA)).alias("risk_reversal_25d"),
        side("volume", "call").alias("call_volume"),
        side("volume", "put").alias("put_volume"),
        side("open_interest", "call").alias("call_oi"),
        side("open_interest", "put").alias("put_oi"),
    )
    x0, y0, x1, y1 = pl.col("x0"), pl.col("y0"), pl.col("x1"), pl.col("y1")
    atm_iv = (
        pl.when(x0.is_null())
        .then(y1)
        .when(x1.is_null())
        .then(y0)
        .otherwise(y0 + (y1 - y0) * (0.0 - x0) / (x1 - x0))
    )
    straddle = _nearest_pair(_pairs(frame), pl.col("forward")).select(
        "expiry", (pl.col("call_mid") + pl.col("put_mid")).alias("straddle")
    )
    return (
        per_expiry.with_columns(atm_iv.alias("atm_iv"))
        .join(straddle, on="expiry", how="left")
        .join(_parity_yield(frame, s), on="expiry", how="left")
        .with_columns(
            (pl.col("straddle") / s).alias("expected_move_pct"),
            (pl.col("atm_iv") * (pl.col("days") / pricing.DAYS_PER_YEAR).sqrt()).alias(
                "one_sd_move_pct"
            ),
        )
        .select(list(TERM_SCHEMA))
        .cast(TERM_SCHEMA)
        .sort("expiry")
    )


def constant_maturity_iv(term: pl.DataFrame, days: float = CONSTANT_MATURITY_DAYS) -> float | None:
    """At-the-money IV at ``days``, interpolated linearly in total variance (sigma^2 T)
    between the two bracketing expiries; flat beyond the first and last."""
    usable = term.filter(pl.col("atm_iv").is_not_null() & (pl.col("days") > 0)).sort("days")
    if usable.is_empty():
        return None
    d = usable.get_column("days").to_numpy()
    v = usable.get_column("atm_iv").to_numpy()
    if days <= d[0]:
        return float(v[0])
    if days >= d[-1]:
        return float(v[-1])
    variance = float(np.interp(days, d, v * v * d))
    return math.sqrt(variance / days) if variance > 0 else None


def nearest_expiry(term: pl.DataFrame, days: float, *, column: str = "atm_iv") -> date | None:
    """The expiry nearest ``days`` among those where ``column`` is known (ties: the
    sooner); None when there is none. The page picks its expiries here."""
    usable = term.filter(pl.col(column).is_not_null())
    if usable.is_empty():
        return None
    return (
        usable.with_columns((pl.col("days") - days).abs().alias("_gap"))
        .sort("_gap", "days")
        .item(0, "expiry")
    )


def default_expiries(term: pl.DataFrame, days: tuple[float, ...] = DEFAULT_EXPIRY_DAYS) -> list:
    """The expiries nearest each of ``days``, without repeats, in that order."""
    picks = (nearest_expiry(term, d) for d in days)
    return list(dict.fromkeys(p for p in picks if p is not None))


def summary(snapshot: ChainSnapshot, term: pl.DataFrame | None = None) -> dict:
    """The headline row of an enriched snapshot: a dict keyed as :data:`SUMMARY_SCHEMA`.

    A dict rather than a frame by design: it is one record that the page's cards and
    :mod:`markets_workbench.options.history` read field by field; the history
    stores it as a frame (``HISTORY_SCHEMA``).

    The front expiry is the first with an at-the-money IV; the risk reversal is the one of
    the expiry nearest 30 days that has one (not interpolated); the put-call ratios are put
    totals over call totals, null when the call total is zero.
    """
    term = term_structure(snapshot) if term is None else term
    front = term.filter(pl.col("atm_iv").is_not_null()).head(1)
    rr_expiry = nearest_expiry(term, CONSTANT_MATURITY_DAYS, column="risk_reversal_25d")
    rr = term.clear() if rr_expiry is None else term.filter(pl.col("expiry") == rr_expiry)
    totals = term.select(pl.col("call_volume", "put_volume", "call_oi", "put_oi").sum())

    def first(frame: pl.DataFrame, column: str):
        return None if frame.is_empty() else frame.item(0, column)

    def ratio(put: str, call: str) -> float | None:
        calls = first(totals, call) or 0.0
        return None if calls <= 0 else first(totals, put) / calls

    frame = snapshot.frame
    return {
        "ticker": snapshot.ticker,
        "fetched_at": snapshot.fetched_at,
        "source": snapshot.source,
        "underlying": snapshot.underlying,
        "expiries": term.height,
        "contracts": frame.height,
        "atm_iv_30d": constant_maturity_iv(term),
        "front_expiry": first(front, "expiry"),
        "front_atm_iv": first(front, "atm_iv"),
        "front_expected_move_pct": first(front, "expected_move_pct"),
        "front_one_sd_move_pct": first(front, "one_sd_move_pct"),
        "risk_reversal_25d_30d": first(rr, "risk_reversal_25d"),
        "put_call_volume": ratio("put_volume", "call_volume"),
        "put_call_oi": ratio("put_oi", "call_oi"),
        "total_volume": float(frame.get_column("volume").sum() or 0.0),
        "total_oi": float(frame.get_column("open_interest").sum() or 0.0),
    }
