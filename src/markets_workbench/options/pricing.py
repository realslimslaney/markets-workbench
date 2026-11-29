"""Black-Scholes-Merton prices, greeks and implied volatility on numpy arrays (pure).

European options on a stock paying a continuous dividend yield ``q``
(Hull, Options, Futures, and Other Derivatives, the model with a dividend yield):

    d1 = (ln(S/K) + (r - q + sigma^2/2) T) / (sigma sqrt(T)),  d2 = d1 - sigma sqrt(T)
    call = S e^(-qT) N(d1) - K e^(-rT) N(d2)
    put  = K e^(-rT) N(-d2) - S e^(-qT) N(-d1)

Rates and yields are continuously compounded annual decimals and ``T`` is in years. Every
function broadcasts over numpy arrays, so a whole chain is priced in one call; ``is_call``
is a boolean array (True for calls). The normal CDF is ``0.5 * erfc(-x / sqrt(2))`` from the
standard library, so there is no scipy dependency.

Units of the greeks, as the page shows them:

- delta: per $1 of the underlying
- gamma: change in delta per $1 of the underlying
- vega: per volatility point (sigma moves by 0.01)
- theta: per calendar day (the annual theta divided by 365)
- rho: per rate point (r moves by 0.01)

US single-stock options are American. A European model prices a call on a stock that pays
no dividend exactly, since such a call is never worth exercising early. A put can be worth
exercising early whether or not the stock pays a dividend, and so can a call just before
one, so those contracts carry a premium the model leaves out and their implied volatility
reads high when they are deep in the money. The smile and the surface therefore use
out-of-the-money contracts only (see :func:`markets_workbench.options.chains.enrich`).

Times: an aware ``datetime`` is used as given; a naive one is read as UTC, the zone every
fetch is stamped in (:func:`as_utc`).
"""

from __future__ import annotations

import math
from datetime import UTC, date, datetime, time
from zoneinfo import ZoneInfo

import numpy as np

EASTERN = ZoneInfo("America/New_York")
#: Listed equity options stop trading at 16:00 Eastern on the expiry date.
EXPIRY_TIME = time(16, 0)
DAYS_PER_YEAR = 365.0
#: The flat risk-free rate used when no Treasury curve is available.
DEFAULT_RATE = 0.04
#: Bracket for the implied volatility solver, in annual decimals.
SIGMA_LOW = 1e-4
SIGMA_HIGH = 5.0
#: Price tolerance of the solver, in dollars per share.
PRICE_TOL = 1e-10
NEWTON_STEPS = 50
BISECTION_STEPS = 200

_erfc = np.vectorize(math.erfc, otypes=[float])
_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def as_utc(moment: datetime) -> datetime:
    """``moment`` in UTC; a naive ``datetime`` is taken to be UTC already."""
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


def norm_cdf(x: np.ndarray | float) -> np.ndarray:
    """Standard normal CDF, elementwise."""
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / _SQRT2)


def norm_pdf(x: np.ndarray | float) -> np.ndarray:
    """Standard normal density, elementwise."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / _SQRT2PI


def _arrays(*values, is_call=None) -> list[np.ndarray]:
    """Broadcast the numeric inputs (and ``is_call``, last, when given) to one shape."""
    arrays = [np.asarray(v, dtype=float) for v in values]
    if is_call is not None:
        arrays.append(np.asarray(is_call, dtype=bool))
    return np.broadcast_arrays(*arrays)


def _d1_d2(s, k, t, r, q, sigma) -> tuple[np.ndarray, np.ndarray]:
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_t = sigma * np.sqrt(t)
        d1 = (np.log(s / k) + (r - q + 0.5 * sigma * sigma) * t) / vol_t
    return d1, d1 - vol_t


def _vega_per_unit(s, t, q, d1) -> np.ndarray:
    """dPrice/dsigma per unit of sigma, the same for a call and a put."""
    return s * np.exp(-q * t) * norm_pdf(d1) * np.sqrt(t)


def bsm_price(s, k, t, r, q, sigma, is_call) -> np.ndarray:
    """Black-Scholes-Merton price of a call (``is_call`` True) or a put, per share."""
    s, k, t, r, q, sigma, is_call = _arrays(s, k, t, r, q, sigma, is_call=is_call)
    d1, d2 = _d1_d2(s, k, t, r, q, sigma)
    disc_s = s * np.exp(-q * t)
    disc_k = k * np.exp(-r * t)
    call = disc_s * norm_cdf(d1) - disc_k * norm_cdf(d2)
    put = disc_k * norm_cdf(-d2) - disc_s * norm_cdf(-d1)
    return np.where(is_call, call, put)


def greeks(s, k, t, r, q, sigma, is_call) -> dict[str, np.ndarray]:
    """Delta, gamma, vega, theta and rho in the units of the module docstring.

    All five are the standard closed forms of the model (Hull).
    """
    s, k, t, r, q, sigma, is_call = _arrays(s, k, t, r, q, sigma, is_call=is_call)
    d1, d2 = _d1_d2(s, k, t, r, q, sigma)
    eq, er = np.exp(-q * t), np.exp(-r * t)
    pdf = norm_pdf(d1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sqrt_t = np.sqrt(t)
        gamma = eq * pdf / (s * sigma * sqrt_t)
        decay = -s * eq * pdf * sigma / (2 * sqrt_t)
    call_theta = decay - r * k * er * norm_cdf(d2) + q * s * eq * norm_cdf(d1)
    put_theta = decay + r * k * er * norm_cdf(-d2) - q * s * eq * norm_cdf(-d1)
    return {
        "delta": np.where(is_call, eq * norm_cdf(d1), -eq * norm_cdf(-d1)),
        "gamma": gamma,
        "vega": _vega_per_unit(s, t, q, d1) / 100,
        "theta": np.where(is_call, call_theta, put_theta) / DAYS_PER_YEAR,
        "rho": np.where(is_call, k * t * er * norm_cdf(d2), -k * t * er * norm_cdf(-d2)) / 100,
    }


def no_arbitrage_bounds(s, k, t, r, q, is_call) -> tuple[np.ndarray, np.ndarray]:
    """Bounds on a European price, the range the model price spans as sigma runs from zero
    to infinity.

    Lower: intrinsic value on the discounted forward. Upper: the discounted underlying for
    a call, the discounted strike for a put; tighter than the general no-arbitrage caps
    (S and X), which also hold for American options.
    """
    s, k, t, r, q, is_call = _arrays(s, k, t, r, q, is_call=is_call)
    disc_s, disc_k = s * np.exp(-q * t), k * np.exp(-r * t)
    lower = np.where(is_call, np.maximum(disc_s - disc_k, 0.0), np.maximum(disc_k - disc_s, 0.0))
    upper = np.where(is_call, disc_s, disc_k)
    return lower, upper


def implied_vol(price, s, k, t, r, q, is_call) -> np.ndarray:
    """Volatility that reprices ``price``; NaN where it cannot.

    Newton steps on vega, kept inside a bracket on sigma in [:data:`SIGMA_LOW`,
    :data:`SIGMA_HIGH`] that shrinks with each evaluation, then bisection for the contracts
    Newton leaves unconverged (the pattern of
    :func:`markets_workbench.fixed_income.bond.yield_from_price`). NaN when an input is
    missing or not positive, when the price sits on or outside the no-arbitrage bounds, or
    when the bracket does not hold the price.
    """
    price, s, k, t, r, q, is_call = _arrays(price, s, k, t, r, q, is_call=is_call)
    lower, upper = no_arbitrage_bounds(s, k, t, r, q, is_call)
    with np.errstate(invalid="ignore"):
        valid = (
            np.isfinite(price)
            & np.isfinite(s)
            & np.isfinite(k)
            & np.isfinite(t)
            & (s > 0)
            & (k > 0)
            & (t > 0)
            & (price > lower)
            & (price < upper)
        )
    out = np.full(price.shape, np.nan)
    if not valid.any():
        return out
    idx = np.flatnonzero(valid.ravel())
    p = price.ravel()[idx]
    s_, k_, t_, r_, q_ = (a.ravel()[idx] for a in (s, k, t, r, q))
    args = (s_, k_, t_, r_, q_)
    call = is_call.ravel()[idx]

    lo = np.full(p.shape, SIGMA_LOW)
    hi = np.full(p.shape, SIGMA_HIGH)
    bracketed = (bsm_price(*args, lo, call) <= p) & (bsm_price(*args, hi, call) >= p)

    sigma = np.full(p.shape, 0.3)
    done = ~bracketed
    for _ in range(NEWTON_STEPS):
        if done.all():
            break
        diff = bsm_price(*args, sigma, call) - p
        done |= np.abs(diff) < PRICE_TOL
        # The price rises with sigma: a positive difference means sigma is too high.
        hi = np.where(~done & (diff > 0), sigma, hi)
        lo = np.where(~done & (diff < 0), sigma, lo)
        d1, _ = _d1_d2(s_, k_, t_, r_, q_, sigma)
        # Far from the money vega underflows; the step then leaves the bracket and the
        # bracket's midpoint is used instead.
        with np.errstate(all="ignore"):
            step = sigma - diff / _vega_per_unit(s_, t_, q_, d1)
        inside = np.isfinite(step) & (step > lo) & (step < hi)
        sigma = np.where(done, sigma, np.where(inside, step, 0.5 * (lo + hi)))

    left = bracketed & (np.abs(bsm_price(*args, sigma, call) - p) >= PRICE_TOL)
    for _ in range(BISECTION_STEPS):
        if not left.any():
            break
        mid = 0.5 * (lo + hi)
        diff = bsm_price(*args, mid, call) - p
        hi = np.where(left & (diff > 0), mid, hi)
        lo = np.where(left & (diff <= 0), mid, lo)
        sigma = np.where(left, mid, sigma)
        left &= (hi - lo) > 1e-12

    out.ravel()[idx] = np.where(bracketed, sigma, np.nan)
    return out


def year_fraction(as_of: datetime, expiry: date) -> float:
    """Calendar years from ``as_of`` to 16:00 Eastern on ``expiry`` (zero once past)."""
    close = datetime.combine(expiry, EXPIRY_TIME, tzinfo=EASTERN)
    seconds = (close - as_utc(as_of)).total_seconds()
    return max(seconds, 0.0) / (DAYS_PER_YEAR * 86_400)


def continuous_rate(semiannual: float) -> float:
    """Continuously compounded equivalent of a semiannual bond-equivalent rate:
    e^r = (1 + z/2)^2."""
    return 2.0 * math.log1p(semiannual / 2.0)


def implied_q(call, put, s, k, t, r) -> np.ndarray:
    """Dividend yield from put-call parity with a carry yield, elementwise:
    C - P = S e^(-qT) - K e^(-rT).

    NaN where an input is missing or the parity leaves no positive discounted spot. Early
    exercise biases it on American contracts, so callers use it only near the money.
    """
    call, put, s, k, t, r = _arrays(call, put, s, k, t, r)
    with np.errstate(all="ignore"):
        disc_spot = call - put + k * np.exp(-r * t)
        q = -np.log(disc_spot / s) / t
    return np.where(np.isfinite(q) & (disc_spot > 0) & (s > 0) & (t > 0), q, np.nan)
