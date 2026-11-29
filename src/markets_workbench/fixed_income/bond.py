"""Street price/yield and fixed-cash-flow risk measures, without network calls.

Standard street conventions (Fabozzi, Bond Markets, Analysis, and Strategies): dirty
price is sum CF_i/(1+y/f)^t_i, clean subtracts accrued, and yield is the cash-flow
IRR. MacDur = sum(t_i*PV_i)/P/f; ModDur = MacDur/(1+y/f);
convexity = sum(t_i*(t_i+1)*PV_i)/P/(1+y/f)^2/f^2; DV01 = ModDur*dirty*1e-4. Central differences use dirty prices in both denominators.
Callable yield-to-worst compares each contractual redemption; it is not option pricing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date

import polars as pl

from markets_workbench.fixed_income.schedule import (
    Bond,
    CallOption,
    CashFlow,
    _per_100,
    accrued_interest,
    cash_flows,
    next_coupon_date,
    period_fraction,
)

SOURCE = "user"


def _bond_equivalent_yield(yield_: float, frequency: int) -> float:
    """Convert a street yield to semiannual BE yield, preserving annual accumulation."""
    _finite(yield_, "yield")
    if 1 + yield_ / frequency <= 0:
        raise ValueError("yield requires a positive compounding base")
    return (
        yield_ if frequency == 2 else 2 * math.expm1(frequency / 2 * math.log1p(yield_ / frequency))
    )


def _street_yield(bond_equivalent: float, frequency: int) -> float:
    _finite(bond_equivalent, "bond_equivalent")
    if 1 + bond_equivalent / 2 <= 0:
        raise ValueError("bond-equivalent yield requires a positive compounding base")
    return (
        bond_equivalent
        if frequency == 2
        else frequency * math.expm1(2 / frequency * math.log1p(bond_equivalent / 2))
    )


def _finite(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _terms(
    bond: Bond, settlement: date, redemption: CallOption | None = None
) -> tuple[list[CashFlow], list[float]]:
    flows = cash_flows(_per_100(bond), settlement, redemption=redemption)
    if not flows:
        raise ValueError("settlement must precede maturity")
    w = period_fraction(bond, settlement)
    return flows, [i + w for i in range(len(flows))]


def _values(
    flows: Sequence[CashFlow], periods: Sequence[float], yield_: float, frequency: int
) -> list[float]:
    _finite(yield_, "yield")
    if 1 + yield_ / frequency <= 0:
        raise ValueError("yield requires 1 + yield / frequency > 0")
    log_rate = math.log1p(yield_ / frequency)
    values = []
    for flow, period in zip(flows, periods, strict=True):
        try:
            pv = flow.total * math.exp(-period * log_rate)
        except OverflowError:
            pv = math.inf
        values.append(pv)
    return values


@dataclass(frozen=True)
class BondPrice:
    """Dirty/clean quotes and accrued interest per 100 face, with settlement context."""

    dirty: float
    clean: float
    accrued: float
    settlement: date
    next_coupon: date
    period_fraction: float


def price_from_yield(
    bond: Bond, yield_: float, settlement: date, *, redemption: CallOption | None = None
) -> BondPrice:
    """Price per 100 from an annual street yield, optionally to a contractual call."""
    flows, periods = _terms(bond, settlement, redemption)
    dirty = math.fsum(_values(flows, periods, yield_, bond.frequency))
    if not math.isfinite(dirty) or dirty <= 0:
        raise ValueError("yield produces a non-finite or non-positive price")
    accrued = accrued_interest(bond, settlement)
    return BondPrice(
        dirty, dirty - accrued, accrued, settlement, next_coupon_date(bond, settlement), periods[0]
    )


def yield_from_price(
    bond: Bond, clean_price: float, settlement: date, *, redemption: CallOption | None = None
) -> float:
    """Solve annual street yield from a clean quote per 100 in [-0.99, 10.0]."""
    if _finite(clean_price, "clean_price") <= 0:
        raise ValueError("clean_price must be positive")
    flows, periods = _terms(bond, settlement, redemption)
    target = clean_price + accrued_interest(bond, settlement)
    lo, hi = -0.99, 10.0

    def evaluate(y: float) -> float:
        return math.fsum(_values(flows, periods, y, bond.frequency))

    if evaluate(lo) < target or evaluate(hi) > target:
        raise ValueError("yield root is not bracketed in [-0.99, 10.0]")
    y = min(max(bond.coupon_rate, lo), hi)
    for _ in range(50):
        values = _values(flows, periods, y, bond.frequency)
        price = math.fsum(values)
        error = price - target
        if abs(error) <= 1e-10:
            return y
        if error > 0:
            lo = y
        else:
            hi = y
        derivative = -math.fsum(t * pv for t, pv in zip(periods, values, strict=True))
        derivative /= bond.frequency * (1 + y / bond.frequency)
        candidate = y - error / derivative if derivative and math.isfinite(derivative) else math.nan
        if not math.isfinite(candidate) or not lo < candidate < hi:
            break
        y = candidate
    for _ in range(250):
        y = (lo + hi) / 2
        error = evaluate(y) - target
        if abs(error) <= 1e-10:
            return y
        if error > 0:
            lo = y
        else:
            hi = y
    raise ValueError("yield solver did not converge")


def current_yield(bond: Bond, clean_price: float) -> float:
    """Annual coupon per 100 divided by the positive clean quote per 100."""
    if _finite(clean_price, "clean_price") <= 0:
        raise ValueError("clean_price must be positive")
    return _per_100(bond).coupon * bond.frequency / clean_price


@dataclass(frozen=True)
class YieldToWorst:
    """Lowest annual street yield across contractual redemption dates."""

    yield_: float
    date: date
    kind: str


def yields_to_redemption(bond: Bond, clean_price: float, settlement: date) -> pl.DataFrame:
    """Maturity and future-call street yields, with redemption quotes per 100 and source."""
    rows = [
        {
            "date": bond.maturity,
            "kind": "maturity",
            "redemption_price": 100.0,
            "yield": yield_from_price(bond, clean_price, settlement),
            "source": SOURCE,
        }
    ]
    for call in bond.calls:
        if call.date > settlement:
            rows.append(
                {
                    "date": call.date,
                    "kind": "call",
                    "redemption_price": call.price,
                    "yield": yield_from_price(bond, clean_price, settlement, redemption=call),
                    "source": SOURCE,
                }
            )
    return pl.DataFrame(
        rows,
        schema={
            "date": pl.Date,
            "kind": pl.String,
            "redemption_price": pl.Float64,
            "yield": pl.Float64,
            "source": pl.String,
        },
    )


def yield_to_worst(bond: Bond, clean_price: float, settlement: date) -> YieldToWorst:
    """Lowest contractual redemption yield for a clean quote per 100, without option pricing."""
    row = (
        yields_to_redemption(bond, clean_price, settlement)
        .sort("yield", maintain_order=True)
        .row(0, named=True)
    )
    return YieldToWorst(row["yield"], row["date"], row["kind"])


def _risk(bond: Bond, yield_: float, settlement: date) -> tuple[float, float, float]:
    flows, periods = _terms(bond, settlement)
    values = _values(flows, periods, yield_, bond.frequency)
    price = math.fsum(values)
    if not math.isfinite(price) or price <= 0:
        raise ValueError("yield produces a non-finite or non-positive price")
    base = 1 + yield_ / bond.frequency
    mac = math.fsum(t * pv for t, pv in zip(periods, values, strict=True)) / price / bond.frequency
    con = math.fsum(t * (t + 1) * pv for t, pv in zip(periods, values, strict=True))
    con /= price * base**2 * bond.frequency**2
    return mac, mac / base, con


def macaulay_duration(bond: Bond, yield_: float, settlement: date) -> float:
    """PV-weighted years to maturity cash flows at the annual street yield."""
    return _risk(bond, yield_, settlement)[0]


def modified_duration(bond: Bond, yield_: float, settlement: date) -> float:
    """Macaulay duration divided by 1 + yield/frequency, in years."""
    return _risk(bond, yield_, settlement)[1]


def convexity(bond: Bond, yield_: float, settlement: date) -> float:
    """Normalized second derivative of dirty price to annual yield, in years squared."""
    return _risk(bond, yield_, settlement)[2]


def dv01(bond: Bond, yield_: float, settlement: date) -> float:
    """First-order dirty-price decline per 100 for a one-basis-point annual yield rise."""
    return (
        modified_duration(bond, yield_, settlement)
        * price_from_yield(bond, yield_, settlement).dirty
        * 1e-4
    )


def _bumped(
    bond: Bond, clean_price: float, settlement: date, shift_bp: float
) -> tuple[float, float, float, float]:
    dy = _finite(shift_bp, "shift_bp") / 10000
    if dy <= 0:
        raise ValueError("shift_bp must be positive")
    y = yield_from_price(bond, clean_price, settlement)
    return (
        price_from_yield(bond, y - dy, settlement).dirty,
        price_from_yield(bond, y, settlement).dirty,
        price_from_yield(bond, y + dy, settlement).dirty,
        dy,
    )


def approximate_modified_duration(
    bond: Bond, clean_price: float, settlement: date, *, shift_bp: float = 10.0
) -> float:
    """Central-difference duration in years, using symmetric annual-yield shifts in bp."""
    down, base, up, dy = _bumped(bond, clean_price, settlement, shift_bp)
    return (down - up) / (2 * dy * base)


def approximate_convexity(
    bond: Bond, clean_price: float, settlement: date, *, shift_bp: float = 10.0
) -> float:
    """Central-difference convexity in years squared, using annual-yield shifts in bp."""
    down, base, up, dy = _bumped(bond, clean_price, settlement, shift_bp)
    return (down + up - 2 * base) / (dy**2 * base)


@dataclass(frozen=True)
class RiskMeasures:
    """Maturity-flow risk; money per 100, durations in years, convexity in years squared."""

    dirty_price: float
    clean_price: float
    accrued: float
    ytm: float
    current_yield: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    approx_modified_duration: float
    approx_convexity: float

    def as_dict(self) -> dict[str, float]:
        """Named risk measures in their documented quote, rate and time units."""
        return asdict(self)


def risk_measures(
    bond: Bond, settlement: date, *, clean_price: float | None = None, yield_: float | None = None
) -> RiskMeasures:
    """Maturity-flow pricing and risk from exactly one clean quote per 100 or street yield."""
    if (clean_price is None) == (yield_ is None):
        raise ValueError("provide exactly one of clean_price or yield_")
    y = yield_from_price(bond, clean_price, settlement) if yield_ is None else yield_
    price = price_from_yield(bond, y, settlement)
    mac, mod, con = _risk(bond, y, settlement)
    return RiskMeasures(
        price.dirty,
        price.clean,
        price.accrued,
        y,
        current_yield(bond, price.clean),
        mac,
        mod,
        con,
        mod * price.dirty * 1e-4,
        approximate_modified_duration(bond, price.clean, settlement),
        approximate_convexity(bond, price.clean, settlement),
    )


def cash_flow_frame(bond: Bond, yield_: float, settlement: date) -> pl.DataFrame:
    """Maturity flows and PVs per 100, including fractional periods, weights and source."""
    flows, periods = _terms(bond, settlement)
    values = _values(flows, periods, yield_, bond.frequency)
    dirty = math.fsum(values)
    if not math.isfinite(dirty) or dirty <= 0:
        raise ValueError("yield produces a non-finite or non-positive price")
    rows = [
        {
            "date": cf.date,
            "period": t,
            "years": t / bond.frequency,
            "coupon": cf.coupon,
            "principal": cf.principal,
            "total": cf.total,
            "discount_factor": math.exp(-t * math.log1p(yield_ / bond.frequency)),
            "pv": pv,
            "pv_weight": pv / dirty,
            "period_x_pv": t * pv,
            "source": SOURCE,
        }
        for cf, t, pv in zip(flows, periods, values, strict=True)
    ]
    schema = {
        "date": pl.Date,
        **{
            c: pl.Float64
            for c in (
                "period",
                "years",
                "coupon",
                "principal",
                "total",
                "discount_factor",
                "pv",
                "pv_weight",
                "period_x_pv",
            )
        },
        "source": pl.String,
    }
    return pl.DataFrame(rows, schema=schema)
