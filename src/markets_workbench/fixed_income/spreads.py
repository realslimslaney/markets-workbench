"""Benchmark spreads and curve risk for fixed contractual cash flows.

G-spread = YTM minus interpolated par yield; Z-spread makes the PV of all promised
cash flows equal dirty price using shifted spot discount rates.
Effective duration and
convexity use symmetric parallel curve shifts at a constant fitted Z-spread.

OAS is not computed. An interest-rate tree and volatility input are needed for an
embedded option's value. These risk functions keep cash flows fixed, including for callable bonds;
they are not option-adjusted duration. A calibrated Ho-Lee/BDT tree is a later model.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import date

from markets_workbench.fixed_income import bond as pricing
from markets_workbench.fixed_income.curve import ParCurve, SpotCurve
from markets_workbench.fixed_income.schedule import (
    Bond,
    _per_100,
    accrued_interest,
    cash_flows,
    period_fraction,
)


@dataclass(frozen=True)
class SpreadMeasures:
    """Annual decimal street yields and benchmark spreads; option-adjusted spread is absent."""

    ytm: float
    ytw: float
    ytw_date: date
    ytw_kind: str
    years_to_maturity: float
    benchmark_par_yield: float
    g_spread: float
    g_spread_to_worst: float
    z_spread: float
    oas: None = None

    def as_dict(self) -> dict:
        """Named yields, spreads, maturity and contractual worst-redemption context."""
        return asdict(self)


def g_spread(bond_yield: float, par_curve: ParCurve, years: float) -> float:
    """Compare a semiannual bond-equivalent yield to the par Treasury benchmark."""
    if not math.isfinite(bond_yield):
        raise ValueError("bond_yield must be finite")
    return bond_yield - par_curve.par_yield(years)


def _spot_price(bond: Bond, settlement: date, curve: SpotCurve, spread: float) -> float:
    flows = cash_flows(_per_100(bond), settlement)
    w = period_fraction(bond, settlement)
    return math.fsum(
        cf.total * curve.discount_factor((i + w) / bond.frequency, spread)
        for i, cf in enumerate(flows)
    )


def z_spread(bond: Bond, clean_price: float, settlement: date, spot_curve: SpotCurve) -> float:
    """Annual decimal spot margin fitting a clean quote per 100, within [-0.5, 1.0]."""
    if not math.isfinite(clean_price) or clean_price <= 0:
        raise ValueError("clean_price must be finite and positive")
    target = clean_price + accrued_interest(bond, settlement)
    lo, hi = -0.5, 1.0
    # A valid curve can have negative rates. Never evaluate a non-positive base.
    w = period_fraction(bond, settlement)
    spots = [
        spot_curve.spot((i + w) / bond.frequency) for i, _ in enumerate(cash_flows(bond, settlement))
    ]
    lo = max(lo, -2 - min(spots) + 1e-12)
    if lo >= hi:
        raise ValueError("Z-spread root has no valid bracket")
    if (
        _spot_price(bond, settlement, spot_curve, lo) < target
        or _spot_price(bond, settlement, spot_curve, hi) > target
    ):
        raise ValueError("Z-spread root is not bracketed in [-0.5, 1.0]")
    for _ in range(250):
        z = (lo + hi) / 2
        error = _spot_price(bond, settlement, spot_curve, z) - target
        if abs(error) <= 1e-12:
            return z
        if error > 0:
            lo = z
        else:
            hi = z
    raise ValueError("Z-spread solver did not converge")


def _bumped(
    bond: Bond, clean_price: float, settlement: date, spot_curve: SpotCurve, shift_bp: float
) -> tuple[float, float, float, float]:
    if not math.isfinite(shift_bp) or shift_bp <= 0:
        raise ValueError("shift_bp must be finite and positive")
    z = z_spread(bond, clean_price, settlement, spot_curve)
    dy = shift_bp / 10000
    return (
        _spot_price(bond, settlement, spot_curve.shifted(-dy), z),
        clean_price + accrued_interest(bond, settlement),
        _spot_price(bond, settlement, spot_curve.shifted(dy), z),
        dy,
    )


def effective_duration(
    bond: Bond, clean_price: float, settlement: date, spot_curve: SpotCurve, *, shift_bp: float = 10.0
) -> float:
    """Fixed-cash-flow curve duration in years at constant Z-spread, without call exercise."""
    down, base, up, dy = _bumped(bond, clean_price, settlement, spot_curve, shift_bp)
    return (down - up) / (2 * dy * base)


def effective_convexity(
    bond: Bond, clean_price: float, settlement: date, spot_curve: SpotCurve, *, shift_bp: float = 10.0
) -> float:
    """Fixed-cash-flow curve convexity in years squared at constant Z-spread."""
    down, base, up, dy = _bumped(bond, clean_price, settlement, spot_curve, shift_bp)
    return (down + up - 2 * base) / (dy**2 * base)


def spread_measures(
    bond: Bond, clean_price: float, settlement: date, par_curve: ParCurve, spot_curve: SpotCurve
) -> SpreadMeasures:
    """Benchmark measures from a clean quote per 100; any unsupported required leg raises."""
    ytm = pricing.yield_from_price(bond, clean_price, settlement)
    worst = pricing.yield_to_worst(bond, clean_price, settlement)
    years = (bond.maturity - settlement).days / 365.25
    worst_years = (worst.date - settlement).days / 365.25
    benchmark = par_curve.par_yield(years)
    return SpreadMeasures(
        ytm,
        worst.yield_,
        worst.date,
        worst.kind,
        years,
        benchmark,
        pricing._bond_equivalent_yield(ytm, bond.frequency) - benchmark,
        g_spread(
            pricing._bond_equivalent_yield(worst.yield_, bond.frequency), par_curve, worst_years
        ),
        z_spread(bond, clean_price, settlement, spot_curve),
    )
