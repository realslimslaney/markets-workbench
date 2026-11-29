"""Horizon-return decomposition and first-order breakevens.

Standard horizon-return decomposition: income plus rolldown,
rate and spread repricing, less expected credit loss. Coupons reinvest to the horizon
at periodic compounding, using ACT/365.25 for the reinvestment time.
Expected loss approximation = POD*h*LGD.
Spread breakeven
= initial G-spread*h/aged modified duration; yield breakeven uses unchanged total
return instead. These are first-order approximations, not a default or option model.
Curve and spread shifts use semiannual bond-equivalent rates. Other coupon frequencies
convert to that basis before the comparison and back to street yield for pricing.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import date

import polars as pl

from markets_workbench.fixed_income import bond as pricing
from markets_workbench.fixed_income.curve import ParCurve
from markets_workbench.fixed_income.schedule import Bond, _per_100, cash_flows
from markets_workbench.loans.core import add_months


@dataclass(frozen=True)
class HorizonReturn:
    """Conditional no-call-exercise return; all monetary components are per 100 face.

    end_yield and end_dirty describe the shifted scenario. end_modified_duration
    and end_convexity describe the baseline aged bond at the unchanged-curve yield,
    used for breakevens. Return components are decimal fractions, not percentages.
    """

    horizon_years: float
    horizon_date: date
    start_dirty: float
    end_dirty: float
    end_yield: float
    coupons_received: float
    reinvestment_income: float
    income_return: float
    roll_return: float
    rate_return: float
    spread_return: float
    expected_credit_loss: float
    total_return: float
    annualized_return: float
    end_modified_duration: float
    end_convexity: float
    breakeven_spread_widening_bp: float
    breakeven_yield_rise_bp: float

    def as_dict(self) -> dict:
        """Named per-100 cash components, decimal returns, baseline risk and bp breakevens."""
        return asdict(self)


def horizon_return(
    bond: Bond,
    clean_price: float,
    settlement: date,
    par_curve: ParCurve,
    *,
    horizon_years: float,
    rate_shift_bp: float = 0.0,
    spread_shift_bp: float = 0.0,
    reinvestment_rate: float | None = None,
    annual_default_probability: float = 0.0,
    loss_given_default: float = 0.6,
) -> HorizonReturn:
    """Return to a pre-maturity horizon, conditional on no exercise of any call.

    Clean price and all cash components, including coupons_received and
    reinvestment_income, are per 100 face. Baseline aged duration and convexity
    support the breakevens; shifted end yield and price describe the scenario.
    Invalid inputs or unsolvable pricing raise ValueError.
    """
    bond = _per_100(bond)
    if (
        not math.isfinite(horizon_years)
        or horizon_years <= 0
        or not math.isclose(horizon_years * 12, round(horizon_years * 12), abs_tol=1e-9, rel_tol=0)
    ):
        raise ValueError("horizon_years must be a positive multiple of 1/12")
    horizon = add_months(settlement, round(horizon_years * 12))
    if horizon >= bond.maturity:
        raise ValueError("horizon must precede maturity")
    for value, name in (
        (annual_default_probability, "annual_default_probability"),
        (loss_given_default, "loss_given_default"),
    ):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    if not all(math.isfinite(x) for x in (rate_shift_bp, spread_shift_bp)):
        raise ValueError("rate and spread shifts must be finite")
    ytm = pricing.yield_from_price(bond, clean_price, settlement)
    start = pricing.price_from_yield(bond, ytm, settlement).dirty
    reinvest = ytm if reinvestment_rate is None else reinvestment_rate
    if not math.isfinite(reinvest) or 1 + reinvest / bond.frequency <= 0:
        raise ValueError("reinvestment rate requires a finite positive compounding base")
    spread0 = pricing._bond_equivalent_yield(ytm, bond.frequency) - par_curve.par_yield(
        (bond.maturity - settlement).days / 365.25
    )
    end0_be = par_curve.par_yield((bond.maturity - horizon).days / 365.25) + spread0
    end0_yield = pricing._street_yield(end0_be, bond.frequency)
    rate_yield = pricing._street_yield(end0_be + rate_shift_bp / 10000, bond.frequency)
    end_yield = pricing._street_yield(
        end0_be + (rate_shift_bp + spread_shift_bp) / 10000, bond.frequency
    )
    end0 = pricing.price_from_yield(bond, end0_yield, horizon).dirty
    end_rate = pricing.price_from_yield(bond, rate_yield, horizon).dirty
    end = pricing.price_from_yield(bond, end_yield, horizon).dirty
    received = [cf for cf in cash_flows(bond, settlement) if cf.date <= horizon]
    coupons = math.fsum(cf.coupon for cf in received)
    future_coupons = math.fsum(
        cf.coupon
        * (1 + reinvest / bond.frequency) ** (bond.frequency * (horizon - cf.date).days / 365.25)
        for cf in received
    )
    income = future_coupons / start
    roll = (end0 - start) / start
    rate = (end_rate - end0) / start
    spread = (end - end_rate) / start
    credit = -annual_default_probability * horizon_years * loss_given_default
    total = income + roll + rate + spread + credit
    if not math.isfinite(total) or total <= -1:
        raise ValueError("total return must be finite and greater than -100% to annualize")
    duration = pricing.modified_duration(bond, end0_yield, horizon)
    convexity = pricing.convexity(bond, end0_yield, horizon)
    # dy_street/dy_BE aligns the duration denominator with the curve's rate basis.
    duration_be = duration * (1 + end0_be / 2) ** (2 / bond.frequency - 1)
    return HorizonReturn(
        horizon_years,
        horizon,
        start,
        end,
        end_yield,
        coupons,
        future_coupons - coupons,
        income,
        roll,
        rate,
        spread,
        credit,
        total,
        (1 + total) ** (1 / horizon_years) - 1,
        duration,
        convexity,
        spread0 * horizon_years / duration_be * 10000,
        (income + roll + credit) / duration_be * 10000,
    )


def scenario_grid(
    bond: Bond,
    clean_price: float,
    settlement: date,
    par_curve: ParCurve,
    *,
    horizon_years: float,
    rate_shifts_bp: Iterable[float],
    spread_shifts_bp: Iterable[float],
    **kwargs: float | None,
) -> pl.DataFrame:
    """Scenario returns and end quotes per 100, retaining the input curve's source.

    Any ValueError cell is unsolved with null results, following the sensitivity
    grid contract. Callable results assume no exercise, as in horizon_return.
    """
    rows = []
    spreads = tuple(spread_shifts_bp)
    for rate in rate_shifts_bp:
        for spread in spreads:
            row = {
                "rate_shift_bp": float(rate),
                "spread_shift_bp": float(spread),
                "total_return": None,
                "end_dirty": None,
                "solved": False,
                "source": par_curve.source,
            }
            try:
                result = horizon_return(
                    bond,
                    clean_price,
                    settlement,
                    par_curve,
                    horizon_years=horizon_years,
                    rate_shift_bp=rate,
                    spread_shift_bp=spread,
                    **kwargs,
                )
                row.update(total_return=result.total_return, end_dirty=result.end_dirty, solved=True)
            except ValueError:
                pass
            rows.append(row)
    return pl.DataFrame(
        rows,
        schema={
            "rate_shift_bp": pl.Float64,
            "spread_shift_bp": pl.Float64,
            "total_return": pl.Float64,
            "end_dirty": pl.Float64,
            "solved": pl.Boolean,
            "source": pl.String,
        },
    )
