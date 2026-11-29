"""Horizon arithmetic and synthetic scenario cells"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from markets_workbench import provenance
from markets_workbench.fixed_income.bond import convexity, modified_duration, price_from_yield
from markets_workbench.fixed_income.curve import par_curve_from_dict
from markets_workbench.fixed_income.returns import horizon_return, scenario_grid
from markets_workbench.fixed_income.schedule import Bond, CallOption

SETTLED = date(2026, 11, 15)
A = Bond(0.06, date(2031, 11, 15))
PAR = par_curve_from_dict({0.5: 0.06, 1: 0.06, 10: 0.06, 30: 0.06}, SETTLED)
PRICE = 3 * (1 - 1.04**-10) / 0.04 + 100 * 1.04**-10


def run(**kwargs):
    return horizon_return(A, PRICE, SETTLED, PAR, horizon_years=1, **kwargs)


def test_unchanged_horizon_and_decomposition():
    result = run()
    # Eight remaining periods: 3*(1-1.04^-8)/.04 + 100*1.04^-8 = 93.267255.
    assert result.end_dirty == pytest.approx(93.2673, abs=0.0001)
    assert result.coupons_received == 6
    # Brief rounds the first coupon reinvestment to half a year: 3*.04 = .12.
    # API uses its specified ACT/365.25: the 184 days give .120922, a small difference.
    assert result.reinvestment_income == pytest.approx(3 * (1.04 ** (2 * 184 / 365.25) - 1))
    assert result.total_return == pytest.approx(1.04**2 - 1, abs=1e-4)
    assert result.income_return == pytest.approx(0.06660, abs=0.0001)
    assert result.roll_return == pytest.approx(0.01500, abs=0.0001)
    assert result.rate_return == result.spread_return == 0
    assert sum(
        (
            result.income_return,
            result.roll_return,
            result.rate_return,
            result.spread_return,
            result.expected_credit_loss,
        )
    ) == pytest.approx(result.total_return, abs=1e-12)
    assert result.total_return == pytest.approx(
        (result.end_dirty + result.coupons_received + result.reinvestment_income) / result.start_dirty
        - 1
    )
    assert result.annualized_return == pytest.approx(result.total_return)


def test_rate_shift_and_parallel_invariance():
    rate, spread, mixed = (
        run(rate_shift_bp=100),
        run(spread_shift_bp=100),
        run(rate_shift_bp=50, spread_shift_bp=50),
    )
    # Four-year 6% at 9%: 3*(1-1.045^-8)/.045 + 100*1.045^-8 = 90.10623.
    assert rate.end_yield == pytest.approx(0.09)
    assert rate.end_dirty == pytest.approx(90.1062, abs=0.001)
    assert rate.total_return == pytest.approx(0.0472, abs=0.0001)
    assert rate.total_return == pytest.approx(spread.total_return, abs=1e-12)
    assert rate.total_return == pytest.approx(mixed.total_return, abs=1e-12)


def test_breakevens_and_credit_loss():
    result = run()
    # Aged ModDur = (671.292/93.2672)/2/1.04 = 3.46034 years.
    assert result.end_modified_duration == pytest.approx(3.4603, abs=0.001)
    assert result.breakeven_spread_widening_bp == pytest.approx(0.02 / 3.46034 * 10000, abs=0.3)
    assert result.breakeven_yield_rise_bp == pytest.approx(0.0816 / 3.46034 * 10000, abs=1)
    loss = run(annual_default_probability=0.02, loss_given_default=0.6)
    assert loss.expected_credit_loss == -0.012  # 2% * 1 year * 60% LGD.
    assert loss.total_return == pytest.approx(result.total_return - 0.012)
    assert loss.as_dict()["expected_credit_loss"] == -0.012


def test_fractional_horizon_reinvestment_and_aged_accrual():
    result = horizon_return(A, PRICE, SETTLED, PAR, horizon_years=0.75, reinvestment_rate=0)
    assert result.horizon_date == date(2027, 8, 15)
    assert result.coupons_received == 3
    assert result.reinvestment_income == 0
    assert result.end_dirty == pytest.approx(price_from_yield(A, 0.08, result.horizon_date).dirty)
    assert result.annualized_return == pytest.approx((1 + result.total_return) ** (1 / 0.75) - 1)


def test_scenario_grid_shape_values_and_unsolved_cells():
    grid = scenario_grid(
        A,
        PRICE,
        SETTLED,
        PAR,
        horizon_years=1,
        rate_shifts_bp=range(-150, 151, 50),
        spread_shifts_bp=range(-100, 101, 50),
    )
    assert grid.height == 35
    # The data rules require provenance on every output frame; source follows the five numeric fields.
    assert grid.columns == [
        "rate_shift_bp",
        "spread_shift_bp",
        "total_return",
        "end_dirty",
        "solved",
        "source",
    ]
    assert grid["solved"].all()
    assert grid.filter((grid["rate_shift_bp"] == 0) & (grid["spread_shift_bp"] == 0))["total_return"][
        0
    ] == pytest.approx(run().total_return)
    bad = scenario_grid(
        A, PRICE, SETTLED, PAR, horizon_years=1, rate_shifts_bp=[-30000, 0], spread_shifts_bp=[0]
    )
    assert bad["solved"].to_list() == [False, True]
    assert bad["total_return"][0] is None and bad["end_dirty"][0] is None
    empty = scenario_grid(
        A, PRICE, SETTLED, PAR, horizon_years=1, rate_shifts_bp=[], spread_shifts_bp=[]
    )
    assert empty.schema == grid.schema and empty.is_empty()


@pytest.mark.parametrize("horizon", [0, 0.7, 5, 5.5, float("nan")])
def test_invalid_horizons(horizon):
    with pytest.raises(ValueError):
        horizon_return(A, PRICE, SETTLED, PAR, horizon_years=horizon)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"annual_default_probability": -0.1},
        {"loss_given_default": 1.1},
        {"reinvestment_rate": -2},
        {"rate_shift_bp": float("inf")},
    ],
)
def test_invalid_scenario_inputs(kwargs):
    with pytest.raises(ValueError):
        run(**kwargs)


def test_annual_coupon_rolldown_converts_the_curve_basis():
    bond = Bond(0.08, date(2036, 11, 15), frequency=1)
    price = price_from_yield(bond, 0.104, SETTLED).clean
    result = horizon_return(bond, price, SETTLED, PAR, horizon_years=1)
    assert result.end_yield == pytest.approx(0.104)
    # On the annual coupon date no reinvestment is earned on the coupon just received.
    assert result.coupons_received == 8
    assert result.total_return == pytest.approx(0.104, abs=1e-10)
    shifted = horizon_return(bond, price, SETTLED, PAR, horizon_years=1, rate_shift_bp=100)
    bey = 2 * (1.104**0.5 - 1)
    assert shifted.end_yield == pytest.approx((1 + (bey + 0.01) / 2) ** 2 - 1)


@pytest.mark.parametrize("source", ["user", "fred", "fred_restricted"])
def test_scenario_grid_preserves_curve_provenance(source):
    par = par_curve_from_dict({0.5: 0.06, 1: 0.06, 10: 0.06, 30: 0.06}, SETTLED, source=source)
    grid = scenario_grid(
        A, PRICE, SETTLED, par, horizon_years=1, rate_shifts_bp=[-30000, 0], spread_shifts_bp=[0]
    )
    # Restrictions survive both solved and unsolved rows, so derived values cannot be relabeled user.
    assert grid["source"].to_list() == [source, source]
    assert grid["solved"].to_list() == [False, True]
    if source in provenance.RESTRICTED_SOURCES:
        with pytest.raises(provenance.ProvenanceError):
            provenance.assert_publishable(grid)
    else:
        provenance.assert_publishable(grid)


@pytest.mark.parametrize("face", [1000, 1_000_000])
@pytest.mark.parametrize("settled", [SETTLED, date(2026, 11, 16)])
@pytest.mark.parametrize("shift_bp", [0, 100])
def test_horizon_quote_and_return_components_are_independent_of_face(face, settled, shift_bp):
    quote = price_from_yield(A, 0.08, settled).clean
    kwargs = {
        "horizon_years": 1,
        "rate_shift_bp": shift_bp,
        "spread_shift_bp": 50,
        "reinvestment_rate": 0.04,
        "annual_default_probability": 0.02,
    }
    expected = horizon_return(A, quote, settled, PAR, **kwargs)
    result = horizon_return(replace(A, face=face), quote, settled, PAR, **kwargs)
    # Notional cannot change any per-100 cash component or percentage return.
    assert result == expected
    assert result.coupons_received == 6  # Two coupons of 3 per 100.


def test_callable_horizon_is_conditional_on_no_call_exercise():
    bullet = Bond(0.08, date(2031, 11, 15))
    callable_bond = replace(bullet, calls=(CallOption(date(2027, 5, 15), 100),))
    result = horizon_return(callable_bond, 110, SETTLED, PAR, horizon_years=1)
    # Calls are optional. This conditional maturity-flow model assumes no exercise,
    # receives both 4-per-100 coupons and keeps a terminal bond rather than a redemption.
    assert result == horizon_return(bullet, 110, SETTLED, PAR, horizon_years=1)
    assert result.coupons_received == 8
    assert result.horizon_date > callable_bond.calls[0].date


def test_shifted_scenario_reports_baseline_aged_risk_for_breakevens():
    baseline, shifted = run(), run(rate_shift_bp=100)
    assert shifted.end_yield == pytest.approx(0.09)
    assert shifted.end_dirty != baseline.end_dirty
    # Aged four-year ModDur at unchanged 8% is 3.46034, versus 3.43576 at shifted 9%.
    assert shifted.end_modified_duration == pytest.approx(3.46034, abs=1e-5)
    assert shifted.end_modified_duration == baseline.end_modified_duration
    assert shifted.end_convexity == baseline.end_convexity
    assert shifted.end_convexity == pytest.approx(convexity(A, 0.08, shifted.horizon_date))
    assert modified_duration(A, shifted.end_yield, shifted.horizon_date) == pytest.approx(
        3.43576, abs=1e-5
    )
    assert shifted.breakeven_spread_widening_bp == baseline.breakeven_spread_widening_bp
    assert shifted.breakeven_yield_rise_bp == baseline.breakeven_yield_rise_bp
