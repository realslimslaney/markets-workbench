"""Spread checks on analytic flat curves and an interpolated benchmark."""

from __future__ import annotations

from datetime import date

import pytest

from markets_workbench.fixed_income import bond as b
from markets_workbench.fixed_income import spreads as s
from markets_workbench.fixed_income.curve import bootstrap_spots, par_curve_from_dict
from markets_workbench.fixed_income.schedule import Bond, CallOption

SETTLED = date(2026, 11, 15)


def flat():
    return par_curve_from_dict({0.5: 0.04, 1: 0.04, 10: 0.04, 30: 0.04}, SETTLED)


@pytest.mark.parametrize(
    "bond,settled",
    [
        (Bond(0.06, date(2031, 11, 15)), SETTLED),
        (Bond(0.06, date(2028, 2, 15)), date(2026, 5, 15)),
    ],
)
def test_flat_z_equals_yield_spread_even_between_coupons(bond, settled):
    par = flat()
    price = b.price_from_yield(bond, 0.08, settled).clean
    # Each DF has 1+(4%+z)/2 in its base, matching 8% yield exactly at z=4%.
    assert s.g_spread(0.08, par, 5) == pytest.approx(0.04)
    assert s.z_spread(bond, price, settled, bootstrap_spots(par)) == pytest.approx(0.04, abs=1e-8)


def test_interpolated_g_spread():
    par = par_curve_from_dict({0.5: 0.03, 5: 0.04, 7: 0.042, 30: 0.05}, SETTLED)
    # At six years the benchmark is 4.1%, so a 6.1% yield gives 200 bp.
    assert s.g_spread(0.061, par, 6) == pytest.approx(0.02)


def test_curve_risk_matches_yield_risk_on_a_flat_curve():
    bond, par = Bond(0.06, date(2031, 11, 15)), flat()
    price = b.price_from_yield(bond, 0.08, SETTLED).clean
    spots = bootstrap_spots(par)
    assert s.effective_duration(bond, price, SETTLED, spots) == pytest.approx(
        b.approximate_modified_duration(bond, price, SETTLED), abs=1e-6
    )
    assert s.effective_convexity(bond, price, SETTLED, spots) == pytest.approx(21.15, abs=0.05)
    result = s.spread_measures(bond, price, SETTLED, par, spots)
    assert result.g_spread_to_worst == pytest.approx(result.g_spread)
    assert result.z_spread == pytest.approx(0.04, abs=1e-8)
    assert result.oas is None
    assert result.as_dict()["ytm"] == pytest.approx(0.08)


def test_invalid_spread_price_and_unbracketed_root():
    bond, spots = Bond(0.06, date(2031, 11, 15)), bootstrap_spots(flat())
    with pytest.raises(ValueError):
        s.z_spread(bond, 0, SETTLED, spots)
    with pytest.raises(ValueError, match="bracket"):
        s.z_spread(bond, 0.001, SETTLED, spots)
    with pytest.raises(ValueError):
        s.effective_duration(bond, 100, SETTLED, spots, shift_bp=0)


@pytest.mark.parametrize("frequency", [1, 4, 12])
def test_other_coupon_frequencies_use_the_same_benchmark_yield_basis(frequency):
    bond = Bond(0.06, date(2031, 11, 15), frequency=frequency)
    par, street = flat(), 0.08
    price = b.price_from_yield(bond, street, SETTLED).clean
    # Equality of annual accumulation: (1+y/f)^f = (1+y_BE/2)^2.
    equivalent = 2 * ((1 + street / frequency) ** (frequency / 2) - 1)
    result = s.spread_measures(bond, price, SETTLED, par, bootstrap_spots(par))
    assert result.g_spread == pytest.approx(equivalent - 0.04, abs=1e-10)
    assert result.z_spread == pytest.approx(equivalent - 0.04, abs=1e-10)


def test_z_spread_recovers_a_known_nonflat_discount_margin():
    par = par_curve_from_dict({0.5: 0.03, 1: 0.035, 10: 0.045, 30: 0.05}, SETTLED)
    spots = bootstrap_spots(par)
    bond = Bond(0.06, date(2031, 11, 15))
    # Independent cash-flow PV at a specified 135 bp margin over each spot node.
    dirty = sum(
        (103 if i == 10 else 3) / (1 + (spots.spot(i / 2) + 0.0135) / 2) ** i for i in range(1, 11)
    )
    assert s.z_spread(bond, dirty, SETTLED, spots) == pytest.approx(0.0135, abs=1e-10)


@pytest.mark.parametrize("face", [100, 1000, 1_000_000])
def test_callable_spread_to_worst_uses_call_date_and_per_100_quote(face):
    call = CallOption(date(2028, 11, 15), 102)
    bond = Bond(0.06, date(2031, 11, 15), face=face, calls=(call,))
    # The two-year redemption at 102 has a 3% yield at this quote.
    quote = 3 * (1 - 1.015**-4) / 0.015 + 102 * 1.015**-4
    par = flat()
    result = s.spread_measures(bond, quote, SETTLED, par, bootstrap_spots(par))
    assert result.ytw == pytest.approx(0.03, abs=1e-10)
    assert (result.ytw_date, result.ytw_kind) == (call.date, "call")
    assert result.g_spread_to_worst == pytest.approx(-0.01, abs=1e-10)  # 3% - flat 4%.
    assert result.g_spread > result.g_spread_to_worst
    reference = Bond(0.06, bond.maturity, calls=(call,))
    expected = s.spread_measures(reference, quote, SETTLED, par, bootstrap_spots(par))
    assert result == expected
    assert s.effective_duration(bond, quote, SETTLED, bootstrap_spots(par)) == pytest.approx(
        s.effective_duration(reference, quote, SETTLED, bootstrap_spots(par))
    )
    assert s.effective_convexity(bond, quote, SETTLED, bootstrap_spots(par)) == pytest.approx(
        s.effective_convexity(reference, quote, SETTLED, bootstrap_spots(par))
    )


@pytest.mark.parametrize(
    "quote", [501681.56207620853 / 10000, 777268.3594785111 / 10000, 1024722.6807774843 / 10000]
)
def test_large_face_z_solver_uses_quote_scale_precision(quote):
    settled = date(2026, 11, 16)
    par = par_curve_from_dict({0.5: 0.03, 1: 0.035, 10: 0.045, 30: 0.05}, settled)
    spots = bootstrap_spots(par)
    bond = Bond(0.06, date(2031, 11, 15), face=1_000_000)
    z = s.z_spread(bond, quote, settled, spots)
    # AI=3/180; coupon times in years are (i+179/180)/2, in quote units per 100.
    dirty = sum(
        (103 if i == 9 else 3) / (1 + (spots.spot((i + 179 / 180) / 2) + z) / 2) ** (i + 179 / 180)
        for i in range(10)
    )
    assert dirty - 3 / 180 == pytest.approx(quote, abs=1e-12, rel=0)
    assert z == pytest.approx(s.z_spread(Bond(0.06, bond.maturity), quote, settled, spots), abs=1e-12)
