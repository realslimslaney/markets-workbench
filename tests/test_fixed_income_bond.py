"""Price and risk targets, independently specified"""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from markets_workbench.fixed_income import bond as b
from markets_workbench.fixed_income.schedule import Bond, CallOption, cash_flows

SETTLED = date(2026, 11, 15)
A = Bond(0.06, date(2031, 11, 15))


@pytest.mark.parametrize("yield_,target", [(0.08, 91.889), (0.04, 108.983), (0.06, 100.0)])
def test_five_year_price(yield_, target):
    # Coupon = 3; PV = 3 * (1-(1+y/2)^-10)/(y/2) + 100*(1+y/2)^-10.
    price = b.price_from_yield(A, yield_, SETTLED)
    assert price.clean == pytest.approx(target, abs=1e-3)
    assert price.dirty == price.clean
    assert price.accrued == 0


@pytest.mark.parametrize("yield_", [-0.01, 0.0, 0.01, 0.055, 0.12, 0.75])
def test_yield_round_trip(yield_):
    price = b.price_from_yield(A, yield_, SETTLED).clean
    assert b.yield_from_price(A, price, SETTLED) == pytest.approx(yield_, abs=1e-10)


def test_rounded_price_yields():
    assert b.yield_from_price(A, 91.8891, SETTLED) == pytest.approx(0.08, abs=1e-6)
    assert b.yield_from_price(A, 108.983, SETTLED) == pytest.approx(0.04, abs=1e-5)
    assert b.yield_from_price(A, 100, SETTLED) == pytest.approx(0.06, abs=1e-10)


def test_yield_solver_handles_a_newton_step_outside_its_bracket():
    # A large premium sends the initial Newton step below -99%; bisection still finds -70%.
    price = 3 * (1 - 0.65**-10) / -0.35 + 100 * 0.65**-10
    assert b.yield_from_price(A, price, SETTLED) == pytest.approx(-0.7, abs=1e-12)


def test_risk_and_price_change_by_hand():
    price = b.price_from_yield(A, 0.08, SETTLED).dirty
    # Sum(t*PV) = 801.5408; divide by 91.8891 and 2 for years.
    assert b.macaulay_duration(A, 0.08, SETTLED) == pytest.approx(4.3615, abs=1e-3)
    # ModDur = 4.36146/1.04; convexity = 8408.59/(91.8891*1.04^2)/4.
    assert b.modified_duration(A, 0.08, SETTLED) == pytest.approx(4.1937, abs=1e-3)
    assert b.convexity(A, 0.08, SETTLED) == pytest.approx(21.151, abs=0.01)
    # DV01 = ModDur*dirty*0.0001, and $1mm is 10,000 lots of face 100.
    assert b.dv01(A, 0.08, SETTLED) == pytest.approx(0.03854, abs=1e-4)
    assert b.dv01(A, 0.08, SETTLED) * 10000 == pytest.approx(385.4, abs=0.1)
    assert b.current_yield(A, price) == pytest.approx(6 / price)
    assert b.approximate_modified_duration(A, price, SETTLED) == pytest.approx(4.1937, abs=0.002)
    assert b.approximate_convexity(A, price, SETTLED) == pytest.approx(21.15, abs=0.05)
    estimate = price * (1 - 4.1937 * 0.01 + 0.5 * 21.151 * 0.01**2)
    exact = b.price_from_yield(A, 0.09, SETTLED).dirty
    assert exact == pytest.approx(88.131, abs=0.001)
    assert estimate == pytest.approx(exact, abs=0.01)


def test_annual_coupon_textbook_case():
    bond = Bond(0.08, date(2036, 11, 15), frequency=1)
    # P = 8*(1-1.104^-10)/0.104 + 100*1.104^-10.
    price = b.price_from_yield(bond, 0.104, SETTLED).dirty
    assert price == pytest.approx(85.503, abs=0.001)
    # Sum(t*PV) = 598.768; MacDur = 598.768/85.503; ModDur = MacDur/1.104.
    assert b.macaulay_duration(bond, 0.104, SETTLED) == pytest.approx(7.0029, abs=0.001)
    assert b.modified_duration(bond, 0.104, SETTLED) == pytest.approx(6.3432, abs=0.001)
    assert b.convexity(bond, 0.104, SETTLED) == pytest.approx(55.296, abs=0.01)
    assert b.dv01(bond, 0.104, SETTLED) == pytest.approx(0.05424, abs=0.0001)
    difference = (
        b.price_from_yield(bond, 0.1039, SETTLED).dirty
        - b.price_from_yield(bond, 0.1041, SETTLED).dirty
    ) / 2
    assert b.dv01(bond, 0.104, SETTLED) == pytest.approx(difference, abs=1e-6)


@pytest.mark.parametrize("frequency", [1, 2])
def test_zero_coupon_closed_forms(frequency):
    zero = replace(A, coupon_rate=0, frequency=frequency)
    # MacDur=T; ModDur=T/(1+y/f); Convexity=(f*T)*(f*T+1)/(f^2*(1+y/f)^2).
    n, base = 5 * frequency, 1 + 0.06 / frequency
    assert b.macaulay_duration(zero, 0.06, SETTLED) == pytest.approx(5)
    assert b.modified_duration(zero, 0.06, SETTLED) == pytest.approx(5 / base)
    assert b.convexity(zero, 0.06, SETTLED) == pytest.approx(n * (n + 1) / frequency**2 / base**2)


def test_fractional_first_period_and_frame():
    bond, settled = Bond(0.06, date(2028, 2, 15)), date(2026, 5, 15)
    price = b.price_from_yield(bond, 0.08, settled)
    # PV at Feb 15 = 96.3701; grow half a period by sqrt(1.04).
    assert price.dirty == pytest.approx(98.2786, abs=0.001)
    assert price.accrued == 1.5
    assert price.clean == pytest.approx(96.7786, abs=0.001)
    assert b.yield_from_price(bond, 96.7786, settled) == pytest.approx(0.08, abs=1e-6)
    frame = b.cash_flow_frame(bond, 0.08, settled)
    assert frame["period"].to_list() == [0.5, 1.5, 2.5, 3.5]
    assert frame["pv"].sum() == pytest.approx(price.dirty)
    assert frame["pv_weight"].sum() == pytest.approx(1)
    # Independent fractional cash-flow weights, not integer-period durations.
    values = [3 / 1.04**t for t in [0.5, 1.5, 2.5]] + [103 / 1.04**3.5]
    mac = sum(t * pv for t, pv in zip([0.5, 1.5, 2.5, 3.5], values)) / sum(values) / 2
    assert b.macaulay_duration(bond, 0.08, settled) == pytest.approx(mac)
    assert frame["source"].unique().to_list() == ["user"]


def test_callable_yields_to_worst_and_expired_calls():
    calls = [
        CallOption(date(2028, 11, 15), 102),
        CallOption(date(2029, 11, 15), 101),
        CallOption(date(2030, 11, 15), 100),
    ]
    bond = replace(A, calls=calls)
    # Price for the two-year call: 3*(1-1.015^-4)/0.015 + 102*1.015^-4 = 107.6659365.
    price = 3 * (1 - 1.015**-4) / 0.015 + 102 * 1.015**-4
    worst = b.yield_to_worst(bond, price, SETTLED)
    assert worst.yield_ == pytest.approx(0.03, abs=1e-10)
    assert (worst.date, worst.kind) == (calls[0].date, "call")
    rows = b.yields_to_redemption(bond, price, SETTLED)
    assert rows.height == 4
    assert rows["kind"][0] == "maturity"
    assert rows["yield"].to_list() == pytest.approx([0.0428, 0.03, 0.0360, 0.0391], abs=5e-4)
    assert b.yield_to_worst(bond, 91.8891, SETTLED).kind == "maturity"
    assert b.yields_to_redemption(bond, 100, calls[0].date).height == 3


def test_risk_summary_and_face_scaling():
    result = b.risk_measures(A, SETTLED, yield_=0.08)
    assert result.as_dict()["dirty_price"] == result.dirty_price
    assert result.ytm == pytest.approx(
        b.risk_measures(A, SETTLED, clean_price=result.clean_price).ytm
    )
    scaled = replace(A, face=1000)
    assert b.price_from_yield(scaled, 0.08, SETTLED).dirty == pytest.approx(result.dirty_price)
    assert b.modified_duration(scaled, 0.08, SETTLED) == pytest.approx(result.modified_duration)
    # Quotes stay per 100, while a 1000 face receives 30 per coupon and 1000 principal.
    assert cash_flows(scaled, SETTLED)[-1].total == 1030


@pytest.mark.parametrize("face", [1000, 1_000_000])
@pytest.mark.parametrize("frequency", [1, 2, 4, 12])
@pytest.mark.parametrize("settled", [SETTLED, date(2026, 11, 16)])
def test_quote_yield_risk_and_pv_table_are_independent_of_face(face, frequency, settled):
    reference = replace(A, frequency=frequency)
    scaled = replace(reference, face=face)
    expected = b.price_from_yield(reference, 0.08, settled)
    assert b.price_from_yield(scaled, 0.08, settled) == expected
    assert b.yield_from_price(scaled, 98, settled) == pytest.approx(
        b.yield_from_price(reference, 98, settled), abs=1e-12
    )
    assert b.risk_measures(scaled, settled, clean_price=expected.clean).as_dict() == pytest.approx(
        b.risk_measures(reference, settled, clean_price=expected.clean).as_dict()
    )
    frame = b.cash_flow_frame(scaled, 0.08, settled)
    assert frame.equals(b.cash_flow_frame(reference, 0.08, settled))
    assert frame["pv"].sum() == pytest.approx(expected.dirty)


@pytest.mark.parametrize("face", [100, 1000, 1_000_000])
def test_call_quote_stays_per_100_while_redemption_cash_scales(face):
    call = CallOption(date(2028, 11, 15), 102)
    bond = replace(A, face=face, calls=(call,))
    # Quote = 3*(1-1.015^-4)/.015 + 102*1.015^-4, independent of face.
    quote = 3 * (1 - 1.015**-4) / 0.015 + 102 * 1.015**-4
    assert b.price_from_yield(bond, 0.03, SETTLED, redemption=call).clean == pytest.approx(quote)
    assert b.yield_from_price(bond, quote, SETTLED, redemption=call) == pytest.approx(0.03)
    assert b.yield_to_worst(bond, quote, SETTLED).yield_ == pytest.approx(0.03)
    flow = cash_flows(bond, SETTLED, redemption=call)[-1]
    assert flow.principal == pytest.approx(face * 1.02)
    assert flow.coupon == pytest.approx(face * 0.06 / 2)
    assert bond.face == face  # Quote normalization must not mutate the supplied terms.


@pytest.mark.parametrize(
    "quote", [969669.1674626721 / 10000, 822848.4467161621 / 10000, 908612.3370437701 / 10000]
)
def test_large_face_yield_solver_uses_quote_scale_precision(quote):
    settled = date(2026, 11, 16)
    scaled = replace(A, face=1_000_000)
    y = b.yield_from_price(scaled, quote, settled)
    # One 30/360 day accrued: AI=3/180, first exponent=179/180.
    dirty = sum((103 if i == 9 else 3) / (1 + y / 2) ** (i + 179 / 180) for i in range(10))
    assert dirty - 3 / 180 == pytest.approx(quote, abs=1e-10, rel=0)
    assert y == pytest.approx(b.yield_from_price(A, quote, settled), abs=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"coupon_rate": -0.1},
        {"frequency": 3},
        {"face": 0},
        {"coupon_rate": float("nan")},
        {"calls": [CallOption(date(2032, 11, 15), 100)]},
        {"calls": [CallOption(date(2028, 10, 15), 100)]},
        {"calls": [CallOption(date(2028, 11, 15), 100)] * 2},
    ],
)
def test_invalid_bonds(kwargs):
    with pytest.raises(ValueError):
        replace(A, **kwargs)


def test_invalid_analytics_inputs():
    for kwargs in ({}, {"clean_price": 100, "yield_": 0.06}):
        with pytest.raises(ValueError, match="exactly one"):
            b.risk_measures(A, SETTLED, **kwargs)
    for bad in (0, -1, float("nan")):
        with pytest.raises(ValueError):
            b.yield_from_price(A, bad, SETTLED)
    with pytest.raises(ValueError):
        b.price_from_yield(A, -2, SETTLED)
    with pytest.raises(ValueError):
        b.price_from_yield(A, 0.06, A.maturity)
    with pytest.raises(ValueError):
        b.approximate_convexity(A, 100, SETTLED, shift_bp=0)
    with pytest.raises(ValueError, match="bracket"):
        b.yield_from_price(A, 1e8, SETTLED)
    with pytest.raises(ValueError):
        replace(A, frequency=2.0)
