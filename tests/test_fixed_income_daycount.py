"""Day counts and regular schedules, with arithmetic"""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import date, datetime

import pytest

from markets_workbench.fixed_income.daycount import (
    ACT_ACT,
    THIRTY_360,
    accrual_fraction,
    days_30_360,
    days_actual,
)
from markets_workbench.fixed_income.schedule import (
    Bond,
    CallOption,
    accrued_interest,
    cash_flows,
    coupon_dates,
    next_coupon_date,
    period_fraction,
    previous_coupon_date,
)


@pytest.mark.parametrize(
    "start,end,expected",
    [
        (date(2026, 1, 31), date(2026, 2, 28), 28),  # 30 + 28 - 30, no February rule
        (date(2026, 1, 30), date(2026, 3, 31), 60),  # 60 + 30 - 30
        (date(2026, 2, 15), date(2026, 8, 15), 180),
        (date(2026, 5, 15), date(2026, 7, 1), 46),  # 60 + 1 - 15
    ],
)
def test_corporate_day_count(start, end, expected):
    assert days_30_360(start, end) == expected


def test_actual_days_and_accrual_fractions():
    start, end, due = date(2026, 5, 15), date(2026, 7, 1), date(2026, 11, 15)
    assert days_actual(start, end) == 47
    assert days_actual(start, due) == 184
    assert accrual_fraction(start, end, due, THIRTY_360) == pytest.approx(46 / 180)
    assert accrual_fraction(start, end, due, ACT_ACT) == pytest.approx(47 / 184)
    # Leap-year actual denominator includes February 29.
    assert days_actual(date(2024, 1, 1), date(2024, 7, 1)) == 182


@pytest.mark.parametrize("convention,accrued", [(THIRTY_360, 0.511111), (ACT_ACT, 0.510870)])
def test_accrued_interest(convention, accrued):
    bond = Bond(0.04, date(2030, 11, 15), day_count=convention)
    # Semiannual coupon = 100 * 4% / 2 = 2; multiply by 46/180 or 47/184.
    assert accrued_interest(bond, date(2026, 7, 1)) == pytest.approx(accrued, abs=1e-6)
    assert accrued_interest(bond, date(2026, 11, 15)) == 0
    assert period_fraction(bond, date(2026, 11, 15)) == 1


def test_coupon_boundaries_and_call_flows():
    settled = date(2026, 11, 15)
    bond = Bond(0.06, date(2031, 11, 15))
    assert previous_coupon_date(bond, settled) == settled
    assert next_coupon_date(bond, settled) == date(2027, 5, 15)
    assert len(coupon_dates(bond, settled)) == 10
    assert all(cf.date > settled for cf in cash_flows(bond, settled))
    assert cash_flows(bond, settled)[-1].total == 103
    # On Nov 14: 179/180 of the coupon is accrued.
    assert accrued_interest(bond, date(2026, 11, 14)) == pytest.approx(3 * 179 / 180)
    redeemed = cash_flows(bond, settled, redemption=CallOption(date(2028, 11, 15), 102))
    assert len(redeemed) == 4
    assert redeemed[-1].total == 105
    assert sum(cf.principal for cf in redeemed) == 102
    with pytest.raises(ValueError, match="coupon date"):
        cash_flows(bond, settled, redemption=CallOption(date(2028, 10, 15), 102))


@pytest.mark.parametrize("frequency,months", [(1, 12), (2, 6), (4, 3), (12, 1)])
def test_frequency_and_frozen_inputs(frequency, months):
    bond = Bond(0.06, date(2027, 11, 15), frequency=frequency, calls=[])
    assert bond.calls == ()
    assert bond.months_per_period == months
    assert len(coupon_dates(bond, date(2026, 11, 15))) == frequency
    assert bond.coupon == 6 / frequency
    # Half of each regular 30/360 period has accrued.
    start = date(2026, 11, 15)
    due = next_coupon_date(bond, start)
    assert accrual_fraction(start, due, due, THIRTY_360, frequency=frequency) == 1
    with pytest.raises(FrozenInstanceError):
        bond.face = 200


def test_schedule_is_anchored_at_maturity_not_at_the_previous_clamped_date():
    bond = Bond(0.04, date(2028, 8, 31))
    assert coupon_dates(bond, date(2027, 1, 1)) == [
        date(2027, 2, 28),
        date(2027, 8, 31),
        date(2028, 2, 29),
        date(2028, 8, 31),
    ]


@pytest.mark.parametrize("settled", [date(2027, 8, 28), date(2027, 8, 29)])
def test_unsupported_february_convention_cannot_create_a_negative_discount_period(settled):
    bond = Bond(0.04, date(2028, 8, 31))
    # Basic 30/360 counts 180 or 181 days before the Aug 31 coupon, exhausting the period.
    # This case needs a February/EOM convention outside the supported basic rule.
    with pytest.raises(ValueError, match="day-count convention"):
        period_fraction(bond, settled)
    with pytest.raises(ValueError, match="day-count convention"):
        accrued_interest(bond, settled)
    actual = Bond(0.04, date(2028, 8, 31), day_count=ACT_ACT)
    assert period_fraction(actual, settled) == pytest.approx((date(2027, 8, 31) - settled).days / 184)
    assert 0 <= accrued_interest(actual, settled) < actual.coupon


def test_bad_day_counts_and_settlements():
    start, end = date(2026, 5, 15), date(2026, 11, 15)
    with pytest.raises(ValueError):
        accrual_fraction(start, start, end, "ACT/360")
    with pytest.raises(ValueError):
        days_actual(end, start)
    with pytest.raises(ValueError):
        days_actual(datetime(2026, 5, 15), end)
    with pytest.raises(ValueError):
        accrual_fraction(start, end, start, THIRTY_360)
    with pytest.raises(ValueError):
        next_coupon_date(Bond(0.04, end), end)
