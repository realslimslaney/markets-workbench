"""Regular maturity-anchored coupon schedules and street-convention accrual.

Standard bond market conventions: accrued interest is
coupon times elapsed coupon-period fraction; discount exponents begin at w = 1 -
elapsed fraction. Only cash flows strictly after settlement are purchased.
Coupon dates are maturity minus whole periods using loans.core.add_months; clamping
does not implement a separate EOM issuance convention. Odd coupons are not modeled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date

from markets_workbench.fixed_income.daycount import DAY_COUNTS, THIRTY_360, _date, accrual_fraction
from markets_workbench.loans.core import add_months


@dataclass(frozen=True)
class CallOption:
    """Redemption on a coupon date at a price quoted per 100 face, independent of face."""

    date: date
    price: float

    def __post_init__(self) -> None:
        _date(self.date)
        if not math.isfinite(self.price) or self.price <= 0:
            raise ValueError("call price must be finite and positive")


@dataclass(frozen=True)
class Bond:
    """Regular bond terms; face scales cash amounts while prices remain quotes per 100."""

    coupon_rate: float
    maturity: date
    frequency: int = 2
    day_count: str = THIRTY_360
    face: float = 100.0
    calls: tuple[CallOption, ...] = ()

    def __post_init__(self) -> None:
        _date(self.maturity)
        if not math.isfinite(self.coupon_rate) or self.coupon_rate < 0:
            raise ValueError("coupon_rate must be finite and non-negative")
        if (
            isinstance(self.frequency, bool)
            or not isinstance(self.frequency, int)
            or self.frequency not in (1, 2, 4, 12)
        ):
            raise ValueError("frequency must be 1, 2, 4 or 12")
        if self.day_count not in DAY_COUNTS:
            raise ValueError(f"day_count must be one of {DAY_COUNTS}")
        if not math.isfinite(self.face) or self.face <= 0:
            raise ValueError("face must be finite and positive")
        object.__setattr__(self, "calls", tuple(self.calls))
        previous = None
        for call in self.calls:
            if not isinstance(call, CallOption):
                raise ValueError("calls must contain CallOption values")
            if call.date >= self.maturity or (previous is not None and call.date <= previous):
                raise ValueError("call dates must increase strictly and precede maturity")
            if not _on_coupon_date(self, call.date):
                raise ValueError("call dates must be coupon dates")
            previous = call.date

    @property
    def coupon(self) -> float:
        """One coupon in actual cash units for this face amount."""
        return self.face * self.coupon_rate / self.frequency

    @property
    def months_per_period(self) -> int:
        """Whole months between regular coupon dates."""
        return 12 // self.frequency


@dataclass(frozen=True)
class CashFlow:
    """Contractual coupon and principal in actual face-scaled cash units."""

    date: date
    coupon: float
    principal: float

    @property
    def total(self) -> float:
        """Total coupon and principal cash paid on the flow date."""
        return self.coupon + self.principal


def _per_100(bond: Bond) -> Bond:
    """Use a common quote notional before cash-flow arithmetic and solving."""
    return bond if bond.face == 100.0 else replace(bond, face=100.0)


def _on_coupon_date(bond: Bond, day: date) -> bool:
    months = (bond.maturity.year - day.year) * 12 + bond.maturity.month - day.month
    return (
        months >= 0
        and months % bond.months_per_period == 0
        and add_months(bond.maturity, -months) == day
    )


def coupon_dates(bond: Bond, settlement: date) -> list[date]:
    """Maturity-anchored coupon dates strictly after settlement, ascending."""
    _date(settlement)
    dates = []
    offset = 0
    while True:
        day = add_months(bond.maturity, -offset * bond.months_per_period)
        if day <= settlement:
            break
        dates.append(day)
        offset += 1
    return dates[::-1]


def previous_coupon_date(bond: Bond, settlement: date) -> date:
    """Coupon date on or immediately before settlement; settlement must precede maturity."""
    _date(settlement)
    if settlement >= bond.maturity:
        raise ValueError("settlement must precede maturity")
    offset = 0
    while (day := add_months(bond.maturity, -offset * bond.months_per_period)) > settlement:
        offset += 1
    return day


def next_coupon_date(bond: Bond, settlement: date) -> date:
    """First coupon strictly after settlement; raise at or beyond maturity."""
    dates = coupon_dates(bond, settlement)
    if not dates:
        raise ValueError("settlement must precede maturity")
    return dates[0]


def cash_flows(
    bond: Bond, settlement: date, *, redemption: CallOption | None = None
) -> list[CashFlow]:
    """Contractual flows in actual cash units, optionally ending at a per-100 call quote."""
    dates = coupon_dates(bond, settlement)
    if redemption is not None:
        if redemption.date not in dates:
            raise ValueError("redemption must be a coupon date after settlement")
        dates = [day for day in dates if day <= redemption.date]
    principal = bond.face if redemption is None else bond.face * redemption.price / 100
    return [
        CashFlow(day, bond.coupon, principal if i == len(dates) - 1 else 0.0)
        for i, day in enumerate(dates)
    ]


def accrued_interest(bond: Bond, settlement: date) -> float:
    """Accrued coupon per 100 face; reject unsupported coupon-period fractions."""
    return _per_100(bond).coupon * _elapsed_fraction(bond, settlement)


def period_fraction(bond: Bond, settlement: date) -> float:
    """Share of the current coupon period still to run, in (0, 1]."""
    return 1 - _elapsed_fraction(bond, settlement)


def _elapsed_fraction(bond: Bond, settlement: date) -> float:
    previous = previous_coupon_date(bond, settlement)
    elapsed = accrual_fraction(
        previous,
        settlement,
        next_coupon_date(bond, settlement),
        bond.day_count,
        frequency=bond.frequency,
    )
    if not 0 <= elapsed < 1:
        raise ValueError(
            "coupon fraction is outside (0, 1]; this schedule needs another day-count convention"
        )
    return elapsed
