"""Coupon accrual day counts, with no network or third-party imports.

Standard bond market conventions, accrued interest:
AI = coupon * elapsed fraction. ACT/ACT uses actual days in the coupon period.
Corporate 30/360 uses 360/f days per period and the basic US day-31 adjustment
(SIFMA Standard Securities Calculation Methods). February-specific US rules and
30E/360 are deliberately outside this convention.
"""

from __future__ import annotations

from datetime import date, datetime

THIRTY_360 = "30/360"
ACT_ACT = "ACT/ACT"
DAY_COUNTS: tuple[str, ...] = (THIRTY_360, ACT_ACT)


def _date(value: date) -> None:
    if not isinstance(value, date) or isinstance(value, datetime):
        raise ValueError("dates must be datetime.date without a time part")


def _ordered(start: date, end: date) -> None:
    _date(start)
    _date(end)
    if end < start:
        raise ValueError("end must not precede start")


def days_30_360(start: date, end: date) -> int:
    """Basic US 30/360, without February-specific end-of-month adjustments."""
    _ordered(start, end)
    d1 = min(start.day, 30)
    d2 = 30 if end.day == 31 and start.day in (30, 31) else end.day
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + d2 - d1


def days_actual(start: date, end: date) -> int:
    """Actual calendar days between ordered date-only endpoints."""
    _ordered(start, end)
    return (end - start).days


def accrual_fraction(
    start: date,
    end: date,
    period_end: date,
    convention: str,
    *,
    frequency: int = 2,
) -> float:
    """Elapsed part of a regular coupon period; frequency defaults to semiannual.

    The optional frequency supports the Bond API's annual, quarterly and monthly
    coupons while preserving the four-argument semiannual convention in the brief.
    """
    _ordered(start, end)
    _ordered(start, period_end)
    if period_end == start or end > period_end:
        raise ValueError("accrual dates must lie within a positive coupon period")
    if (
        isinstance(frequency, bool)
        or not isinstance(frequency, int)
        or frequency not in (1, 2, 4, 12)
    ):
        raise ValueError("frequency must be 1, 2, 4 or 12")
    if convention == THIRTY_360:
        return days_30_360(start, end) / (360 / frequency)
    if convention == ACT_ACT:
        return days_actual(start, end) / days_actual(start, period_end)
    raise ValueError(f"day count must be one of {DAY_COUNTS}")
