"""Fixed-rate loan amortization math.

Pure standard-library code with no third-party imports, with a rate convention
toggle, deferment and start/stop recurring extra payments.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field, replace
from datetime import date

RATE_CONVENTIONS = ("nominal", "effective")
#: Longest repayment a schedule runs: a payment that only just covers the interest would
#: take centuries, so it is refused instead of cut short with principal still owed.
MAX_SCHEDULE_MONTHS = 1200


def add_months(d: date, months: int) -> date:
    """Add calendar months to a date, clamping the day (Jan 31 + 1mo -> Feb 28)."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    day = min(d.day, calendar.monthrange(year, month + 1)[1])
    return date(year, month + 1, day)


@dataclass(frozen=True)
class ExtraPayment:
    """One-off extra principal payment, applied at the first payment due on/after ``date``."""

    date: date
    amount: float


@dataclass(frozen=True)
class RecurringExtra:
    """Recurring monthly extra principal for payments due in ``start_date``..``end_date``
    (inclusive; ``end_date=None`` runs until payoff). Overlapping entries stack."""

    start_date: date
    amount: float
    end_date: date | None = None

    def applies_on(self, due: date) -> bool:
        return self.start_date <= due and (self.end_date is None or due <= self.end_date)


@dataclass
class AmortizingLoan:
    """A fixed-rate, monthly-pay amortizing loan (mortgage, auto, student, personal).

    Args:
        principal: Amount borrowed.
        annual_rate: Quoted annual interest rate as a decimal (e.g. 0.065).
        term_months: Repayment term in months (e.g. 360).
        first_payment_date: Due date of the first regular payment.
        rate_convention: "nominal" divides the annual rate by 12 (how US
            servicers amortize); "effective" compounds, (1+r)^(1/12)-1.
        payment_override: Servicer's actual payment if it differs from the
            annuity formula by rounding. None computes it.
        deferment_months: Months before the first payment during which nothing
            is paid (e.g. in school). The model compounds interest monthly and
            carries the grown balance into repayment unless ``subsidized``.
        subsidized: No interest accrues during deferment (subsidized student loans).
        extra_payments: One-off extra principal payments.
        recurring_extras: Monthly extra principal entries with start/stop dates.

    Extra principal keeps the payment constant and shortens the tail (no
    recast); the final payment shrinks to retire the balance. Extras dated
    during deferment are applied at the first regular payment.

    Example:
        >>> loan = AmortizingLoan(300_000, 0.0375, 360, date(2019, 7, 1))
        >>> round(loan.scheduled_payment, 2)
        1389.35
    """

    principal: float
    annual_rate: float
    term_months: int
    first_payment_date: date
    rate_convention: str = "nominal"
    payment_override: float | None = None
    deferment_months: int = 0
    subsidized: bool = False
    extra_payments: list[ExtraPayment] = field(default_factory=list)
    recurring_extras: list[RecurringExtra] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.rate_convention not in RATE_CONVENTIONS:
            raise ValueError(f"rate_convention must be one of {RATE_CONVENTIONS}")

    @property
    def monthly_rate(self) -> float:
        if self.rate_convention == "effective":
            return (1 + self.annual_rate) ** (1 / 12) - 1
        return self.annual_rate / 12

    @property
    def capitalized_principal(self) -> float:
        """Balance when repayment starts: principal plus any deferment interest."""
        if self.subsidized or self.deferment_months == 0:
            return float(self.principal)
        return self.principal * (1 + self.monthly_rate) ** self.deferment_months

    @property
    def scheduled_payment(self) -> float:
        """Monthly payment (annuity formula on the capitalized balance, unless overridden)."""
        if self.payment_override is not None:
            return self.payment_override
        r = self.monthly_rate
        balance = self.capitalized_principal
        if r == 0:
            return balance / self.term_months
        return balance * r / (1 - (1 + r) ** -self.term_months)

    def payment_date(self, payment_number: int) -> date:
        """Due date of the nth regular payment (1-indexed)."""
        return add_months(self.first_payment_date, payment_number - 1)

    def schedule(self) -> list[dict]:
        """Full amortization table, one row per month (deferment then repayment).

        Returns:
            List of row dicts with keys [payment_number, date, phase,
            beginning_balance, payment, interest, scheduled_principal,
            extra_principal, ending_balance, cumulative_interest]. ``interest``
            is the interest accrued that month whether paid or capitalized;
            during deferment ``payment`` is 0 and the balance grows (unless
            subsidized).
        """
        payment = self.scheduled_payment
        r = self.monthly_rate
        if self.capitalized_principal > 0 and payment <= self.capitalized_principal * r:
            raise ValueError(
                f"Payment {payment:.2f} does not cover first-month interest; "
                "loan would negatively amortize."
            )

        rows: list[dict] = []
        cumulative_interest = 0.0
        row_number = 0

        balance = float(self.principal)
        for k in range(self.deferment_months):
            row_number += 1
            due = add_months(self.first_payment_date, k - self.deferment_months)
            accrued = 0.0 if self.subsidized else balance * r
            cumulative_interest += accrued
            rows.append(
                {
                    "payment_number": row_number,
                    "date": due,
                    "phase": "deferment",
                    "beginning_balance": balance,
                    "payment": 0.0,
                    "interest": accrued,
                    "scheduled_principal": 0.0,
                    "extra_principal": 0.0,
                    "ending_balance": balance + accrued,
                    "cumulative_interest": cumulative_interest,
                }
            )
            balance += accrued

        extras = sorted(self.extra_payments, key=lambda e: e.date)
        extra_idx = 0
        n = 0
        # A low payment_override can stretch well past the stated term; the schedule runs to
        # the real payoff, so the summary never reports one with principal still owed.
        while balance > 0.005:
            if n >= MAX_SCHEDULE_MONTHS:
                raise ValueError(
                    f"Payment {payment:.2f} does not pay off the loan within "
                    f"{MAX_SCHEDULE_MONTHS // 12} years; raise the payment."
                )
            n += 1
            row_number += 1
            due = self.payment_date(n)
            interest = balance * r
            scheduled_principal = min(payment - interest, balance)
            extra = sum(e.amount for e in self.recurring_extras if e.applies_on(due))
            while extra_idx < len(extras) and extras[extra_idx].date <= due:
                extra += extras[extra_idx].amount
                extra_idx += 1
            extra = max(0.0, min(extra, balance - scheduled_principal))
            ending = balance - scheduled_principal - extra
            cumulative_interest += interest
            rows.append(
                {
                    "payment_number": row_number,
                    "date": due,
                    "phase": "repayment",
                    "beginning_balance": balance,
                    "payment": interest + scheduled_principal,
                    "interest": interest,
                    "scheduled_principal": scheduled_principal,
                    "extra_principal": extra,
                    "ending_balance": ending,
                    "cumulative_interest": cumulative_interest,
                }
            )
            balance = ending

        return rows

    def summary(self) -> dict:
        """Key loan statistics derived from the schedule.

        Returns:
            Dict with: monthly_payment, capitalized_principal, total_paid,
            total_interest, payoff_date, months_to_payoff (repayment months).
        """
        rows = self.schedule()
        repayment = [row for row in rows if row["phase"] == "repayment"]
        return {
            "monthly_payment": self.scheduled_payment,
            "capitalized_principal": self.capitalized_principal,
            "total_paid": sum(row["payment"] + row["extra_principal"] for row in rows),
            "total_interest": rows[-1]["cumulative_interest"] if rows else 0.0,
            "payoff_date": rows[-1]["date"] if rows else None,
            "months_to_payoff": len(repayment),
        }


def without_extras(loan: AmortizingLoan) -> AmortizingLoan:
    """The same loan with no extra payments (the baseline for savings math)."""
    return replace(loan, extra_payments=[], recurring_extras=[])


def savings_vs_baseline(loan: AmortizingLoan) -> dict:
    """Interest and time saved by the loan's extra payments vs paying none.

    Returns:
        Dict with: interest_saved, months_saved (0/0.0 when there are no extras).
    """
    if not loan.extra_payments and not loan.recurring_extras:
        return {"interest_saved": 0.0, "months_saved": 0}
    actual = loan.summary()
    baseline = without_extras(loan).summary()
    return {
        "interest_saved": baseline["total_interest"] - actual["total_interest"],
        "months_saved": baseline["months_to_payoff"] - actual["months_to_payoff"],
    }
