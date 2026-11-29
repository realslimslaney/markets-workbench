"""Mortgage scenario math: a home loan plus the monthly costs of owning.

Pure standard-library code; see the note in ``core.py``. Column semantics mirror a
mortgage sandbox workbook: "other expenses" are HOA + property taxes + insurance +
PMI (PMI drops once the balance falls under 80% of the original property
value), and "accounting expense" is everything paid that month that did not
become equity (interest + other expenses).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

try:  # repo package layout
    from .core import AmortizingLoan, ExtraPayment, RecurringExtra, savings_vs_baseline
except ImportError:  # flat file layout inside the in-browser app bundle
    from core import AmortizingLoan, ExtraPayment, RecurringExtra, savings_vs_baseline


@dataclass
class MortgageScenario:
    """A fixed-rate mortgage described by the purchase, not just the note.

    Args:
        property_value: Purchase price of the home.
        down_payment: Cash paid up front; the loan is the remainder.
        annual_rate: Quoted annual mortgage rate as a decimal.
        term_months: Loan term in months.
        first_payment_date: Due date of the first monthly payment.
        rate_convention: See ``AmortizingLoan``.
        hoa_monthly: HOA dues per month.
        property_tax_rate: Annual property tax as a fraction of property value.
        insurance_monthly: Homeowners insurance per month.
        pmi_monthly: PMI per month while the balance is at least 80% of the
            original property value (0 if none).
        rentable_rooms: Rooms you could rent out; used for per-room breakeven rent.
        extra_payments / recurring_extras: Extra principal, as in ``AmortizingLoan``.
    """

    property_value: float
    down_payment: float
    annual_rate: float
    term_months: int
    first_payment_date: date
    rate_convention: str = "nominal"
    hoa_monthly: float = 0.0
    property_tax_rate: float = 0.0
    insurance_monthly: float = 0.0
    pmi_monthly: float = 0.0
    rentable_rooms: int = 0
    extra_payments: list[ExtraPayment] = field(default_factory=list)
    recurring_extras: list[RecurringExtra] = field(default_factory=list)

    @property
    def loan_amount(self) -> float:
        return self.property_value - self.down_payment

    @property
    def loan(self) -> AmortizingLoan:
        return AmortizingLoan(
            principal=self.loan_amount,
            annual_rate=self.annual_rate,
            term_months=self.term_months,
            first_payment_date=self.first_payment_date,
            rate_convention=self.rate_convention,
            extra_payments=self.extra_payments,
            recurring_extras=self.recurring_extras,
        )

    @property
    def property_tax_monthly(self) -> float:
        return self.property_tax_rate * self.property_value / 12

    def other_expenses(self, ending_balance: float) -> float:
        """Non-loan monthly cost of owning; PMI included until LTV drops below 80%."""
        pmi = self.pmi_monthly if ending_balance >= 0.8 * self.property_value else 0.0
        return self.hoa_monthly + self.property_tax_monthly + self.insurance_monthly + pmi

    def schedule(self) -> list[dict]:
        """Loan schedule extended with the ownership-cost columns.

        Adds to each ``AmortizingLoan.schedule()`` row:
            other_expenses, total_payment (P&I + extra principal + other
            expenses), accounting_expense (interest + other expenses, the
            month's true cost of owning), equity_share_of_pi and
            equity_share_of_total (principal as a share of P&I / of total cash out).
            Both count extra principal in the principal and in the cash it is a share of,
            so each stays between 0 and 1.
        """
        rows = self.loan.schedule()
        for row in rows:
            other = self.other_expenses(row["ending_balance"])
            principal = row["scheduled_principal"] + row["extra_principal"]
            pi_paid = row["payment"] + row["extra_principal"]
            total = pi_paid + other
            row["other_expenses"] = other
            row["total_payment"] = total
            row["accounting_expense"] = row["interest"] + other
            row["equity_share_of_pi"] = principal / pi_paid if pi_paid else 0.0
            row["equity_share_of_total"] = principal / total if total else 0.0
        return rows

    def pmi_drop_date(self) -> date | None:
        """Due date of the first payment with no PMI charge, or None if PMI never applies."""
        if self.pmi_monthly <= 0:
            return None
        for row in self.schedule():
            if row["ending_balance"] < 0.8 * self.property_value:
                return row["date"]
        return None

    def breakeven_rent(self) -> float:
        """First-month accounting expense: the rent at which owning costs nothing
        (interest + taxes + insurance + HOA + PMI; principal is equity, not cost)."""
        rows = self.schedule()
        return rows[0]["accounting_expense"] if rows else 0.0

    def breakeven_rent_per_room(self) -> float | None:
        """Breakeven rent split across rentable rooms; None when there are no rooms."""
        if self.rentable_rooms <= 0:
            return None
        return self.breakeven_rent() / self.rentable_rooms

    def summary(self) -> dict:
        """Headline figures for the scenario.

        Returns:
            Dict with: loan_amount, down_payment_pct, monthly_payment (P&I),
            other_expenses_first (month 1), total_monthly_first (P&I + other,
            before extras), accounting_expense_first, breakeven_rent,
            breakeven_rent_per_room, pmi_drop_date, total_interest, total_paid,
            payoff_date, months_to_payoff, interest_saved, months_saved.
        """
        loan = self.loan
        loan_summary = loan.summary()
        savings = savings_vs_baseline(loan)
        rows = self.schedule()
        first_other = rows[0]["other_expenses"] if rows else 0.0
        return {
            "loan_amount": self.loan_amount,
            "down_payment_pct": (
                self.down_payment / self.property_value if self.property_value else 0.0
            ),
            "monthly_payment": loan_summary["monthly_payment"],
            "other_expenses_first": first_other,
            "total_monthly_first": loan_summary["monthly_payment"] + first_other,
            "accounting_expense_first": rows[0]["accounting_expense"] if rows else 0.0,
            "breakeven_rent": self.breakeven_rent(),
            "breakeven_rent_per_room": self.breakeven_rent_per_room(),
            "pmi_drop_date": self.pmi_drop_date(),
            "total_interest": loan_summary["total_interest"],
            "total_paid": loan_summary["total_paid"],
            "payoff_date": loan_summary["payoff_date"],
            "months_to_payoff": loan_summary["months_to_payoff"],
            "interest_saved": savings["interest_saved"],
            "months_saved": savings["months_saved"],
        }
