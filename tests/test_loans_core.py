"""Tests for markets_workbench.loans.core."""

from datetime import date

import pytest

from markets_workbench.loans.core import (
    AmortizingLoan,
    ExtraPayment,
    RecurringExtra,
    add_months,
    savings_vs_baseline,
    without_extras,
)


@pytest.fixture
def loan() -> AmortizingLoan:
    return AmortizingLoan(
        principal=300_000.0,
        annual_rate=0.0375,
        term_months=360,
        first_payment_date=date(2019, 7, 1),
    )


class TestAddMonths:
    def test_simple(self):
        assert add_months(date(2024, 1, 15), 1) == date(2024, 2, 15)

    def test_day_clamps(self):
        assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
        assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)

    def test_year_rollover_and_negative(self):
        assert add_months(date(2024, 11, 30), 3) == date(2025, 2, 28)
        assert add_months(date(2024, 3, 31), -1) == date(2024, 2, 29)
        assert add_months(date(2026, 7, 1), -60) == date(2021, 7, 1)


class TestScheduledPayment:
    def test_annuity_formula(self, loan):
        # 300k at 3.75% over 360 months -> $1,389.35 (standard calculator value)
        assert loan.scheduled_payment == pytest.approx(1389.35, abs=0.01)

    def test_override_wins(self, loan):
        loan.payment_override = 1400.0
        assert loan.scheduled_payment == 1400.0

    def test_zero_rate(self):
        m = AmortizingLoan(120_000.0, 0.0, 120, date(2020, 1, 1))
        assert m.scheduled_payment == pytest.approx(1000.0)

    def test_effective_convention(self):
        m = AmortizingLoan(304_000.0, 0.03125, 360, date(2026, 8, 1), rate_convention="effective")
        assert m.monthly_rate == pytest.approx(1.03125 ** (1 / 12) - 1)
        assert m.scheduled_payment == pytest.approx(1295.01, abs=0.01)

    def test_nominal_convention_pays_more_for_same_quoted_rate(self):
        nominal = AmortizingLoan(304_000.0, 0.03125, 360, date(2026, 8, 1))
        assert nominal.scheduled_payment == pytest.approx(1302.26, abs=0.01)
        effective = AmortizingLoan(
            304_000.0, 0.03125, 360, date(2026, 8, 1), rate_convention="effective"
        )
        assert nominal.scheduled_payment > effective.scheduled_payment

    def test_unknown_convention_raises(self):
        with pytest.raises(ValueError, match="rate_convention"):
            AmortizingLoan(1000.0, 0.05, 12, date(2026, 1, 1), rate_convention="continuous")


class TestSchedule:
    def test_invariants(self, loan):
        rows = loan.schedule()
        assert len(rows) == 360
        assert rows[-1]["ending_balance"] == pytest.approx(0.0, abs=0.01)
        for row in rows:
            assert row["ending_balance"] < row["beginning_balance"]
            assert row["payment"] == pytest.approx(
                row["interest"] + row["scheduled_principal"], abs=1e-9
            )
            assert row["phase"] == "repayment"

    def test_first_row(self, loan):
        first = loan.schedule()[0]
        assert first["date"] == date(2019, 7, 1)
        assert first["payment_number"] == 1
        assert first["interest"] == pytest.approx(300_000 * 0.0375 / 12)

    def test_extra_payment_shortens_term_and_saves_interest(self, loan):
        base = loan.schedule()
        loan.extra_payments = [ExtraPayment(date(2021, 3, 1), 20_000.0)]
        with_extra = loan.schedule()
        assert len(with_extra) < len(base)
        assert with_extra[-1]["cumulative_interest"] < base[-1]["cumulative_interest"]
        march_2021 = next(r for r in with_extra if r["date"] == date(2021, 3, 1))
        assert march_2021["extra_principal"] == pytest.approx(20_000.0)

    def test_extra_payment_applied_at_first_due_on_or_after(self, loan):
        loan.extra_payments = [ExtraPayment(date(2021, 3, 15), 5_000.0)]
        rows = loan.schedule()
        by_date = {r["date"]: r["extra_principal"] for r in rows}
        assert by_date[date(2021, 3, 1)] == 0.0
        assert by_date[date(2021, 4, 1)] == pytest.approx(5_000.0)

    def test_extra_payment_capped_at_balance(self):
        m = AmortizingLoan(10_000.0, 0.06, 12, date(2024, 2, 1))
        m.extra_payments = [ExtraPayment(date(2024, 3, 1), 1_000_000.0)]
        rows = m.schedule()
        assert rows[-1]["ending_balance"] == pytest.approx(0.0, abs=0.01)
        assert len(rows) == 2  # paid off at the second payment

    def test_recurring_extra_start_stop_window(self, loan):
        loan.recurring_extras = [
            RecurringExtra(date(2020, 1, 1), 100.0, end_date=date(2020, 12, 31)),
            RecurringExtra(date(2020, 6, 1), 150.0, end_date=date(2020, 8, 1)),
        ]
        by_date = {r["date"]: r["extra_principal"] for r in loan.schedule()}
        assert by_date[date(2019, 12, 1)] == 0.0  # before either window
        assert by_date[date(2020, 1, 1)] == pytest.approx(100.0)
        assert by_date[date(2020, 7, 1)] == pytest.approx(250.0)  # overlapping entries stack
        assert by_date[date(2020, 9, 1)] == pytest.approx(100.0)  # second window closed
        assert by_date[date(2021, 1, 1)] == 0.0  # both closed

    def test_recurring_extra_open_ended_runs_to_payoff(self, loan):
        loan.recurring_extras = [RecurringExtra(date(2020, 1, 1), 500.0)]
        rows = loan.schedule()
        assert len(rows) < 360
        assert rows[-2]["extra_principal"] > 0.0

    def test_recurring_and_oneoff_combine(self, loan):
        loan.recurring_extras = [RecurringExtra(date(2020, 1, 1), 100.0)]
        loan.extra_payments = [ExtraPayment(date(2020, 3, 1), 5_000.0)]
        march = next(r for r in loan.schedule() if r["date"] == date(2020, 3, 1))
        assert march["extra_principal"] == pytest.approx(5_100.0)

    def test_negative_amortization_raises(self, loan):
        loan.payment_override = 100.0  # below first month interest (~$937.50)
        with pytest.raises(ValueError, match="does not cover"):
            loan.schedule()

    def test_a_low_override_runs_to_the_real_payoff(self):
        """$11 a month on $1,000 at 1% a month: about 241 payments, far past the 12-month
        term. The schedule runs to the end, so the summary's payoff is a real one."""
        slow = AmortizingLoan(1000.0, 0.12, 12, date(2026, 1, 1), payment_override=11.0)
        rows = slow.schedule()
        assert rows[-1]["ending_balance"] == pytest.approx(0.0, abs=0.01)
        assert len(rows) == pytest.approx(241, abs=1)  # ln(11) / ln(1.01)
        assert slow.summary()["months_to_payoff"] == len(rows)

    def test_a_payment_that_barely_covers_interest_is_refused(self):
        # one thousandth of a cent over the interest: ln(1e6) / ln(1.01), about 1,389 months
        crawl = AmortizingLoan(1000.0, 0.12, 12, date(2026, 1, 1), payment_override=10.00001)
        with pytest.raises(ValueError, match="does not pay off the loan within 100 years"):
            crawl.schedule()


class TestDeferment:
    @pytest.fixture
    def student(self) -> AmortizingLoan:
        return AmortizingLoan(
            principal=20_000.0,
            annual_rate=0.065,
            term_months=120,
            first_payment_date=date(2028, 6, 1),
            deferment_months=24,
        )

    def test_unsubsidized_capitalizes(self, student):
        assert student.capitalized_principal == pytest.approx(22_768.58, abs=0.01)
        rows = student.schedule()
        assert len(rows) == 24 + 120
        deferment = [r for r in rows if r["phase"] == "deferment"]
        assert len(deferment) == 24
        assert all(r["payment"] == 0.0 for r in deferment)
        assert deferment[0]["date"] == date(2026, 6, 1)  # 24 months before repayment
        assert deferment[-1]["ending_balance"] == pytest.approx(student.capitalized_principal)
        repayment = [r for r in rows if r["phase"] == "repayment"]
        assert repayment[0]["date"] == date(2028, 6, 1)
        assert repayment[0]["beginning_balance"] == pytest.approx(student.capitalized_principal)

    def test_subsidized_accrues_nothing(self, student):
        student.subsidized = True
        assert student.capitalized_principal == 20_000.0
        deferment = [r for r in student.schedule() if r["phase"] == "deferment"]
        assert all(r["interest"] == 0.0 for r in deferment)
        assert deferment[-1]["ending_balance"] == 20_000.0


class TestSummaryAndSavings:
    def test_summary(self, loan):
        summary = loan.summary()
        assert summary["monthly_payment"] == pytest.approx(1389.35, abs=0.01)
        assert summary["months_to_payoff"] == 360
        assert summary["payoff_date"] == date(2049, 6, 1)
        assert summary["total_interest"] == pytest.approx(summary["total_paid"] - 300_000.0, abs=0.01)

    def test_docstring_payment_value(self):
        # 100k at 6.5% over 120 months -> $1,135.48 (a worked example)
        m = AmortizingLoan(100_000.0, 0.065, 120, date(2026, 1, 1))
        assert m.scheduled_payment == pytest.approx(1135.48, abs=0.01)

    def test_no_extras_saves_nothing(self, loan):
        assert savings_vs_baseline(loan) == {"interest_saved": 0.0, "months_saved": 0}

    def test_extras_save_interest_and_time(self, loan):
        loan.recurring_extras = [RecurringExtra(date(2020, 1, 1), 200.0)]
        savings = savings_vs_baseline(loan)
        assert savings["interest_saved"] > 0
        assert savings["months_saved"] > 0

    def test_without_extras_strips_only_extras(self, loan):
        loan.extra_payments = [ExtraPayment(date(2020, 1, 1), 1_000.0)]
        base = without_extras(loan)
        assert base.extra_payments == [] and base.recurring_extras == []
        assert base.principal == loan.principal
        assert loan.extra_payments  # original untouched
