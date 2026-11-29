"""Tests for markets_workbench.loans.mortgage (sandbox-workbook semantics)."""

from datetime import date

import pytest

from markets_workbench.loans.core import RecurringExtra
from markets_workbench.loans.mortgage import MortgageScenario


@pytest.fixture
def scenario() -> MortgageScenario:
    """5% down at 3.125% (effective convention), with all ownership costs."""
    return MortgageScenario(
        property_value=320_000.0,
        down_payment=16_000.0,
        annual_rate=0.03125,
        term_months=360,
        first_payment_date=date(2026, 8, 1),
        rate_convention="effective",
        hoa_monthly=100.0,
        property_tax_rate=0.01,
        insurance_monthly=100.0,
        pmi_monthly=90.0,
        rentable_rooms=2,
    )


class TestScenarioBasics:
    def test_loan_amount_and_payment(self, scenario):
        assert scenario.loan_amount == 304_000.0
        assert scenario.summary()["down_payment_pct"] == pytest.approx(0.05)
        assert scenario.loan.scheduled_payment == pytest.approx(1295.01, abs=0.01)

    def test_property_tax_monthly(self, scenario):
        assert scenario.property_tax_monthly == pytest.approx(0.01 * 320_000 / 12)


class TestOwnershipColumns:
    def test_first_month_other_expenses_include_pmi(self, scenario):
        first = scenario.schedule()[0]
        expected_other = 100.0 + (0.01 * 320_000 / 12) + 100.0 + 90.0
        assert first["other_expenses"] == pytest.approx(expected_other)
        assert first["total_payment"] == pytest.approx(first["payment"] + expected_other)

    def test_accounting_expense_is_cost_not_equity(self, scenario):
        # First-month interest on 304k at the effective monthly rate -> $780.55
        first = scenario.schedule()[0]
        assert first["interest"] == pytest.approx(780.55, abs=0.01)
        assert first["accounting_expense"] == pytest.approx(
            first["interest"] + first["other_expenses"]
        )
        assert first["accounting_expense"] == pytest.approx(
            first["total_payment"] - first["scheduled_principal"]
        )

    def test_equity_shares(self, scenario):
        first = scenario.schedule()[0]
        assert first["equity_share_of_pi"] == pytest.approx(
            first["scheduled_principal"] / first["payment"]
        )
        assert 0 < first["equity_share_of_total"] < first["equity_share_of_pi"] < 1

    def test_pmi_drops_at_80_pct_ltv(self, scenario):
        rows = scenario.schedule()
        # Balance first falls below 80% of 320k (256k) at payment 84
        assert rows[82]["other_expenses"] == pytest.approx(rows[0]["other_expenses"])
        assert rows[83]["other_expenses"] == pytest.approx(rows[0]["other_expenses"] - 90.0)
        assert scenario.pmi_drop_date() == rows[83]["date"]

    def test_no_pmi_means_no_drop_date(self, scenario):
        scenario.pmi_monthly = 0.0
        assert scenario.pmi_drop_date() is None


class TestBreakevenRent:
    def test_whole_property(self, scenario):
        first = scenario.schedule()[0]
        assert scenario.breakeven_rent() == pytest.approx(first["accounting_expense"])

    def test_per_room(self, scenario):
        assert scenario.breakeven_rent_per_room() == pytest.approx(scenario.breakeven_rent() / 2)

    def test_no_rooms_is_none(self, scenario):
        scenario.rentable_rooms = 0
        assert scenario.breakeven_rent_per_room() is None


class TestSummary:
    def test_headline_fields(self, scenario):
        summary = scenario.summary()
        assert summary["monthly_payment"] == pytest.approx(1295.01, abs=0.01)
        assert summary["total_monthly_first"] == pytest.approx(
            summary["monthly_payment"] + summary["other_expenses_first"]
        )
        assert summary["breakeven_rent"] == pytest.approx(summary["accounting_expense_first"])
        assert summary["months_to_payoff"] == 360
        assert summary["interest_saved"] == 0.0

    def test_extras_flow_through_to_savings(self, scenario):
        scenario.recurring_extras = [RecurringExtra(date(2027, 1, 1), 300.0)]
        summary = scenario.summary()
        assert summary["interest_saved"] > 0
        assert summary["months_saved"] > 0
        assert summary["months_to_payoff"] < 360

    def test_equity_shares_count_extra_principal_in_the_cash_too(self, scenario):
        """Principal over P&I paid, both with the extra: a $300 extra lifts the share but
        never past 100 percent."""
        scenario.recurring_extras = [RecurringExtra(date(2027, 1, 1), 300.0)]
        rows = scenario.schedule()
        extra = next(r for r in rows if r["extra_principal"] > 0)
        principal = extra["scheduled_principal"] + extra["extra_principal"]
        assert extra["equity_share_of_pi"] == pytest.approx(
            principal / (extra["payment"] + extra["extra_principal"])
        )
        assert all(0 <= r["equity_share_of_pi"] <= 1 for r in rows)
        assert all(0 <= r["equity_share_of_total"] <= r["equity_share_of_pi"] for r in rows)
