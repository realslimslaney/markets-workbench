"""Loan and mortgage amortization in pure standard-library Python.

``excel`` adds xlsxwriter for the workbook export; the Excel valuation model reuses its
cell formats.
"""

from markets_workbench.loans.core import (
    AmortizingLoan,
    ExtraPayment,
    RecurringExtra,
    add_months,
    savings_vs_baseline,
    without_extras,
)
from markets_workbench.loans.excel import build_workbook
from markets_workbench.loans.mortgage import MortgageScenario

__all__ = [
    "AmortizingLoan",
    "ExtraPayment",
    "MortgageScenario",
    "RecurringExtra",
    "add_months",
    "build_workbook",
    "savings_vs_baseline",
    "to_polars",
    "without_extras",
]


def to_polars(rows: list[dict]):
    """Schedule rows as a Polars DataFrame (repo-side convenience only)."""
    import polars as pl

    return pl.DataFrame(rows)
