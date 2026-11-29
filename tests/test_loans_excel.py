"""Tests for markets_workbench.loans.excel — workbook structure and no-tracking guarantees."""

import io
from datetime import date

import openpyxl
import pytest

from markets_workbench.loans.core import AmortizingLoan
from markets_workbench.loans.excel import build_workbook

PAGE_URL = "https://example.com/loans.html"


@pytest.fixture
def workbook() -> openpyxl.Workbook:
    loan = AmortizingLoan(10_000.0, 0.06, 12, date(2026, 8, 1))
    rows = loan.schedule()
    data = build_workbook(
        tool_name="General Loan",
        page_url=PAGE_URL,
        inputs=[
            ("Amount borrowed", 10_000.0, "usd"),
            ("Annual interest rate", 0.06, "pct"),
            ("Term (months)", 12, "int"),
            ("First payment date", date(2026, 8, 1), "date"),
        ],
        summary=[
            ("Monthly payment", loan.scheduled_payment, "usd"),
            ("Payoff date", rows[-1]["date"], "date"),
        ],
        columns=[
            ("payment_number", "Payment #", "int"),
            ("date", "Date", "date"),
            ("payment", "Payment", "usd"),
            ("interest", "Interest", "usd"),
            ("ending_balance", "Ending balance", "usd"),
        ],
        rows=rows,
        notes=["Interest = beginning balance x (annual rate / 12)."],
    )
    return openpyxl.load_workbook(io.BytesIO(data))


class TestWorkbookStructure:
    def test_sheet_names(self, workbook):
        assert workbook.sheetnames == ["Inputs", "Summary", "Amortization"]

    def test_inputs_sheet_lists_every_input(self, workbook):
        labels = [c.value for (c,) in workbook["Inputs"].iter_rows(min_col=1, max_col=1)]
        for expected in (
            "Amount borrowed",
            "Annual interest rate",
            "Term (months)",
            "First payment date",
            "How the fields relate",
        ):
            assert expected in labels

    def test_amortization_headers_and_rows(self, workbook):
        sheet = workbook["Amortization"]
        assert [c.value for c in sheet[1]] == [
            "Payment #",
            "Date",
            "Payment",
            "Interest",
            "Ending balance",
        ]
        assert sheet.max_row == 13  # header + 12 payments
        assert sheet.cell(row=13, column=5).value == pytest.approx(0.0, abs=0.01)


class TestNoTracking:
    def test_only_hyperlink_is_the_site_page(self, workbook):
        links = [
            cell.hyperlink.target
            for sheet in workbook.worksheets
            for row in sheet.iter_rows()
            for cell in row
            if cell.hyperlink is not None
        ]
        assert links == [PAGE_URL]

    def test_all_cells_are_values_not_formulas(self, workbook):
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    assert cell.data_type != "f", f"formula found at {sheet.title}!{cell.coordinate}"
