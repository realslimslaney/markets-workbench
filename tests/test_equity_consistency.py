"""Tests for the cross-check of a ticker's two assumption files (equity.consistency)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from markets_workbench.equity import consistency
from markets_workbench.equity import implied_report as ir
from markets_workbench.equity import valuation_config as vc
from tests.test_equity_valuation_live import ERP, RF, ROW

IMPLIED = """
[company]
ticker = "ABC"
name = "ABC Corp"
as_of = "2026-09-30"

[base]
revenue = {revenue}
operating_margin = {margin}
high_growth = 0.10
target_margin = {target}
cost_of_capital = {wacc}
cash = 0.0
debt = {debt}
shares = {shares}
horizon = {horizon}
margin_years = 5
sales_to_capital = {stc}
tax_rate = {tax}
terminal_growth = {growth}

[market]
price = {price}
"""


def _valuation(**changes) -> vc.ValuationConfig:
    data = vc.scaffold({**ROW, **changes}, risk_free=RF, equity_risk_premium=ERP)
    return vc.config_from_dict(tomllib.loads(vc.render_scaffold(data)))


def _implied(tmp_path: Path, valuation: vc.ValuationConfig, **changes) -> ir.ImpliedConfig:
    """A reverse-DCF file that agrees with ``valuation`` on every shared input, then ``changes``."""
    inputs = valuation.fcff_inputs()
    margin = inputs.ebit_margin if isinstance(inputs.ebit_margin, float) else inputs.ebit_margin[0]
    tax = inputs.tax_rate if isinstance(inputs.tax_rate, float) else inputs.tax_rate[0]
    values = {
        "revenue": inputs.revenue,
        "margin": margin,
        "target": margin,
        "wacc": inputs.wacc,
        "debt": valuation.market.net_debt,
        "shares": valuation.market.shares,
        "horizon": inputs.years,
        "stc": inputs.sales_to_capital or 2.0,
        "tax": tax,
        "growth": inputs.terminal_growth,
        "price": valuation.market.price,
        **changes,
    }
    folder = tmp_path / "implied"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "abc.toml"
    path.write_text(IMPLIED.format(**values), encoding="utf-8")
    return ir.load_config(path)


def test_matching_files_flag_nothing(tmp_path):
    valuation = _valuation(da_fy=None)  # no capex or D&A: the scaffold reinvests by sales to capital
    assert "sales_to_capital" in valuation.dcf
    frame = consistency.compare(valuation, _implied(tmp_path, valuation))
    assert frame.columns == list(consistency.SCHEMA)
    assert frame.get_column("input").to_list() == [c.label for c in consistency.CHECKS]
    assert consistency.differences(frame).is_empty()
    assert consistency.lines(frame) == []
    assert set(consistency.display(frame).get_column("Status")) == {"agrees"}


def test_differences_are_flagged_by_basis(tmp_path):
    valuation = _valuation(da_fy=None)
    stc = valuation.dcf["sales_to_capital"]
    implied = _implied(
        tmp_path,
        valuation,
        stc=stc * 3,  # relative: 67% of the larger value, past the 10% tolerance
        horizon=10,  # exact
        growth=valuation.dcf["terminal_growth"] + 0.015,  # absolute: 150 bp against 25 bp
        shares=valuation.market.shares * 1.005,  # relative: inside the 1% tolerance
    )
    frame = consistency.compare(valuation, implied)
    flagged = consistency.differences(frame).get_column("input").to_list()
    assert flagged == ["Sales to capital", "Explicit years", "Terminal growth"]
    row = frame.filter(frame["input"] == "Sales to capital").row(0, named=True)
    assert row["valuation_file"] == pytest.approx(stc)
    assert row["implied_file"] == pytest.approx(stc * 3)
    assert row["difference"] == pytest.approx(-2 / 3)
    assert row["basis"] == consistency.RELATIVE and row["differs"] is True
    growth = frame.filter(frame["input"] == "Terminal growth").row(0, named=True)
    assert growth["difference"] == pytest.approx(-0.015)
    text = consistency.lines(frame)
    assert len(text) == 3
    assert text[1] == "Explicit years: valuation file 5, reverse DCF file 10"
    assert text[2].startswith("Terminal growth: valuation file 2.50%, reverse DCF file 4.00%")
    shown = consistency.display(frame)
    assert shown.filter(shown["Input"] == "Explicit years").row(0) == (
        "Explicit years",
        "5",
        "10",
        "differs",
    )


def test_an_input_one_file_lacks_is_not_a_difference(tmp_path):
    valuation = _valuation()  # capex and D&A present: no sales to capital in [dcf]
    assert "sales_to_capital" not in valuation.dcf
    frame = consistency.compare(valuation, _implied(tmp_path, valuation))
    row = frame.filter(frame["input"] == "Sales to capital").row(0, named=True)
    assert row["valuation_file"] is None and row["differs"] is None
    assert consistency.differences(frame).is_empty()
    shown = consistency.display(frame)
    assert shown.filter(shown["Input"] == "Sales to capital")["Status"].item() == "n/a"


def test_for_ticker_finds_the_reverse_dcf_file(tmp_path):
    valuation = _valuation()
    assert consistency.for_ticker(valuation, tmp_path) is None  # no implied/abc.toml yet
    _implied(tmp_path, valuation, horizon=8)
    assert consistency.implied_path("ABC", tmp_path) == tmp_path / "implied" / "abc.toml"
    frame = consistency.for_ticker(valuation, tmp_path)
    assert frame is not None
    assert consistency.differences(frame).get_column("input").to_list() == ["Explicit years"]
