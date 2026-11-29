"""Tests for the formula-driven Excel valuation model (markets_workbench.equity.excel_model).

A synthetic screen row is seeded, run and written as a workbook, then read back with
openpyxl twice: with formulas (data_only=False), which tests/xlsx_eval.py recomputes
from the inputs, and with the cached values (data_only=True). Both must equal the
Python run.
"""

from __future__ import annotations

import copy
import tomllib
import zipfile
from dataclasses import replace
from pathlib import Path

import openpyxl
import polars as pl
import pytest

from markets_workbench.equity import excel_model as xm
from markets_workbench.equity import history as h
from markets_workbench.equity import valuation as v

from markets_workbench.equity import valuation_config as vc
from tests.test_equity_history import ALPHA, BETA, OLD_REVENUE, synthetic_frames
from tests.test_equity_valuation_config import ERP, INSURER, RF, ROW, _scores
from tests.xlsx_eval import Evaluator, XlError, parse

TOL = 1e-6


def _text(row: dict | None = None, **changes) -> str:
    data = vc.scaffold({**(row or ROW), **changes}, risk_free=RF, equity_risk_premium=ERP)
    return vc.render_scaffold(data)


def _build(tmp_path: Path, text: str | None = None, *, peers: bool = True, name: str = "ABC"):
    text = text or _text()
    config = vc.config_from_dict(tomllib.loads(text))
    frame = vc.peers_for(_scores(), config.company.ticker) if peers else None
    result = vc.run(config, frame)
    path = xm.build_valuation_workbook(
        config, result, peers=frame, path=tmp_path / f"{name}.xlsx", historical=ROW, source_text=text
    )
    return config, result, path


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("excel")
    config, result, path = _build(tmp)
    formulas = openpyxl.load_workbook(path, data_only=False)
    cached = openpyxl.load_workbook(path, data_only=True)
    return config, result, path, formulas, cached


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(b))


def _find(sheet, label: str, col: int = 1) -> int:
    for row in sheet.iter_rows(min_col=col, max_col=col):
        if row[0].value == label:
            return row[0].row
    raise AssertionError(f"{label!r} not found on {sheet.title}")


# ------------------------------------------------------------------ structure


def test_sheets_names_and_selector(built):
    config, _, _, wb, _ = built
    assert wb.sheetnames == list(xm.SHEETS)
    names = set(wb.defined_names)
    expected = {
        "rf",
        "erp",
        "beta_raw",
        "wacc_capm",
        "wacc",
        "g_terminal",
        "revenue_0",
        "share_price",
        "shares",
        "net_debt",
        "claims",
        "scenario",
        "capex_pct_y1",
        "da_pct_y1",
        "nwc_pct_y1",
        "value_per_share",
        "target_price",
        "m_ebitda",
    }
    expected |= {f"growth_y{t}" for t in range(1, 6)}
    expected |= {f"ebit_margin_y{t}" for t in range(1, 6)} | {f"tax_y{t}" for t in range(1, 6)}
    assert expected <= names
    assert "sales_to_capital" not in names  # capex mode
    sheet, coord = wb.defined_names["scenario"].attr_text.split("!")
    selector = wb[sheet][coord.replace("$", "")]
    assert selector.value == "base"  # the base scenario has no overrides
    validations = [dv for dv in wb[sheet].data_validations.dataValidation if dv.type == "list"]
    assert len(validations) == 1
    assert str(validations[0].sqref) == selector.coordinate
    assert validations[0].formula1 == '"dcf,bull,base,bear"'


def test_live_inputs_index_the_scenario_columns(built):
    _, _, _, wb, _ = built
    sheet, coord = wb.defined_names["growth_y3"].attr_text.split("!")
    formula = wb[sheet][coord.replace("$", "")].value
    assert formula.startswith("=INDEX(") and "MATCH(scenario," in formula


def test_projected_and_grid_cells_are_formulas(built):
    config, result, _, wb, _ = built
    projected = wb["Projected"]
    fcff_row = _find(projected, "FCFF: NOPAT - reinvestment")
    for col in range(3, 3 + result.inputs.years):
        assert str(projected.cell(fcff_row, col).value).startswith("=")
    revenue_row = _find(projected, "Revenue")
    assert projected.cell(revenue_row, 2).value == "=revenue_0"
    assert projected.cell(revenue_row, 3).value == f"=B{revenue_row}*(1+C{revenue_row - 1})"
    analysis = wb["Analysis"]
    for grid in config.grids:
        header = _find(analysis, f"{grid.rows[0]} (rows) by {grid.cols[0]} (columns)")
        for i in range(len(grid.rows[1])):
            for j in range(len(grid.cols[1])):
                formula = analysis.cell(header + 1 + i, 3 + j).value
                assert formula.startswith("=IF(OR(") and "claims)/shares" in formula
                assert "TABLE(" not in formula.upper()


def test_no_external_links_or_hyperlinks(built):
    _, _, path, wb, _ = built
    with zipfile.ZipFile(path) as archive:
        parts = archive.namelist()
        assert not any("externalLink" in part for part in parts)
        assert not any(
            part.endswith(".rels") and "hyperlink" in archive.read(part).decode() for part in parts
        )
        workbook_xml = archive.read("xl/workbook.xml").decode()
    assert 'fullCalcOnLoad="1"' in workbook_xml
    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                assert cell.hyperlink is None, f"hyperlink at {sheet.title}!{cell.coordinate}"
                if isinstance(cell.value, str) and cell.value.startswith("="):
                    assert "[" not in cell.value, (
                        f"external reference at {sheet.title}!{cell.coordinate}"
                    )
                    assert "http" not in cell.value.lower()
    for name in wb.defined_names.values():
        assert "[" not in name.attr_text


def test_sources_list_every_file_comment(built):
    config, _, _, wb, _ = built
    sources = wb["Sources"]
    keys = {row[0].value for row in sources.iter_rows(min_col=1, max_col=1)}
    assert {"dcf.revenue", "wacc.beta", "market.shares", "scenarios.bull.ebit_margin"} <= keys
    assert "ddm.required_return (commented out)" in keys
    comments = {row[0].value: row[2].value for row in sources.iter_rows(min_col=1, max_col=3)}
    assert comments["dcf.revenue"] == "screen revenue_ttm, run 2026-09-30"
    values = [row[1].value for row in sources.iter_rows(min_col=1, max_col=2)]
    assert "2026-09-30" in values
    assert any(str(v).startswith("markets_workbench ") for v in values)


def test_historical_lists_the_screen_row(built):
    _, _, _, wb, cached = built
    historical = cached["Historical"]
    by_column = {row[1].value: row[2].value for row in historical.iter_rows(min_col=1, max_col=3)}
    assert by_column["revenue_ttm"] == ROW["revenue_ttm"]
    assert by_column["beta"] == ROW["beta"]
    seed = _find(historical, "Capex / revenue: |capex_fy| / revenue_fy")
    assert historical.cell(seed, 3).value == pytest.approx(133e6 / 1.9e9)


def test_historical_items_cover_what_scaffold_reads():
    class Recording(dict):
        seen: set[str] = set()

        def get(self, key, default=None):
            self.seen.add(key)
            return super().get(key, default)

    for row in (ROW, INSURER):
        recorder = Recording(row)
        vc.scaffold(recorder, risk_free=RF, equity_risk_premium=ERP)
    columns = {column for _, column, _, _ in xm.HISTORICAL_ITEMS}
    assert Recording.seen - {"lens", "source"} <= columns  # source labels the price


# ------------------------------------------------------------------ values


def test_cached_values_equal_the_python_run(built):
    _, result, _, _, cached = built
    projected = cached["Projected"]
    proj = result.projection
    for label, column in (
        ("Revenue", "revenue"),
        ("NOPAT: EBIT - operating tax", "nopat"),
        ("FCFF: NOPAT - reinvestment", "fcff"),
        ("PV of FCFF", "pv_fcff"),
    ):
        row = _find(projected, label)
        for t, expected in enumerate(proj.get_column(column).to_list(), start=1):
            assert _rel(projected.cell(row, 2 + t).value, expected) < TOL
    f = result.fcff
    for label, expected in (
        ("Enterprise value", f.enterprise_value_gordon),
        ("Equity value", f.equity_value_gordon),
        ("Value per share", f.per_share_gordon),
    ):
        assert _rel(projected.cell(_find(projected, label), 2).value, expected) < TOL
    analysis = cached["Analysis"]
    target_row = _find(analysis, "Probability-weighted target")
    assert _rel(analysis.cell(target_row, 3).value, result.target.target) < TOL
    for status in _status_cells(cached):
        assert status == "OK"


def _status_cells(wb) -> list:
    out = []
    for sheet in wb.worksheets:
        for row in sheet.iter_rows(min_col=1, max_col=2):
            if isinstance(row[0].value, str) and row[0].value.startswith("Check: the"):
                out.append(row[1].value)
    return out


def test_every_formula_recomputes_to_its_cached_value(built):
    _, _, _, wb, cached = built
    assert _assert_recomputes(wb, cached) > 300


def _assert_recomputes(wb, cached) -> int:
    """Recompute every formula cell from the inputs; each must equal its cached value."""
    ev = Evaluator(wb)
    count = 0
    for sheet in wb.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                if not (isinstance(cell.value, str) and cell.value.startswith("=")):
                    continue
                count += 1
                got = ev.cell(sheet.title, cell.coordinate)
                want = cached[sheet.title][cell.coordinate].value
                where = f"{sheet.title}!{cell.coordinate} {cell.value[:80]}"
                assert not isinstance(got, XlError), f"{where}: {got}"
                if isinstance(want, int | float) and not isinstance(want, bool):
                    assert isinstance(got, int | float), f"{where}: {got!r}"
                    assert abs(got - want) <= TOL * max(1.0, abs(want)), f"{where}: {got} != {want}"
                else:
                    assert (got or "") == (want or ""), f"{where}: {got!r} != {want!r}"
    return count


def test_equity_formula_chain_resolves_to_python(built):
    _, result, _, wb, _ = built
    ev = Evaluator(wb)
    assert _rel(ev.name("equity_gordon"), result.fcff.equity_value_gordon) < TOL
    assert _rel(ev.name("value_per_share"), result.fcff.per_share_gordon) < TOL
    assert _rel(ev.name("target_price"), result.target.target) < TOL
    assert abs(ev.name("equity_gordon") - result.fcff.equity_value_gordon) < 1.0  # to the dollar


def test_selector_switches_every_live_input(built):
    config, result, _, wb, _ = built
    values = dict(result.scenarios.select("scenario", "value").iter_rows())
    ev = Evaluator(wb)
    for name in ("bull", "bear", "dcf"):
        ev.set_name("scenario", name)
        expected = values.get(name, result.fcff.per_share_gordon)
        assert _rel(ev.name("value_per_share"), expected) < TOL, name
        assert _rel(ev.name("target_price"), result.target.target) < TOL  # selector-free


def test_an_edited_input_recalculates_like_python(built):
    config, _, _, wb, _ = built
    ev = Evaluator(wb)
    live = wb.defined_names["growth_y1"].attr_text.split("!")
    cell = wb[live[0]][live[1].replace("$", "")]
    dcf_cell = wb[live[0]].cell(cell.row, cell.column + 1)  # the dcf column, right of Live
    ev.set(live[0], dcf_cell.coordinate, 0.20)
    ev.set_name("beta_raw", 1.5)  # flows through the CAPM into wacc_capm and the dcf wacc
    growth = list(config.dcf["revenue_growth"])
    growth[0] = 0.20
    edited = replace(
        config,
        dcf={**config.dcf, "revenue_growth": tuple(growth)},
        wacc=replace(config.wacc, beta=1.5),
    )
    _, valuation = v.fcff_dcf(edited.fcff_inputs())
    assert ev.name("scenario") == "base"  # base links to dcf, so it follows the edit
    assert _rel(ev.name("value_per_share"), valuation.per_share_gordon) < TOL
    assert _rel(ev.name("wacc"), edited.wacc_result().wacc) < TOL


def _driver_cell(wb, name: str, option: str) -> tuple[str, str]:
    """(sheet, coordinate) of ``option``'s column on the driver row of live input ``name``."""
    sheet, coord = wb.defined_names[name].attr_text.split("!")
    ws = wb[sheet]
    live = ws[coord.replace("$", "")]
    header = next(r for r in range(1, live.row) if ws.cell(r, 3).value == "Live")
    col = next(c for c in range(4, ws.max_column + 1) if ws.cell(header, c).value == option)
    return sheet, ws.cell(live.row, col).coordinate


def _statuses(ev: Evaluator, wb) -> dict[str, str]:
    """Each check cell's recomputed value, keyed by sheet and row."""
    return {
        f"{sheet.title}!{row[0].row}": ev.cell(sheet.title, row[1].coordinate)
        for sheet in wb.worksheets
        for row in sheet.iter_rows(min_col=1, max_col=2)
        if isinstance(row[0].value, str) and row[0].value.startswith("Check: the")
    }


def test_check_cells_read_check_when_a_value_errors(built):
    _, _, _, wb, _ = built
    ev = Evaluator(wb)
    assert set(_statuses(ev, wb).values()) == {"OK"}
    # terminal growth above WACC: the Gordon value is #N/A, and SUMIF alone would skip it
    ev.set(*_driver_cell(wb, "g_terminal", "dcf"), 0.20)
    assert isinstance(ev.name("value_per_share"), XlError)
    statuses = _statuses(ev, wb)
    projected = [status for key, status in statuses.items() if key.startswith("Projected")]
    assert projected == ["Check"]
    # the margin grid runs on the live terminal growth, so every cell turns n/a
    assert list(statuses.values()).count("Check") == 2


def test_scenario_target_needs_every_scenario_to_solve(built):
    _, _, _, wb, _ = built
    ev = Evaluator(wb)
    ev.set(*_driver_cell(wb, "g_terminal", "bear"), 0.20)  # bear alone cannot be valued
    analysis = wb["Analysis"]
    assert ev.cell("Analysis", f"C{_find(analysis, 'bear')}") == "n/a"
    assert ev.name("target_price") == "n/a"  # not the bull and base values alone
    for label in ("Low", "High"):
        assert ev.cell("Analysis", f"C{_find(analysis, label)}") == "n/a"
    target_row = _find(analysis, "Probability-weighted target")
    assert ev.cell("Analysis", f"D{target_row}") == "n/a"
    summary_row = _find(analysis, "Scenario target, probability-weighted")
    assert ev.cell("Analysis", f"B{summary_row}") == "n/a"
    assert ev.cell("Analysis", f"C{summary_row}") == "n/a"


def _probability_input(wb, scenario: str) -> tuple[str, str]:
    """(sheet, coordinate) of the Assumptions cell holding ``scenario``'s probability."""
    analysis = wb["Analysis"]
    ref = analysis.cell(_find(analysis, scenario), 2).value
    sheet, coord = ref.removeprefix("=").split("!")
    return sheet, coord.replace("$", "")


@pytest.mark.parametrize(
    "weights",
    [
        {"bull": 1.25, "base": 0.5, "bear": 0.25},
        {"bull": -0.25, "base": 1.0, "bear": 0.25},
        {"bull": 0.0, "base": 0.0, "bear": 0.0},
    ],
    ids=["sum-over-one", "negative-sum-one", "all-zero"],
)
def test_scenario_target_rejects_weights_python_rejects(built, weights):
    _, result, _, wb, _ = built
    values = dict(result.scenarios.select("scenario", "value").iter_rows())
    with pytest.raises(ValueError, match="probabilities"):
        v.scenario_target(
            {name: (values[name], p) for name, p in weights.items()}, current_price=50.0
        )
    ev = Evaluator(wb)
    for name, p in weights.items():
        ev.set(*_probability_input(wb, name), p)
    analysis = wb["Analysis"]
    target_row = _find(analysis, "Probability-weighted target")
    assert ev.name("target_price") == "n/a"
    assert ev.cell("Analysis", f"D{target_row}") == "n/a"  # upside
    assert ev.cell("Analysis", f"E{target_row}") == "n/a"  # contribution total
    assert ev.cell("Analysis", f"B{_find(analysis, 'Scenario target, probability-weighted')}") == (
        "n/a"
    )
    # Low and High do not depend on the weights
    assert ev.cell("Analysis", f"C{_find(analysis, 'Low')}") == pytest.approx(min(values.values()))
    assert ev.cell("Analysis", f"C{_find(analysis, 'High')}") == pytest.approx(max(values.values()))


def test_scenario_target_follows_valid_edited_weights(built):
    _, result, _, wb, _ = built
    values = dict(result.scenarios.select("scenario", "value").iter_rows())
    weights = {"bull": 0.5, "base": 0.25, "bear": 0.25}
    ev = Evaluator(wb)
    for name, p in weights.items():
        ev.set(*_probability_input(wb, name), p)
    _, expected = v.scenario_target(
        {name: (values[name], p) for name, p in weights.items()}, current_price=50.0
    )
    target_row = _find(wb["Analysis"], "Probability-weighted target")
    assert _rel(ev.name("target_price"), expected.target) < TOL
    assert _rel(ev.cell("Analysis", f"E{target_row}"), expected.target) < TOL


@pytest.mark.parametrize(
    "names",
    [("Bull Case",), ("DCF",), ("bull", "Bull"), ("1",), ("bull*",)],
    ids=["space", "dcf-any-case", "case-duplicate", "numeric", "wildcard"],
)
def test_scenario_names_must_suit_the_selector(tmp_path, names):
    raw = tomllib.loads(_text())
    raw["scenarios"] = {name: {"probability": 1 / len(names)} for name in names}
    config = vc.config_from_dict(raw)
    with pytest.raises(ValueError, match="selector"):
        xm.build_valuation_workbook(config, vc.run(config), peers=None, path=tmp_path / "x.xlsx")


def test_two_stage_years_are_fixed_not_an_input(tmp_path):
    raw = tomllib.loads(_text())
    raw["ddm"].update(high_growth=0.08, high_years=3)
    config = vc.config_from_dict(raw)
    path = xm.build_valuation_workbook(config, vc.run(config), peers=None, path=tmp_path / "d.xlsx")
    wb = openpyxl.load_workbook(path)
    assert "ddm_n" not in wb.defined_names
    sheet = wb["Assumptions"]
    cell = sheet.cell(_find(sheet, "First-stage years (fixed when the workbook is built)"), 3)
    assert cell.value == 3
    assert cell.fill.fgColor.rgb != "FFFFF2CC"  # not styled as an input


def test_grid_formulas_reproduce_the_python_grid(built):
    config, result, _, wb, _ = built
    ev = Evaluator(wb)
    analysis = wb["Analysis"]
    for grid in config.grids:
        frame = result.grids[grid.name]
        header = _find(analysis, f"{grid.rows[0]} (rows) by {grid.cols[0]} (columns)")
        values = frame.get_column("per_share").to_list()
        ncols = len(grid.cols[1])
        for i in range(len(grid.rows[1])):
            for j in range(ncols):
                got = ev.cell("Analysis", analysis.cell(header + 1 + i, 3 + j).coordinate)
                want = values[i * ncols + j]
                if want is None:
                    assert got == "n/a"
                else:
                    assert _rel(got, want) < TOL


def test_peer_statistics_are_formulas_matching_python(built):
    _, result, _, wb, cached = built
    ev = Evaluator(wb)
    analysis = wb["Analysis"]
    row = _find(analysis, "EV/EBITDA")  # the statistics row; the peer table header is in row 1+
    assert "QUARTILE(" in analysis.cell(row, 5).value and "MEDIAN(" in analysis.cell(row, 6).value
    py = result.peers.filter(pl.col("multiple") == "ev_ebitda").row(0, named=True)
    assert ev.cell("Analysis", analysis.cell(row, 6).coordinate) == pytest.approx(py["peer_median"])
    assert ev.cell("Analysis", analysis.cell(row, 12).coordinate) == pytest.approx(
        py["per_share_mid"]
    )
    # median 12x EBITDA of 380M less 600M net debt, over 105M shares
    assert cached["Analysis"].cell(row, 12).value == pytest.approx(3960 / 105)


def test_missing_multiples_metrics_read_na(tmp_path):
    raw = tomllib.loads(_text())
    for field in ("ebitda", "earnings"):
        raw["multiples"].pop(field)
    config = vc.config_from_dict(raw)
    peers = vc.peers_for(_scores(), "ABC")
    result = vc.run(config, peers)
    path = xm.build_valuation_workbook(config, result, peers=peers, path=tmp_path / "m.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    _assert_recomputes(wb, openpyxl.load_workbook(path, data_only=True))
    ev = Evaluator(wb)
    analysis = wb["Analysis"]
    for label in ("EV/EBITDA", "P/E"):
        row = _find(analysis, label)
        assert isinstance(ev.cell("Analysis", f"F{row}"), float)  # the peer median solves
        for col in ("C", "I", "L"):  # metric value, equity and per share at the median
            assert ev.cell("Analysis", f"{col}{row}") == "n/a", f"{label} {col}"
    row = _find(analysis, "EV/Sales")  # revenue defaults to the [dcf] revenue
    py = result.peers.filter(pl.col("multiple") == "ev_sales").row(0, named=True)
    assert ev.cell("Analysis", f"L{row}") == pytest.approx(py["per_share_mid"])


# ------------------------------------------------------------------ variants


def _sales_to_capital(raw: dict) -> None:
    """Switch the [dcf] table to sales-to-capital reinvestment with no D&A."""
    for key in ("capex_pct_revenue", "da_pct_revenue"):
        raw["dcf"].pop(key)
    raw["dcf"]["sales_to_capital"] = 1.5


def _loss_maker(raw: dict) -> None:
    """Losses in years 1 and 2 on top of an opening NOL, a margin grid that crosses zero
    and a grid over the opening NOL, so taxes depend on the loss balance in every view."""
    raw["dcf"].update(ebit_margin=[-0.30, -0.10, 0.05, 0.12, 0.15], nol=3e8)
    raw["scenarios"]["bull"].update(ebit_margin=[-0.20, 0.0, 0.10, 0.15, 0.18], nol=0.0)
    raw["scenarios"]["bear"]["ebit_margin"] = -0.05  # a loss every year: no tax, no refund
    raw["grids"].append(
        {
            "name": "margin_by_nol",
            "rows": {"field": "ebit_margin", "values": [-0.05, 0.0, 0.05, 0.10]},
            "cols": {"field": "nol", "values": [0.0, 2e8, 1e9]},
        }
    )


def _fifteen_year_loss_maker(raw: dict) -> None:
    """A young company's shape: fifteen years, losses for four, an opening NOL, four
    scenarios and a 12-month target. Inline, each scenario's loss balance made a formula
    over Excel's limit; the workbook keeps it in helper cells."""
    growth = [0.8, 0.6, 0.5, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.04]
    margin = [-1.5, -0.8, -0.4, -0.1, 0.02, 0.1, 0.15, 0.2, 0.24, 0.26, 0.28, 0.3, 0.3, 0.3, 0.3]
    # Revenue of $20M keeps the terminal value near $4B, so the dollar check rows tie to 1e-6.
    raw["dcf"].update(horizon=15, revenue=2e7, revenue_growth=growth, ebit_margin=margin, nol=2e7)
    raw["market"]["target_years"] = 1.0
    raw["scenarios"] = {
        "bull": {"probability": 0.35, "ebit_margin": [m + 0.05 for m in margin]},
        "base": {"probability": 0.45},
        "bear": {"probability": 0.15, "revenue_growth": [g / 2 for g in growth]},
        "failure": {"probability": 0.05, "ebit_margin": -0.2},
    }


def test_scenario_section_names_a_dated_target(tmp_path):
    raw = tomllib.loads(_text())
    undated = vc.config_from_dict(raw)
    path = xm.build_valuation_workbook(
        undated, vc.run(undated), peers=None, path=tmp_path / "undated.xlsx"
    )
    analysis = openpyxl.load_workbook(path)["Analysis"]
    assert _find(analysis, "Scenario target: each scenario's FCFF Gordon value per share")
    with pytest.raises(AssertionError):
        _find(analysis, "Target horizon")

    raw["market"]["target_years"] = 1.0
    config = vc.config_from_dict(raw)
    result = vc.run(config)
    path = xm.build_valuation_workbook(config, result, peers=None, path=tmp_path / "dated.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    analysis = wb["Analysis"]
    assert _find(
        analysis,
        "Scenario target, dated: each scenario's FCFF Gordon value per share grown "
        "target_years (Assumptions) at the cost of equity",
    )
    horizon = f"B{_find(analysis, 'Target horizon')}"
    assert analysis[horizon].number_format == 'General" months"'
    ev = Evaluator(wb)
    assert ev.cell("Analysis", horizon) == pytest.approx(12.0)
    assert _rel(ev.name("target_price"), result.target.target) < TOL
    # An edit to the horizon in the workbook moves the months shown with the values.
    for years in (0.5, 0.0):
        raw["market"]["target_years"] = years
        edited = vc.run(vc.config_from_dict(raw)).target.target
        ev = Evaluator(wb)
        ev.set_name("target_years", years)
        assert ev.cell("Analysis", horizon) == pytest.approx(12 * years)
        assert _rel(ev.name("target_price"), edited) < TOL


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda raw: raw["dcf"].update(mid_year=True), id="mid-year"),
        pytest.param(
            lambda raw: raw["dcf"].update(terminal_roic=0.12, exit_ev_ebitda=9.0), id="roic-exit"
        ),
        pytest.param(_sales_to_capital, id="sales-to-capital"),
        pytest.param(lambda raw: raw["dcf"].update(wacc=0.09, tax_rate=0.22), id="dcf-wacc"),
        pytest.param(
            lambda raw: raw["scenarios"]["bull"].update(mid_year=True, terminal_growth=0.03),
            id="scenario-flags",
        ),
        pytest.param(
            lambda raw: raw["ddm"].update(high_growth=0.08, high_years=3), id="ddm-two-stage"
        ),
        pytest.param(
            lambda raw: raw["ddm"].update(high_growth=0.08, high_years=4, h_model=True),
            id="ddm-h-model",
        ),
        pytest.param(
            lambda raw: (
                _sales_to_capital(raw),
                raw["scenarios"]["bull"].update(da_pct_revenue=0.05, exit_ev_ebitda=9.0),
            ),
            id="scenario-only-da",
        ),
        pytest.param(
            lambda raw: (
                _sales_to_capital(raw),
                raw["grids"].append(
                    {
                        "name": "da_by_exit",
                        "rows": {"field": "da_pct_revenue", "values": [0.04, 0.05]},
                        "cols": {"field": "exit_ev_ebitda", "values": [8.0, 10.0]},
                    }
                ),
            ),
            id="da-by-exit-grid",
        ),
        pytest.param(_loss_maker, id="loss-maker-nol"),
        pytest.param(lambda raw: raw["market"].update(target_years=1.0), id="twelve-month-target"),
        pytest.param(
            lambda raw: (_loss_maker(raw), raw["market"].update(target_years=0.5)),
            id="six-month-target-loss-maker",
        ),
        pytest.param(
            lambda raw: (
                _loss_maker(raw),
                raw["dcf"].update(nwc_pct_revenue=[0.1, 0.1, 0.12, 0.12, 0.15]),
            ),
            id="loss-maker-working-capital",
        ),
        pytest.param(
            lambda raw: (
                _sales_to_capital(raw),
                _loss_maker(raw),
                raw["scenarios"]["bull"].update(terminal_roic=0.12),
                raw["scenarios"]["bear"].update(terminal_roic=0.12),  # a terminal loss
            ),
            id="loss-maker-sales-to-capital-roic",
        ),
        pytest.param(_fifteen_year_loss_maker, id="fifteen-year-loss-maker-four-scenarios"),
    ],
)
def test_variants_recompute_to_python(tmp_path, mutate):
    raw = copy.deepcopy(tomllib.loads(_text()))
    mutate(raw)
    config = vc.config_from_dict(raw)
    peers = vc.peers_for(_scores(), "ABC")
    result = vc.run(config, peers)
    path = xm.build_valuation_workbook(config, result, peers=peers, path=tmp_path / "v.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    _assert_recomputes(wb, openpyxl.load_workbook(path, data_only=True))
    ev = Evaluator(wb)
    ev.set_name("scenario", "dcf")
    assert _rel(ev.name("value_per_share"), result.fcff.per_share_gordon) < TOL
    assert _rel(ev.name("target_price"), result.target.target) < TOL
    if result.fcff.per_share_exit is not None:
        assert _rel(ev.name("value_per_share_exit"), result.fcff.per_share_exit) < TOL
    statuses = [
        ev.cell(sheet.title, row[1].coordinate)
        for sheet in wb.worksheets
        for row in sheet.iter_rows(min_col=1, max_col=2)
        if isinstance(row[0].value, str) and row[0].value.startswith("Check: the")
    ]
    assert statuses and set(statuses) == {"OK"}
    summary = wb["Analysis"]
    ddm_row = _find(summary, "Dividend discount")
    assert _rel(ev.cell("Analysis", f"B{ddm_row}"), result.ddm.value) < TOL


def test_insurer_residual_income_and_no_peers(tmp_path):
    text = _text(INSURER)
    config = vc.config_from_dict(tomllib.loads(text))
    result = vc.run(config)
    path = xm.build_valuation_workbook(config, result, peers=None, path=tmp_path / "LIFE.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    ev = Evaluator(wb)
    analysis = wb["Analysis"]
    ri_row = _find(analysis, "Residual income")
    expected = result.residual_income.value / config.market.shares
    assert _rel(ev.cell("Analysis", f"B{ri_row}"), expected) < TOL
    assert "ri_roe_y1" in wb.defined_names and "ri_coe" in wb.defined_names
    jpb = _find(analysis, xm.JUSTIFIED_PB_LABEL)
    inputs = config.residual_income_inputs()
    g = (1 - 0.4) * 0.14  # retention x ROE, the scaffold's 40% payout and roe_fy
    expected_pb = v.justified_pb(0.14, inputs.cost_of_equity, g)
    assert _rel(ev.cell("Analysis", f"B{jpb}"), expected_pb) < TOL
    assert not any(str(row[0].value).startswith("Peers,") for row in analysis.iter_rows(max_col=1))


@pytest.mark.parametrize(
    ("roe", "payout"),
    [([-1.0, 0.1], 0.0), ([0.1, 0.1], [11.0, 0.0])],
    ids=["loss-wipes-out-book", "special-payout-empties-book"],
)
def test_residual_income_roe_reads_na_once_book_is_gone(tmp_path, roe, payout):
    raw = tomllib.loads(_text(INSURER))
    raw["residual_income"].update(book_value=100.0, roe=roe, payout_ratio=payout, horizon=2)
    config = vc.config_from_dict(raw)
    result = vc.run(config)
    proj = result.residual_income_projection
    assert proj.get_column("beginning_book").to_list()[1] == pytest.approx(0.0, abs=1e-9)
    path = xm.build_valuation_workbook(config, result, peers=None, path=tmp_path / "ri.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    _assert_recomputes(wb, openpyxl.load_workbook(path, data_only=True))
    ev = Evaluator(wb)
    analysis = wb["Analysis"]
    row = _find(analysis, "ROE on beginning book")
    assert ev.cell("Analysis", f"C{row}") == pytest.approx(roe[0])  # year 1
    assert ev.cell("Analysis", f"D{row}") == "n/a"  # year 2, on a book of zero
    earnings = proj.get_column("earnings").to_list()
    for col, expected in zip(("C", "D"), earnings, strict=True):
        assert ev.cell("Analysis", f"{col}{row + 1}") == pytest.approx(expected, abs=1e-9)


def test_no_scenarios_selects_dcf(tmp_path):
    raw = tomllib.loads(_text())
    raw.pop("scenarios")
    config = vc.config_from_dict(raw)
    result = vc.run(config)
    path = xm.build_valuation_workbook(config, result, peers=None, path=tmp_path / "x.xlsx")
    wb = openpyxl.load_workbook(path, data_only=False)
    ev = Evaluator(wb)
    assert ev.name("scenario") == "dcf"
    assert "target_price" not in wb.defined_names
    assert _rel(ev.name("value_per_share"), result.fcff.per_share_gordon) < TOL


def test_scenario_with_another_horizon_is_rejected(tmp_path):
    raw = tomllib.loads(_text())
    raw["scenarios"]["bull"]["horizon"] = 5  # same horizon is fine
    config = vc.config_from_dict(raw)
    xm.build_valuation_workbook(config, vc.run(config), peers=None, path=tmp_path / "ok.xlsx")
    raw["scenarios"]["bull"] = {
        "probability": 0.25,
        "revenue_growth": [0.1] * 7,
        "ebit_margin": 0.2,
        "tax_rate": 0.2,
        "capex_pct_revenue": 0.05,
        "da_pct_revenue": 0.04,
        "horizon": 7,
    }
    config = vc.config_from_dict(raw)
    with pytest.raises(ValueError, match="one horizon"):
        xm.build_valuation_workbook(config, vc.run(config), peers=None, path=tmp_path / "x.xlsx")


@pytest.mark.parametrize(
    ("horizon", "extra"),
    [(50, {}), (18, {}), (18, {"terminal_roic": 0.12})],
    ids=["horizon-50", "horizon-18", "horizon-18-terminal-roic"],
)
def test_formula_over_excel_limit_keeps_the_earlier_export(tmp_path, horizon, extra):
    raw = tomllib.loads(_text())
    raw["dcf"].update(horizon=horizon, revenue_growth=0.03, **extra)
    raw["scenarios"] = {"base": {"probability": 1.0}}
    config = vc.config_from_dict(raw)
    result = vc.run(config)
    path = tmp_path / "ABC.xlsx"
    path.write_bytes(b"earlier export")
    with pytest.raises(ValueError, match=rf"Excel's limit of 8,192; .* {horizon}-year"):
        xm.build_valuation_workbook(config, result, peers=None, path=path)
    assert path.read_bytes() == b"earlier export"
    assert list(tmp_path.iterdir()) == [path]  # the temporary file is gone
    ok = vc.config_from_dict(tomllib.loads(_text()))  # a clean build replaces the file
    xm.build_valuation_workbook(ok, vc.run(ok), peers=None, path=path)
    assert openpyxl.load_workbook(path).sheetnames == list(xm.SHEETS)
    assert list(tmp_path.iterdir()) == [path]


# ------------------------------------------------------------------ comments and paths


def test_read_comments():
    text = "\n".join(
        [
            "# Valuation assumptions",
            "# - market.shares: seeded from diluted_shares_fy",
            "[company]",
            'name = "A # B"  # quoted hash is not a comment',
            "[dcf]",
            "revenue_growth = [",
            "  0.1,  # year 1",
            "  0.05, # year 2",
            "]",
            "# cost_of_equity = 0.09  # follows [wacc]",
            "[scenarios.bull]",
            "probability = 0.25  # default",
            "[[grids]]",
            'name = "a"',
            "[[grids]]",
            'name = "b"  # second',
        ]
    )
    comments = xm.read_comments(text)
    assert comments.notes == ("market.shares: seeded from diluted_shares_fy",)
    assert comments.comment("company.name") == "quoted hash is not a comment"
    entry = next(e for e in comments.entries if e.key == "company.name")
    assert entry.value == '"A # B"'
    assert comments.comment("dcf.revenue_growth") == "year 1; year 2"
    assert comments.comment("scenarios.bull.probability") == "default"
    assert comments.comment("grids[1].name") == "second"
    off = next(e for e in comments.entries if not e.active)
    assert (off.key, off.value, off.comment) == ("dcf.cost_of_equity", "0.09", "follows [wacc]")
    assert comments.comment("dcf.cost_of_equity") == ""


def test_read_comments_on_a_scaffold_file():
    comments = xm.read_comments(_text(beta=None))
    assert any("wacc.beta" in note for note in comments.notes)
    assert comments.comment("market.net_debt") == "screen -net_cash, run 2026-09-30"
    assert (
        comments.comment("scenarios.bear.revenue_growth") == "[dcf] revenue_growth - 0.02 each year"
    )
    inactive = {e.key for e in comments.entries if not e.active}
    assert "wacc.beta" in inactive
    # without beta only the margin grid is seeded; each of its keys has a comment
    assert comments.comment("grids[0].name").startswith("FCFF value per share, ebit_margin")
    assert all(comments.comment(f"grids[0].{key}") for key in ("name", "rows", "cols"))


@pytest.mark.parametrize(
    ("ticker", "name"),
    [
        ("abc", "ABC.xlsx"),
        ("BRK.B", "BRK.B.xlsx"),
        ("BRK/B", "BRK-B.xlsx"),
        ('A<B>:C"D|E?F*', "A-B--C-D-E-F-.xlsx"),
        ("CON", "CON_.xlsx"),
        ("nul", "NUL_.xlsx"),
        ("COM1", "COM1_.xlsx"),
        ("X.", "X.xlsx"),
    ],
)
def test_export_path_is_windows_safe(tmp_path, ticker, name):
    path = xm.export_path(tmp_path, ticker)
    assert path.name == name
    assert path.parent == tmp_path


def test_build_into_a_nested_folder_with_spaces(tmp_path):
    out = xm.export_path(tmp_path / "my models" / "exports & models", "BRK/B")
    _, _, path = _build(out.parent, name=out.stem)
    assert path.exists() and path.parent.name == "exports & models"
    assert openpyxl.load_workbook(path).sheetnames == list(xm.SHEETS)


def test_evaluator_follows_excel_precedence():
    # Excel binds unary minus tighter than ^, so -2^2 is 4, and 2^-1 is 0.5
    assert parse("=-2^2") == ("bin", "^", ("neg", ("num", 2.0)), ("num", 2.0))
    assert parse("=2^-1") == ("bin", "^", ("num", 2.0), ("neg", ("num", 1.0)))
    assert parse("=1+2*3^2") == (
        "bin",
        "+",
        ("num", 1.0),
        ("bin", "*", ("num", 2.0), ("bin", "^", ("num", 3.0), ("num", 2.0))),
    )


# ------------------------------------------------------------------ statement history


@pytest.fixture(scope="module")
def with_history(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("history")
    text = _text()
    config = vc.config_from_dict(tomllib.loads(text))
    result = vc.run(config)
    statements = h.statement_history(synthetic_frames(), ALPHA)
    path = xm.build_valuation_workbook(
        config,
        result,
        peers=None,
        path=tmp / "ABC.xlsx",
        historical={**ROW, "cik": ALPHA},
        source_text=text,
        history=statements,
    )
    formulas = openpyxl.load_workbook(path, data_only=False)
    cached = openpyxl.load_workbook(path, data_only=True)
    return statements, formulas, cached


def _history_rows(sheet) -> dict[str, int]:
    """Row number by column A label on the Historical sheet."""
    return {
        row[0].value: row[0].row
        for row in sheet.iter_rows(min_col=1, max_col=1)
        if isinstance(row[0].value, str)
    }


def test_history_ratio_formulas_match_the_polars_ratios():
    assert list(xm._HISTORY_FORMULAS) == list(h.RATIO_EXPRS) == list(h.RATIO_LABELS)


def test_history_sheet_layout(with_history):
    statements, wb, _ = with_history
    sheet = wb["Historical"]
    assert sheet["A1"].value == "Statement history from SEC EDGAR, FY2021 to FY2025"
    assert f"CIK {ALPHA}" in sheet["A2"].value
    assert ".data/" not in sheet["A2"].value  # --data-dir can point anywhere
    header = [sheet.cell(4, c).value for c in range(1, 9)]
    assert header == [
        "Item",
        "FY2021",
        "FY2022",
        "FY2023",
        "FY2024",
        "FY2025",
        "XBRL tag, latest year",
        "Source",
    ]
    assert [sheet.cell(5, c).value for c in range(2, 7)] == [
        f"{year}-12-31" for year in range(2021, 2026)
    ]
    rows = _history_rows(sheet)
    labels = [item.label for item in h.HISTORY_ITEMS]
    assert [rows[label] for label in labels] == sorted(rows[label] for label in labels)
    for group in ("Income statement", "Cash flow", "Balance sheet", "Shares"):
        assert group in rows
    revenue = rows["Revenue"]
    assert [sheet.cell(revenue, c).value for c in range(2, 7)] == [
        100.0,
        110.0,
        121.0,
        133.1,
        146.41,
    ]
    assert sheet.cell(revenue, 7).value == "Revenues (the tag changed; see Sources)"
    assert sheet.cell(revenue, 8).value == "xbrl"
    capex = rows["Capital expenditure"]
    assert sheet.cell(capex, 4).value == 7.0  # the FSDS fill, FY2023
    assert sheet.cell(capex, 7).value == "PaymentsToAcquirePropertyPlantAndEquipment"
    assert sheet.cell(capex, 8).value == "xbrl"  # the latest year's source
    da = rows["Depreciation and amortization"]
    assert all(sheet.cell(da, c).value is None for c in range(2, 7))
    assert sheet.cell(da, 7).value == "not in the frames file"
    assert (
        sheet.cell(rows["Diluted shares, weighted average"], 2).number_format == xm.FORMATS["count"]
    )
    assert sheet.cell(revenue, 2).number_format == xm.FORMATS["money"]
    assert "Legend" in rows
    assert "Screen run date" not in rows  # the screen row is replaced


def test_history_ratios_are_formulas_that_recompute(with_history):
    statements, wb, cached = with_history
    assert _assert_recomputes(wb, cached) > 300
    sheet = wb["Historical"]
    rows = _history_rows(sheet)
    expected = h.history_ratios(statements)
    for key, (label, _) in h.RATIO_LABELS.items():
        row = rows[label]
        for j, want in enumerate(expected.get_column(key).to_list()):
            cell = sheet.cell(row, 2 + j)
            got = cached["Historical"][cell.coordinate].value
            if want is None:
                assert got == "n/a", f"{key} FY{2021 + j}"
            else:
                assert cell.value.startswith("=IF(AND(ISNUMBER("), f"{key} FY{2021 + j}"
                assert got == pytest.approx(want), f"{key} FY{2021 + j}"
    growth = rows["Revenue growth"]
    assert sheet.cell(growth, 2).value == "n/a"  # FY2021 has no year before: text, no formula


def test_history_formulas_follow_an_edited_value(with_history):
    _, wb, _ = with_history
    sheet = wb["Historical"]
    rows = _history_rows(sheet)
    ev = Evaluator(wb)
    revenue_2025 = sheet.cell(rows["Revenue"], 6).coordinate
    ev.set("Historical", revenue_2025, 200.0)
    margin = sheet.cell(rows["EBIT margin: operating income / revenue"], 6).coordinate
    growth = sheet.cell(rows["Revenue growth"], 6).coordinate
    assert ev.cell("Historical", margin) == pytest.approx(18.0 / 200.0)
    assert ev.cell("Historical", growth) == pytest.approx(200.0 / 133.1 - 1)
    ev.set("Historical", revenue_2025, None)  # a cleared cell reads n/a, not an error
    assert ev.cell("Historical", margin) == "n/a"
    ev.set("Historical", revenue_2025, "restated")  # typed text reads n/a too
    assert ev.cell("Historical", growth) == "n/a"


def test_sources_list_the_history_tags(with_history):
    _, wb, _ = with_history
    sources = wb["Sources"]
    rows = {row[0].value: row[0].row for row in sources.iter_rows(min_col=1, max_col=1)}
    start = rows["XBRL tags on the Historical sheet"]
    listed = [
        tuple(sources.cell(r, c).value for c in range(1, 4))
        for r in range(start + 2, rows["Defined names"] - 1)
    ]
    assert ("Revenue", OLD_REVENUE, "FY2021, FY2022 (xbrl)") in listed
    assert ("Revenue", "Revenues", "FY2023, FY2024, FY2025 (xbrl)") in listed
    assert (
        "Capital expenditure",
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "FY2023 (fsds)",
    ) in listed
    assert not any(label == "Depreciation and amortization" for label, _, _ in listed)
    run = {row[0].value: row[1].value for row in sources.iter_rows(min_col=1, max_col=2)}
    assert run["Statement history"] == (
        f"SEC XBRL frames and Financial Statement Data Sets, CIK {ALPHA}, FY2021 to FY2025"
    )
    assert run["Historical"].startswith("EDGAR statement history by fiscal year")


def test_history_sources_follow_the_rows(tmp_path):
    # Beta is all XBRL and its FY2025 total debt is the sum of two component tags.
    text = _text()
    config = vc.config_from_dict(tomllib.loads(text))
    path = xm.build_valuation_workbook(
        config,
        vc.run(config),
        peers=None,
        path=tmp_path / "beta.xlsx",
        historical={**ROW, "cik": BETA},
        source_text=text,
        history=h.statement_history(synthetic_frames(), BETA),
    )
    sources = openpyxl.load_workbook(path)["Sources"]
    run = {row[0].value: row[1].value for row in sources.iter_rows(min_col=1, max_col=2)}
    assert run["Statement history"] == f"SEC XBRL frames, CIK {BETA}, FY2023 to FY2025"
    rows = {row[0].value: row[0].row for row in sources.iter_rows(min_col=1, max_col=1)}
    start = rows["XBRL tags on the Historical sheet"]
    assert sources.cell(start + 1, 2).value == "XBRL tag (a + b: the sum of two tags)"
    listed = {
        tuple(sources.cell(r, c).value for c in range(1, 4))
        for r in range(start + 2, rows["Defined names"] - 1)
    }
    assert (
        "Total debt",
        "LongTermDebtNoncurrent + LongTermDebtCurrent",
        "FY2025 (xbrl)",
    ) in listed


@pytest.mark.parametrize(
    ("history", "reason"),
    [(None, "no frames file was read"), (pl.DataFrame(schema=h.HISTORY_SCHEMA), "no annual")],
    ids=["no-frames", "empty-history"],
)
def test_history_fallback_keeps_the_screen_row(tmp_path, history, reason):
    text = _text()
    config = vc.config_from_dict(tomllib.loads(text))
    path = xm.build_valuation_workbook(
        config,
        vc.run(config),
        peers=None,
        path=tmp_path / "f.xlsx",
        historical=ROW,
        source_text=text,
        history=history,
    )
    wb = openpyxl.load_workbook(path, data_only=False)
    _assert_recomputes(wb, openpyxl.load_workbook(path, data_only=True))
    sheet = wb["Historical"]
    assert sheet["A1"].value == "Screen row the assumptions were seeded from"
    assert sheet["A3"].value.startswith("EDGAR statement history was not available")
    assert reason in sheet["A3"].value
    assert _find(sheet, "Capex / revenue: |capex_fy| / revenue_fy")
    sources = wb["Sources"]
    labels = {row[0].value for row in sources.iter_rows(min_col=1, max_col=1)}
    assert "XBRL tags on the Historical sheet" not in labels
    run = {row[0].value: row[1].value for row in sources.iter_rows(min_col=1, max_col=2)}
    assert run["Statement history"].startswith("not available")


# ------------------------------------------------------------------ CLI


def test_a_shape_table_fills_the_per_year_inputs_and_keeps_its_comment(tmp_path):
    text = _text()
    line = next(ln for ln in text.splitlines() if ln.startswith("ebit_margin = "))
    shape = 'ebit_margin = { shape = "linear", start = 0.10, end = 0.30 }  # margin fades in'
    text = text.replace(line, shape)
    assert xm.read_comments(text).comment("dcf.ebit_margin") == "margin fades in"
    config, result, path = _build(tmp_path, text)
    assert config.dcf["ebit_margin"] == pytest.approx((0.10, 0.15, 0.20, 0.25, 0.30))
    cached = openpyxl.load_workbook(path, data_only=True)
    for year, expected in enumerate((0.10, 0.15, 0.20, 0.25, 0.30), start=1):
        sheet, coord = cached.defined_names[f"ebit_margin_y{year}"].attr_text.split("!")
        assert cached[sheet.strip("'")][coord.replace("$", "")].value == pytest.approx(expected)
    formulas = openpyxl.load_workbook(path, data_only=False)
    assert _assert_recomputes(formulas, cached) > 0
