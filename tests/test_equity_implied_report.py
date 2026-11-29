"""Tests for the reverse-DCF report runner (markets_workbench.equity.implied_report)."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from markets_workbench.equity import commitments as cm
from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import implied_report as report

_MINIMAL = """
[company]
ticker = "TST"
name = "Test Co"
as_of = "2026-06-30"

[base]
revenue = 100.0
operating_margin = 0.10
high_growth = 0.20
target_margin = 0.25
cost_of_capital = 0.10
mature_cost_of_capital = 0.09
sales_to_capital = 2.0
cash = 10.0
debt = 5.0
shares = 10.0
"""


def _write(tmp_path: Path, extra: str = "") -> Path:
    path = tmp_path / "tst.toml"
    path.write_text(_MINIMAL + extra, encoding="utf-8")
    return path


def test_no_scenarios_and_no_market_values_still_runs(tmp_path):
    cfg = report.load_config(_write(tmp_path))
    result = report.run(cfg)
    assert result.scenarios.is_empty()
    assert result.projections.is_empty()
    assert result.projections.columns[0] == "scenario"
    html = report.report_html(result)
    assert "Scenario table" in html
    written = report.write_report(result, tmp_path / "out")
    assert any(p.suffix == ".html" for p in written)


def test_unsolvable_market_value_with_no_scenarios(tmp_path):
    cfg = report.load_config(_write(tmp_path, '\n[market]\n"Absurd" = 1e30\n'))
    result = report.run(cfg)
    assert result.implied.get_column("implied_high_growth").to_list() == [None]
    assert result.projections.is_empty()


def test_price_override_prepends_market_cap_and_tree_and_weights_parse(tmp_path):
    extra = """
[market]
"Reference" = 1500.0

[scenarios]
base = {}
bear = { target_margin = 0.10 }

[weights]
base = 0.7
bear = 0.3

[regulation]
event_year = 3
probability = 0.5
[regulation.branches.capture]
probability = 0.4
shock_margin_delta = 0.05
[regulation.branches.slowdown]
probability = 0.6
shock_growth_delta = -0.1
"""
    cfg = report.load_config(_write(tmp_path, extra), price=12.0)
    assert list(cfg.market)[0] == "Market cap at $12.00"
    assert cfg.market["Market cap at $12.00"] == 120.0
    assert cfg.tree is not None and cfg.tree.event_year == 3
    assert cfg.weights == {"base": 0.7, "bear": 0.3}
    result = report.run(cfg)
    assert result.tree is not None and result.weighted is not None
    assert result.tree.get_column("scenario").to_list()[-1] == "probability weighted"
    assert result.weighted.get_column("scenario").to_list()[-1] == "expected value"


_LABELED = """
[market]
label = "$12.00 x 2026-07-29 shares"
price = 12.0
price_date = "2026-10-30"
"Reference" = 1500.0
"""


def test_market_label_names_the_price_target_in_config_and_report(tmp_path):
    label = "$12.00 x 2026-07-29 shares"
    path = _write(tmp_path, _LABELED)
    cfg = report.load_config(path)
    assert cfg.market_label == label
    assert list(cfg.market) == [label, "Reference"]  # the label is not a market value
    assert cfg.market[label] == 120.0
    result = report.run(cfg)
    assert result.implied.get_column("market").to_list() == [label, "Reference"]
    assert any(line.startswith(f"  {label} ") for line in report.summary_lines(result))
    assert label in report.report_html(result)
    # the Implied page reloads with the sidebar price, which is appended to the label
    moved = report.load_config(path, price=15.0)
    assert list(moved.market)[0] == f"{label} at $15.00"
    assert moved.market[f"{label} at $15.00"] == 150.0


def test_market_label_defaults_to_market_cap_and_must_not_be_blank(tmp_path):
    cfg = report.load_config(_write(tmp_path, "\n[market]\nprice = 12.0\n"))
    assert cfg.market_label == report.DEFAULT_MARKET_LABEL == "Market cap"
    assert list(cfg.market) == ["Market cap"]
    with pytest.raises(ValueError, match="label"):
        report.load_config(_write(tmp_path, '\n[market]\nlabel = " "\nprice = 12.0\n'))
    with pytest.raises(ValueError, match="repeats"):
        report.load_config(_write(tmp_path, '\n[market]\nlabel = "X"\nprice = 12.0\n"X" = 5.0\n'))


@pytest.mark.parametrize("line", ["nol = inf", "liquidation_value = inf"])
def test_infinite_loss_balance_or_liquidation_value_is_rejected(tmp_path, line):
    # TOML reads inf as a float; [base] must not carry it into the valuation
    field = line.split()[0]
    with pytest.raises(ValueError, match=f"{field} must be finite"):
        report.load_config(_write(tmp_path, line + "\n"))


def test_a_misspelled_base_key_stops_the_load_with_the_nearest_input(tmp_path):
    # It used to be dropped, so sales_to_capital kept its value and the result moved quietly.
    message = "[base] 'sales_to_captial' is not an input (did you mean 'sales_to_capital'?)"
    with pytest.raises(ValueError, match=re.escape(message)):
        report.load_config(_write(tmp_path, "sales_to_captial = 3.0\n"))


_AXES = (
    'rows = { field = "cost_of_capital", values = [0.09, 0.11] }\n'
    'cols = { field = "target_margin", values = [0.2, 0.3] }\n'
)


@pytest.mark.parametrize(
    ("grid", "message"),
    [
        (
            'solve_for = "cash"\n' + _AXES,
            "solve_for must be one of high_growth, target_margin, cost_of_capital, "
            "sales_to_capital, failure_probability, not 'cash'",
        ),
        (
            'solve_for = "high_growth"\n' + _AXES.replace("cost_of_capital", "cost_of_captial"),
            "rows field 'cost_of_captial' is not an input (did you mean 'cost_of_capital'?)",
        ),
        (
            'solve_for = "high_growth"\n' + _AXES.replace("[0.2, 0.3]", "[]"),
            "cols values must be a list of at least one number",
        ),
        (
            'solve_for = "high_growth"\n' + _AXES.splitlines(keepends=True)[0],
            'cols must be { field = "...", values = [...] }',
        ),
        (
            'solve_for = "high_growth"\n' + _AXES.replace("cost_of_capital", "committed_firm"),
            "rows field 'committed_firm' is a schedule, not a number",
        ),
        (
            'solve_for = "target_margin"\n' + _AXES,
            "rows, cols and solve_for must be three different inputs",
        ),
        (
            'solve_for = "high_growth"\n' + _AXES.replace("cost_of_capital", "horizon"),
            "rows field 'horizon' counts years, so whole numbers",
        ),
    ],
)
def test_a_grid_the_report_cannot_solve_stops_the_load(tmp_path, grid, message):
    # A bad solve_for was a KeyError and a misspelled field a TypeError, deep in the run.
    with pytest.raises(ValueError, match=re.escape(f"[[grids]] entry 1: {message}")):
        report.load_config(_write(tmp_path, "\n[[grids]]\n" + grid))


def test_a_ticker_or_date_cannot_write_outside_the_output_folder(tmp_path):
    """A shared file's ticker and as_of name files inside the output folder, never a path."""
    text = _MINIMAL.replace('ticker = "TST"', 'ticker = "../../ESCAPED"').replace(
        'as_of = "2026-06-30"', 'as_of = "x/../../y"'
    )
    path = tmp_path / "shared.toml"
    path.write_text(text, encoding="utf-8")
    out = tmp_path / "deep" / "out"
    written = report.write_report(report.run(report.load_config(path)), out)
    assert written and all(p.resolve().parent == out.resolve() for p in written)


@pytest.mark.parametrize(
    ("text", "stem"),
    [
        ("acme_implied_2026-06-30", "acme_implied_2026-06-30"),
        ("../../x", "-..-x"),
        ("C:\\Windows\\x", "C--Windows-x"),
        ("\\\\host\\share", "--host-share"),
        ("CON", "CON_"),
        ("nul.txt", "nul_.txt"),
        ("NUL .txt", "NUL_.txt"),
        ("com¹", "com¹_"),
        (" .. ", "output"),
    ],
)
def test_file_stem_keeps_one_name_in_one_folder(text, stem):
    from markets_workbench.equity.filenames import file_stem

    assert file_stem(text) == stem


def test_a_valid_grid_still_loads_and_solves(tmp_path):
    grid = '\n[[grids]]\nsolve_for = "high_growth"\n' + _AXES
    cfg = report.load_config(_write(tmp_path, "\n[market]\nprice = 12.0\n" + grid))
    assert [spec["solve_for"] for spec in cfg.grids] == ["high_growth"]
    result = report.run(cfg)
    assert result.grids and all(frame.height == 4 for _, _, frame in result.grids)


def test_a_grid_over_a_count_of_years_runs_with_whole_numbers(tmp_path):
    """The horizon reaches range(): a grid over it once passed 10.0 and crashed mid-run."""
    grid = (
        '\n[[grids]]\nsolve_for = "high_growth"\n'
        'rows = { field = "horizon", values = [10, 12] }\n'
        'cols = { field = "target_margin", values = [0.2, 0.3] }\n'
    )
    cfg = report.load_config(_write(tmp_path, "\n[market]\nprice = 12.0\n" + grid))
    result = report.run(cfg)  # raised TypeError from range(10.0) before
    assert result.grids and all(frame.height == 4 for _, _, frame in result.grids)


_NOTED = """
[market]
"Reference" = 1500.0

[scenarios.base]
description = "The base inputs as they stand, $1T and all."
source = "https://www.sec.gov/example"

[scenarios.bear]
target_margin = 0.10
description = "  Margins stall at ten percent.  "

[scenarios.bull]
target_margin = 0.40

[weights]
base = 0.5
bear = 0.3
bull = 0.2

[regulation]
event_year = 3
probability = 0.5
[regulation.branches.capture]
probability = 0.4
shock_margin_delta = 0.05
[regulation.branches.slowdown]
probability = 0.6
shock_growth_delta = -0.1
"""


def test_scenario_description_and_source_go_to_notes_not_overrides(tmp_path):
    cfg = report.load_config(_write(tmp_path, _NOTED))
    assert cfg.scenarios == {
        "base": {},
        "bear": {"target_margin": 0.10},
        "bull": {"target_margin": 0.40},
    }
    assert cfg.scenario_notes == {
        "base": {
            "description": "The base inputs as they stand, $1T and all.",
            "source": "https://www.sec.gov/example",
        },
        "bear": {"description": "Margins stall at ten percent."},
    }
    result = report.run(cfg)  # the notes never reach the model as inputs
    assert result.scenarios.get_column("scenario").to_list()[:3] == ["base", "bear", "bull"]
    html = report.report_html(result)
    assert "<dt><b>base</b></dt>" in html and "$1T and all." in html
    assert "<a href='https://www.sec.gov/example'>" in html
    assert "<dt><b>bull</b></dt>" not in html  # no notes, no entry
    assert "<h3>Distribution</h3>" in html


def test_scenario_notes_must_be_strings(tmp_path):
    with pytest.raises(ValueError, match="description must be a string"):
        report.load_config(_write(tmp_path, "\n[scenarios.base]\ndescription = 3\n"))


@pytest.mark.parametrize("name", ["expected value", "implied at Market cap", "implied at"])
def test_reserved_scenario_names_are_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="reserved"):
        report.load_config(_write(tmp_path, f'\n[scenarios."{name}"]\ntarget_margin = 0.2\n'))


def test_distribution_in_result_summary_and_csvs(tmp_path):
    cfg = report.load_config(_write(tmp_path, _NOTED), price=12.0)
    result = report.run(cfg)
    assert result.distribution is not None
    stats = result.distribution.get_column("statistic").to_list()
    assert stats == [
        "mean",
        "p10",
        "median",
        "p90",
        "std",
        "P(above Market cap at $12.00)",
        "P(above Reference)",
    ]
    mean = result.distribution.row(0, named=True)
    assert mean["equity_value"] == result.weighted.row(-1, named=True)["equity_value"]
    lines = report.summary_lines(result)
    block = lines.index("  distribution of the weighted scenarios:")
    assert lines[block + 1].startswith("    mean: ") and "per share" in lines[block + 1]
    assert lines[block + 6].startswith("    P(above Market cap at $12.00): ")

    written = report.write_report(result, tmp_path / "out")
    stem = "tst_implied_2026-06-30"
    names = {p.name for p in written}
    for suffix in ("weighted", "distribution", "tree"):
        assert f"{stem}_{suffix}.csv" in names
        assert (tmp_path / "out" / f"{stem}_{suffix}.csv").exists()
    assert pl.read_csv(tmp_path / "out" / f"{stem}_distribution.csv").columns == [
        "statistic",
        "equity_value",
        "per_share",
        "probability",
    ]
    assert (
        pl.read_csv(tmp_path / "out" / f"{stem}_tree.csv").get_column("scenario").to_list()[-1]
        == "probability weighted"
    )


def test_no_weights_means_no_distribution_and_no_extra_csvs(tmp_path):
    result = report.run(report.load_config(_write(tmp_path)))
    assert result.weighted is None and result.distribution is None and result.tree is None
    names = {p.name for p in report.write_report(result, tmp_path / "out")}
    assert not any(n.endswith(("_weighted.csv", "_distribution.csv", "_tree.csv")) for n in names)


# ---------------------------------------------------------------- commitments

_COMMITMENT_ROWS = """year_start,year_end,category,flow,certainty,timing,amount_usd_m,counterparty,source_id,note
2026,2026,purchase_commitment,operating,firm,filed,5,,S1,fourth quarter stub
2027,2028,purchase_commitment,operating,firm,filed,200,,S1,
2027,2027,lease_not_commenced,operating,conditional,assumed,40,,S1,
2027,2027,finance_lease,capital,firm,filed,5,,S1,
"""
_COMMITMENTS_TABLE = """
[scenarios.slow]
high_growth = 0.05

[commitments]
file = "TST_commitments.csv"
compute_ratio = 0.5
conditional_weight = 0.5
stated_total_usd_m = 250
stated_conditional_usd_m = 40
"""
#: The same config as ``_COMMITMENTS_TABLE`` with no [commitments] table.
_SLOW_ONLY = "\n[scenarios.slow]\nhigh_growth = 0.05\n"


def _write_with_commitments(tmp_path: Path, table: str = _COMMITMENTS_TABLE) -> Path:
    """A config under ``implied/`` with its research folder beside it, as in the app."""
    config_dir = tmp_path / "implied"
    research = tmp_path / "research"
    config_dir.mkdir()
    research.mkdir()
    (research / "TST_commitments.csv").write_text(_COMMITMENT_ROWS, encoding="utf-8")
    (research / "TST_sources.csv").write_text(
        "source_id,theme,kind,publisher,title,published,url,retrieved,summary\n"
        "S1,primary_filings,primary,SEC,Filing,2026,https://example.com/a,2026-11-10,Summary\n",
        encoding="utf-8",
    )
    path = config_dir / "tst.toml"
    path.write_text(_MINIMAL + table, encoding="utf-8")
    return path


def test_commitments_table_loads_runs_and_writes(tmp_path):
    cfg = report.load_config(_write_with_commitments(tmp_path))
    c = cfg.commitments
    assert c is not None and c.compute_ratio == 0.5 and c.conditional_weight == 0.5
    # dollars by model year: 2026 is the stub, 2027 and 2028 are years 1 and 2
    assert c.schedule.base_year == 2026
    assert c.schedule.firm == (100e6, 100e6) and c.schedule.conditional == (40e6, 0.0)
    assert c.schedule.capital == (5e6, 0.0) and c.schedule.stub_firm == 5e6

    result = report.run(cfg)
    frame = result.commitments
    assert frame is not None
    assert frame.get_column("scenario").unique(maintain_order=True).to_list() == [
        report.BASE_INPUTS,
        "slow",
    ]
    first = frame.row(0, named=True)
    assert first["calendar_year"] == 2027
    assert first["committed"] == pytest.approx(100e6 + 0.5 * 40e6)
    # the same dollars are committed on every revenue path
    by_case = frame.group_by("scenario").agg(pl.col("committed").sum())
    assert by_case.get_column("committed").n_unique() == 1
    # the overlay leaves the valuation alone
    assert result.scenarios.filter(pl.col("scenario") == "slow").height == 1

    written = {p.name for p in report.write_report(result, tmp_path / "out")}
    assert "tst_implied_2026-06-30_commitments.csv" in written
    page = report.report_html(result)
    assert "<h2>Compute commitments</h2>" in page
    assert any("compute commitments" in line for line in report.summary_lines(result))
    notes = report.commitment_lines(result)
    assert "$250M" in notes[0] and "$40.0M is conditional" in notes[0]


def test_no_commitments_table_means_no_overlay_and_no_csv(tmp_path):
    result = report.run(report.load_config(_write(tmp_path)))
    assert result.config.commitments is None and result.commitments is None
    assert report.commitment_lines(result) == []
    names = {p.name for p in report.write_report(result, tmp_path / "out")}
    assert not any(n.endswith("_commitments.csv") for n in names)
    assert "<h2>Compute commitments</h2>" not in report.report_html(result)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("stated_total_usd_m = 250", "stated_total_usd_m = 300"), "do not reconcile"),
        (("conditional_weight = 0.5", "conditional_weight = 1.5"), "between 0 and 1"),
        (("conditional_weight = 0.5", "discount = 0.06"), "unknown keys"),
        (('file = "TST_commitments.csv"', 'file = "missing.csv"'), "No commitments file"),
        (("compute_ratio = 0.5\n", ""), "needs compute_ratio"),
        (("conditional_weight = 0.5", "tolerance_usd_m = -1"), "zero or more"),
    ],
)
def test_commitments_table_errors_name_the_config(tmp_path, change, message):
    path = _write_with_commitments(tmp_path, _COMMITMENTS_TABLE.replace(*change))
    with pytest.raises(ValueError, match=message) as error:
        report.load_config(path)
    assert "tst.toml" in str(error.value)


def test_commitments_tolerance_is_a_share_by_default_and_tolerance_usd_m_when_set(tmp_path):
    """The rows sum to 250: 0.1% of the stated total passes, or the fixed allowance."""

    def load(stated: str, tolerance: str | None):
        table = _COMMITMENTS_TABLE.replace(
            "stated_total_usd_m = 250", f"stated_total_usd_m = {stated}"
        )
        if tolerance is not None:
            table += f"tolerance_usd_m = {tolerance}\n"
        folder = tmp_path / f"{stated}_{tolerance}"
        folder.mkdir()
        return report.load_config(_write_with_commitments(folder, table))

    # 0.2 off passes the default share (0.25) and fails a 0.1 allowance
    assert load("250.2", None).commitments is not None
    with pytest.raises(ValueError, match=r"do not reconcile.*tolerance 0.1\)"):
        load("250.2", "0.1")
    # 1.0 off fails the default share and passes a 2.0 allowance
    with pytest.raises(ValueError, match=r"do not reconcile.*tolerance 0.3\)"):
        load("251", None)
    assert load("251", "2").commitments is not None


def test_commitments_are_lifted_onto_the_base_inputs(tmp_path):
    cfg = report.load_config(_write_with_commitments(tmp_path))
    c, base = cfg.commitments, cfg.base
    assert c.in_value and c.discount_rate is None
    assert base.carries_commitments
    assert base.compute_ratio == 0.5 and base.conditional_weight == 0.5
    assert base.target_compute_ratio is None
    assert base.committed_firm == c.schedule.firm
    assert base.committed_conditional == c.schedule.conditional
    # the shortfall is now inside the value: lower than the same file without the table
    plain = report.load_config(_write(tmp_path, _SLOW_ONLY))
    assert im.value(base).equity_value < im.value(plain.base).equity_value


def test_in_value_false_keeps_the_overlay_beside_the_value(tmp_path):
    """``in_value = false`` reproduces the overlay-only behavior: values as without the
    table, the overlay on the table's settings, and no statements."""
    table = _COMMITMENTS_TABLE + "in_value = false\ndiscount_rate = 0.072\n"
    cfg = report.load_config(_write_with_commitments(tmp_path, table))
    assert not cfg.commitments.in_value and not cfg.base.carries_commitments
    assert cfg.base.compute_ratio is None
    result = report.run(cfg)
    no_table = report.run(report.load_config(_write(tmp_path, _SLOW_ONLY)))
    assert result.scenarios.equals(no_table.scenarios)
    assert result.projections.equals(no_table.projections)
    assert result.statements is None and result.claim is None
    expected = cm.overlay(
        cfg.base, cfg.commitments.schedule, compute_ratio=0.5, conditional_weight=0.5
    )
    first = result.commitments.filter(pl.col("scenario") == report.BASE_INPUTS).drop("scenario")
    assert first.equals(expected)
    names = {p.name for p in report.write_report(result, tmp_path / "out")}
    assert not any(n.endswith("_statements.csv") for n in names)
    lines = report.commitment_lines(result)
    assert any("changes no value" in line for line in lines)
    assert any("needs the commitments in the value" in line for line in lines)


def test_in_value_false_overlay_reads_each_scenarios_own_levers(tmp_path):
    """With ``in_value = false`` a scenario that sets ``conditional_weight``,
    ``compute_ratio`` or ``target_compute_ratio`` gets an overlay on its own settings; the
    base row and a scenario that sets none of them keep the table's."""
    table = (
        _COMMITMENTS_TABLE.replace(
            "[scenarios.slow]\nhigh_growth = 0.05\n",
            "[scenarios.slow]\nhigh_growth = 0.05\n\n"
            "[scenarios.firm_only]\nconditional_weight = 0.0\n\n"
            "[scenarios.share]\ncompute_ratio = 0.3\ntarget_compute_ratio = 0.4\n",
        )
        + "in_value = false\n"
    )
    cfg = report.load_config(_write_with_commitments(tmp_path, table))
    c = cfg.commitments
    assert not cfg.base.carries_commitments
    assert (c.compute_ratio, c.target_compute_ratio, c.conditional_weight) == (0.5, None, 0.5)
    frame = report.run(cfg).commitments
    assert frame.get_column("scenario").unique(maintain_order=True).to_list() == [
        report.BASE_INPUTS,
        "slow",
        "firm_only",
        "share",
    ]

    def rows(name: str) -> pl.DataFrame:
        return frame.filter(pl.col("scenario") == name).drop("scenario")

    def expected(overrides: dict, **settings) -> pl.DataFrame:
        return cm.overlay(replace(cfg.base, **overrides), c.schedule, **settings)

    # the table's settings, not the inputs' defaults (a weight of 1, no compute ratio)
    assert rows(report.BASE_INPUTS).equals(expected({}, compute_ratio=0.5, conditional_weight=0.5))
    assert rows(report.BASE_INPUTS)["committed_conditional"][0] == pytest.approx(0.5 * 40e6)
    assert rows("slow").equals(
        expected({"high_growth": 0.05}, compute_ratio=0.5, conditional_weight=0.5)
    )
    # each scenario's own override
    firm_only = rows("firm_only")
    assert firm_only.equals(
        expected({"conditional_weight": 0.0}, compute_ratio=0.5, conditional_weight=0.0)
    )
    assert firm_only["committed_conditional"].to_list() == [0.0] * cfg.base.horizon
    share = rows("share")
    assert share.equals(
        expected(
            {"compute_ratio": 0.3, "target_compute_ratio": 0.4},
            compute_ratio=0.3,
            target_compute_ratio=0.4,
            conditional_weight=0.5,
        )
    )
    assert share["compute_ratio"][0] == pytest.approx(0.3 + 0.1 / cfg.base.margin_years)
    assert share["compute_ratio"][-1] == pytest.approx(0.4)
    assert share["committed"].equals(rows(report.BASE_INPUTS)["committed"])


@pytest.mark.parametrize("key", ["compute_ratio", "conditional_weight", "committed_firm"])
def test_base_may_not_set_what_commitments_sets(tmp_path, key):
    path = _write_with_commitments(tmp_path)
    value = "[1.0, 2.0]" if key == "committed_firm" else "0.4"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("shares = 10.0\n", f"shares = 10.0\n{key} = {value}\n"), "utf-8")
    with pytest.raises(ValueError, match=r"\[base\] sets .*which the \[commitments\] table sets"):
        report.load_config(path)


@pytest.mark.parametrize(
    ("line", "message"),
    [("in_value = 1", "in_value must be true or false"), ("discount_rate = 1.5", "discount_rate")],
)
def test_new_commitments_keys_are_checked(tmp_path, line, message):
    path = _write_with_commitments(tmp_path, _COMMITMENTS_TABLE + line + "\n")
    with pytest.raises(ValueError, match=message):
        report.load_config(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # float() would read false as 0, a debt-like comparison at 0%
        (("", "discount_rate = false"), r"discount_rate must be a number, not bool False"),
        (("", 'discount_rate = "0.072"'), r"discount_rate must be a number, not str '0\.072'"),
        (("", 'discount_rate = "low"'), r"discount_rate must be a number, not str 'low'"),
        (("", "discount_rate = 0.0"), r"discount_rate must be above 0 and below 1, not 0\.0"),
        (("", "discount_rate = -0.01"), r"discount_rate must be above 0 and below 1"),
        (("", "discount_rate = 1"), r"discount_rate must be above 0 and below 1"),
        (("", "discount_rate = nan"), r"discount_rate must be finite"),
        (("", "tolerance_usd_m = inf"), r"tolerance_usd_m must be finite"),
        (("", 'tolerance_usd_m = "250"'), r"tolerance_usd_m must be a number"),
        (("", "target_compute_ratio = true"), r"target_compute_ratio must be a number"),
        (("", "target_compute_ratio = 1.5"), r"target_compute_ratio must be between 0 and 1"),
        (("compute_ratio = 0.5", "compute_ratio = true"), r"compute_ratio must be a number"),
        (("compute_ratio = 0.5", "compute_ratio = 1.2"), r"compute_ratio must be between 0 and 1"),
        (("conditional_weight = 0.5", 'conditional_weight = "0.5"'), r"conditional_weight must"),
        (("stated_total_usd_m = 250", 'stated_total_usd_m = "250"'), r"stated_total_usd_m must"),
        (("stated_conditional_usd_m = 40", "stated_conditional_usd_m = [40]"), r"must be a number"),
    ],
)
def test_commitments_numbers_must_be_real_numbers(tmp_path, change, message):
    """Every number of the table is a TOML integer or float: true/false, strings (numeric
    or not), lists and inf or nan raise with the file, the table and the key."""
    old, new = change
    if old:
        table = _COMMITMENTS_TABLE.replace(old, new)
    else:
        table = _COMMITMENTS_TABLE + new + "\n"
    assert table != _COMMITMENTS_TABLE
    path = _write_with_commitments(tmp_path, table)
    with pytest.raises(ValueError, match=message) as error:
        report.load_config(path)
    assert str(error.value).startswith(f"{path}: [commitments] ")


def test_discount_rate_left_out_gives_no_comparison_and_a_rate_inside_gives_one(tmp_path):
    """Leaving ``discount_rate`` out is the way to skip the debt-like comparison; a rate
    above 0 and below 1 loads and gives one."""
    cfg = report.load_config(_write_with_commitments(tmp_path))
    assert cfg.commitments.discount_rate is None and report.run(cfg).claim is None
    folder = tmp_path / "with_rate"
    folder.mkdir()
    table = _COMMITMENTS_TABLE + "discount_rate = 0.072\n"
    cfg = report.load_config(_write_with_commitments(folder, table))
    assert cfg.commitments.discount_rate == 0.072
    assert report.run(cfg).claim is not None


def test_statements_csv_claim_and_report_sections(tmp_path):
    table = _COMMITMENTS_TABLE + "discount_rate = 0.072\n"
    cfg = report.load_config(_write_with_commitments(tmp_path, table))
    result = report.run(cfg)
    statements = result.statements
    assert statements is not None
    assert statements.columns == ["scenario", *im.STATEMENT_SCHEMA]
    assert statements.get_column("scenario").unique(maintain_order=True).to_list() == [
        report.BASE_INPUTS,
        "slow",
    ]
    assert result.claim == im.commitment_claim(cfg.base, discount_rate=0.072)
    # the overlay reads the valuation's split, so its shortfall is the statements'
    first = result.commitments.filter(pl.col("scenario") == report.BASE_INPUTS)
    assert first["shortfall"].equals(
        statements.filter(pl.col("scenario") == report.BASE_INPUTS)["shortfall"]
    )

    written = {p.name for p in report.write_report(result, tmp_path / "out")}
    stem = "tst_implied_2026-06-30"
    assert f"{stem}_statements.csv" in written
    back = pl.read_csv(tmp_path / "out" / f"{stem}_statements.csv")
    assert back.columns == statements.columns and back.height == statements.height
    page = report.report_html(result)
    assert "<h3>Operating statement, base inputs</h3>" in page
    assert "<h3>Commitments as debt</h3>" in page and "7.20%" in page
    assert "The overlay changes no value" not in page
    lines = report.commitment_lines(result)
    assert any("inside the value" in line for line in lines)
    assert any(line.startswith("Valued as debt at 7.2%") for line in lines)
    claim = report.claim_table(result.claim, discount_rate=0.072, shares=cfg.base.shares)
    assert claim.get_column("equity_value").to_list() == [
        result.claim.equity_operating,
        result.claim.equity_debt_like,
    ]
    # the change and its split, on the debt row only
    assert claim.columns[-3:] == ["equity_change", "rate_effect", "failure_effect"]
    assert claim["equity_change"].to_list() == [None, result.claim.adjustment]
    assert claim["rate_effect"].to_list() == [None, result.claim.rate_effect]
    assert claim["failure_effect"].to_list() == [None, result.claim.failure_effect]
    assert result.claim.adjustment == pytest.approx(
        result.claim.rate_effect + result.claim.failure_effect
    )
    # scope: firm 100 + 100 and half of the 40 conditional are revalued; the $250M file
    # total and the $5M finance lease are not
    scope = report.claim_scope(cfg.base, cfg.commitments)
    assert scope == {
        "claimed": pytest.approx(220e6),
        "aggregate": pytest.approx(250e6),
        "capital": pytest.approx(5e6),
    }
    debt_lines = [line for line in lines if line.startswith("Valued as debt")]
    assert len(debt_lines) == 1 and "from discounting at 7.2%" in debt_lines[0]
    # this file sets no failure probability: the whole change is the rate effect
    assert cfg.base.failure_probability == 0.0 and result.claim.failure_effect == 0.0
    assert "under failure" not in debt_lines[0]
    covers = next(line for line in lines if line.startswith("The comparison covers"))
    assert "the $220M of operating commitments after 2026" in covers
    assert "not the $250M aggregate and not the $5.0M of finance leases" in covers
    assert "not a cost of unused capacity" in covers and "lower bound" in covers
    assert "equity change" in page and "bracket the answer" not in page


def test_scenarios_may_set_the_commitment_levers(tmp_path):
    table = _COMMITMENTS_TABLE.replace(
        "[scenarios.slow]\nhigh_growth = 0.05\n",
        "[scenarios.slow]\nhigh_growth = 0.05\n\n[scenarios.firm_only]\nconditional_weight = 0.0\n",
    )
    result = report.run(report.load_config(_write_with_commitments(tmp_path, table)))
    rows = {r["scenario"]: r for r in result.scenarios.iter_rows(named=True)}
    assert rows["firm_only"]["conditional_weight"] == 0.0
    committed = result.commitments.group_by("scenario").agg(pl.col("committed").sum())
    totals = dict(committed.iter_rows())
    assert totals["firm_only"] < totals[report.BASE_INPUTS]
    # the scenario table still writes: no schedule column reaches the CSV
    names = report.write_report(result, tmp_path / "out")
    assert any(p.name.endswith("_scenarios.csv") for p in names)


# ---------------------------------------------------------------- reinvestment floor and funding


def test_capital_floor_lifts_the_capital_rows(tmp_path):
    for folder in "abcd":
        (tmp_path / folder).mkdir()
    plain = report.load_config(_write_with_commitments(tmp_path / "a"))
    assert not plain.commitments.capital_floor and plain.base.committed_capital == ()
    floored = report.load_config(
        _write_with_commitments(tmp_path / "b", _COMMITMENTS_TABLE + "capital_floor = true\n")
    )
    assert floored.commitments.capital_floor
    assert floored.base.committed_capital == floored.commitments.schedule.capital == (5e6, 0.0)
    assert im.value(floored.base).equity_value < im.value(plain.base).equity_value
    # the floor does not depend on in_value
    beside = report.load_config(
        _write_with_commitments(
            tmp_path / "c", _COMMITMENTS_TABLE + "capital_floor = true\nin_value = false\n"
        )
    )
    assert not beside.base.carries_commitments and beside.base.committed_capital == (5e6, 0.0)
    lines = report.commitment_lines(report.run(beside))
    assert any("floored at the committed capital" in line for line in lines)
    assert any("The reinvestment floor above is separate and does." in line for line in lines)
    with pytest.raises(ValueError, match="capital_floor must be true or false"):
        report.load_config(
            _write_with_commitments(tmp_path / "d", _COMMITMENTS_TABLE + "capital_floor = 1\n")
        )


@pytest.mark.parametrize("value", ["1", "0", '"true"', '"false"', "[true]"])
def test_capital_floor_must_be_a_toml_boolean(tmp_path, value):
    """``capital_floor`` takes only true or false, checked like ``in_value`` before the CSV
    is read, with the file, the table and the key in the message."""
    path = _write_with_commitments(tmp_path, _COMMITMENTS_TABLE + f"capital_floor = {value}\n")
    with pytest.raises(ValueError, match="capital_floor must be true or false") as error:
        report.load_config(path)
    assert str(error.value).startswith(f"{path}: [commitments] capital_floor ")


def test_base_may_not_set_committed_capital_beside_a_commitments_table(tmp_path):
    path = _write_with_commitments(tmp_path)
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("shares = 10.0\n", "shares = 10.0\ncommitted_capital = [1.0]\n"))
    with pytest.raises(ValueError, match=r"\[base\] sets \['committed_capital'\]"):
        report.load_config(path)


_FUNDING_TABLE = """
[scenarios.slow]
high_growth = 0.05

[funding]
minimum_cash = 5.0
debt_share = 0.5
cost_of_debt = 0.06

[[funding.offerings]]
year = 2028
amount = 20.0
discount = 0.1
label = "Follow-on"

[[funding.offerings]]
year = 2029
amount = 5.0
basis = "fixed"
price = 12.0
"""


def test_funding_table_parses_runs_and_writes(tmp_path):
    cfg = report.load_config(_write(tmp_path, _FUNDING_TABLE), price=12.0)
    assert cfg.funding == fd.FundingInputs(
        minimum_cash=5.0,
        debt_share=0.5,
        cost_of_debt=0.06,
        offerings=(
            fd.Offering(2028, 20.0, discount=0.1, label="Follow-on"),
            fd.Offering(2029, 5.0, "fixed", price=12.0),
        ),
    )
    result = report.run(cfg)
    frame = result.funding
    assert frame.columns == ["scenario", *fd.FUNDING_SCHEMA]
    cases = frame.get_column("scenario").unique(maintain_order=True).to_list()
    assert cases == [report.BASE_INPUTS, *result.scenario_inputs]
    assert cases[:2] == [report.BASE_INPUTS, "slow"]
    first = frame.filter(pl.col("scenario") == report.BASE_INPUTS).drop("scenario")
    plan = fd.funding_plan(cfg.base, cfg.funding, base_year=2026, price=12.0)
    assert first.equals(plan.frame)
    assert result.funding_summary == plan.summary
    assert first.get_column("equity_raised").sum() >= 25.0

    written = {p.name for p in report.write_report(result, tmp_path / "out")}
    stem = "tst_implied_2026-06-30"
    assert f"{stem}_funding.csv" in written
    back = pl.read_csv(tmp_path / "out" / f"{stem}_funding.csv")
    assert back.columns == frame.columns and back.height == frame.height
    page = report.report_html(result)
    assert "<h2>Funding and dilution</h2>" in page and "A layer outside the valuation" in page
    assert "Cash and how it is funded" in page and "Shares outstanding" in page
    lines = report.summary_lines(result)
    block = lines.index("  funding and dilution:")
    assert lines[block + 1].startswith("    On the base inputs cash starts at")
    notes = report.funding_lines(result)
    assert notes[-1] == report.NO_COMPENSATION_LEVER
    assert any(line.startswith("Secondary measure: from the $12.00 price") for line in notes)
    assert any("Offerings raise" in line for line in notes)


def test_funding_lines_label_the_measures(tmp_path):
    cfg = report.load_config(_write(tmp_path, _FUNDING_TABLE), price=12.0)
    lines = report.funding_lines(report.run(cfg))
    text = " ".join(lines)
    assert report.BURN_IN_VALUE in lines and report.BORROWING_NOTE in lines
    settings = report.funding_settings_line(cfg.funding, cfg.base)
    assert settings in lines
    assert "Cash earns 0.00% before tax and debt costs 6.00%" in settings
    assert "placeholders, not neutral settings" in settings
    assert "a pre-tax yield of 13.33% at the initial 10.00%" in settings
    # debt costs 6%: no warning
    assert fd.FREE_DEBT_NOTE not in lines
    # the discounted offering: a cost to today's holders and a gain to new investors
    assert "a cost to today's holders of" in text and "in today's dollars" in text
    assert "new investors gain" in text and "the two measures are not added" in text
    assert "convergence to the model's value on a path where the firm survives to year 10" in text
    assert "with the failure haircut still applied then and cash earning 0.00% before tax" in text


def test_free_debt_warns(tmp_path):
    free = _FUNDING_TABLE.replace("cost_of_debt = 0.06\n", "")
    cfg = report.load_config(_write(tmp_path, free), price=12.0)
    assert cfg.funding.borrows_free
    lines = report.funding_lines(report.run(cfg))
    assert fd.FREE_DEBT_NOTE in lines
    assert lines.index(fd.FREE_DEBT_NOTE) == 3


def test_fee_only_plan_says_new_investors_lose(tmp_path):
    # one offering at fair value with a fee: new holders bear their share of it
    table = "\n[funding]\nissue_cost = 0.05\n\n[[funding.offerings]]\nyear = 2028\namount = 20.0\n"
    result = report.run(report.load_config(_write(tmp_path, table)))
    s = result.funding_summary
    assert s.value_transferred < 0 < s.cost_to_holders_today
    text = " ".join(report.funding_lines(result))
    assert "new investors lose" in text and "gain -" not in text and "gain $-" not in text
    assert "a cost to today's holders of" in text


def test_unpriced_and_thin_equity_lines():
    inputs = im.DcfInputs(
        revenue=100.0,
        operating_margin=-0.9,
        high_growth=0.50,
        high_years=3,
        target_margin=-0.2,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.09,
        terminal_growth=0.03,
        sales_to_capital=1.5,
        cash=1.0,
        shares=10.0,
    )
    s = fd.funding_plan(inputs, fd.FundingInputs(minimum_cash=5.0), base_year=2026).summary
    line = report.unpriced_line(s)
    assert line.startswith("Offerings at the model's value could not be priced in 2027, 2028")
    assert "2035 and 2036" in line
    assert f"up to {charts.money(s.unpriced)} in a single year" in line
    assert "so the years are not added" in line
    assert s.unpriced == pytest.approx(4379.6, abs=0.05)
    thin = replace(s, thin_equity_years=(2031,))
    assert report.thin_equity_line(thin).startswith(
        "In 2031 an offering at the model's value was priced on equity before it of less than 10%"
    )


def test_missing_terms_line_names_the_cause():
    """the sentence for a missing value after the terms names the
    cause, a fixed price while fair value was not positive or today's value not positive."""
    negative = im.DcfInputs(
        revenue=100.0,
        operating_margin=-0.9,
        high_growth=0.50,
        high_years=3,
        target_margin=-0.2,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.09,
        terminal_growth=0.03,
        sales_to_capital=1.5,
        cash=1.0,
        shares=10.0,
    )
    fixed = fd.funding_plan(
        negative,
        fd.FundingInputs(offerings=(fd.Offering(2027, 30.0, "fixed", price=1.0),)),
        base_year=2026,
    ).summary
    assert fixed.value_per_share_after_terms is None
    line = report.missing_terms_line(fixed)
    assert line.startswith(f"Value per share today is -${-fixed.value_per_share_today:,.2f}. ")
    assert "It is not positive" in line and "as a gain to them" in line
    assert line.endswith(
        "neither a value after the issuance terms nor a cost to today's holders is given."
    )
    # with today's value positive the cause is the fixed price
    held = replace(fixed, opening_equity=50.0, value_per_share_today=5.0)
    line = report.missing_terms_line(held)
    assert line.startswith("Value per share today is $5.00. An offering at a fixed price was made")
    assert "while fair value was not positive" in line


def test_funding_lines_explain_a_missing_value_after_the_terms(tmp_path):
    """A config whose value today is negative, with a discounted offering once equity has
    turned positive: the report gives the reason rather than a restated gain."""
    table = """
[funding]
cost_of_debt = 0.05
auto_fund = false

[[funding.offerings]]
year = 2028
amount = 20.0
discount = 0.5
"""
    text = _MINIMAL.replace("operating_margin = 0.10", "operating_margin = 0.20")
    text = text.replace("high_growth = 0.20", "high_growth = 0.0")
    text = text.replace("target_margin = 0.25", "target_margin = 0.20")
    text = text.replace("mature_cost_of_capital = 0.09\n", "terminal_growth = 0.0\n")
    text = text.replace("cash = 10.0\ndebt = 5.0", "cash = 0.0\ndebt = 160.0")
    text = text.replace("revenue = 100.0", "revenue = 100.0\ntax_rate = 0.25")
    path = tmp_path / "neg.toml"
    path.write_text(text + table, encoding="utf-8")
    result = report.run(report.load_config(path))
    s = result.funding_summary
    assert s.value_per_share_today < 0 and s.equity_raised == 20.0
    assert s.value_per_share_after_terms is None and s.cost_to_holders_today is None
    lines = report.funding_lines(result)
    assert report.missing_terms_line(s) in lines
    assert not any("a gain to today's holders" in line for line in lines)
    assert "It is not positive" in report.report_html(result)


def test_funding_settings_line_at_a_full_tax_rate():
    """DcfInputs takes a tax rate of 1, at which no pre-tax cash
    yield earns the cost of capital after tax; the sentence says so instead of dividing by
    zero."""
    inputs = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.2,
        high_growth=0.05,
        target_margin=0.2,
        cost_of_capital=0.1,
        terminal_growth=0.02,
        shares=10.0,
        tax_rate=1.0,
    )
    line = report.funding_settings_line(fd.FundingInputs(), inputs)
    assert line.endswith(
        "only where cash earns the cost of capital after tax, which no pre-tax yield does at "
        "a 100% tax rate."
    )
    assert "a pre-tax yield of 13.33% at the initial 10.00%." in report.funding_settings_line(
        fd.FundingInputs(), replace(inputs, tax_rate=0.25)
    )


def test_funding_paragraph_names_both_pricing_bases(tmp_path):
    """the report's funding paragraph covers an offering at a fixed
    price as well as one at fair value less a discount."""
    page = report.report_html(report.run(report.load_config(_write(tmp_path, _FUNDING_TABLE))))
    assert (
        "an offering is priced at that equity per share less any discount, or at a fixed "
        "price set by hand." in page
    )


def test_no_funding_table_means_no_plan_and_no_csv(tmp_path):
    result = report.run(report.load_config(_write(tmp_path)))
    assert result.config.funding is None and result.funding is None
    assert result.funding_summary is None and report.funding_lines(result) == []
    names = {p.name for p in report.write_report(result, tmp_path / "out")}
    assert not any(n.endswith("_funding.csv") for n in names)
    # the methodology note has a heading of the same name; the report's own section does not
    # appear
    page = report.report_html(result)
    assert "Cash and how it is funded" not in page and "A layer outside the valuation" not in page


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (("debt_share = 0.5", "debt_ratio = 0.5"), r"\[funding\] has unknown keys \['debt_ratio'\]"),
        (('label = "Follow-on"', 'name = "Follow-on"'), r"entry 1 has unknown keys \['name'\]"),
        (("year = 2028\n", ""), "entry 1 needs year"),
        (("debt_share = 0.5", "debt_share = 2.0"), r"\[funding\] debt_share"),
        (("debt_share = 0.5", "auto_fund = 1"), "auto_fund must be true or false"),
        (('basis = "fixed"', 'basis = "market"'), "entry 2: offering basis"),
        (("year = 2029", "year = 2040"), r"years \[2040\] are outside the projection"),
        (("year = 2028", "year = 2026"), r"years \[2026\] are outside the projection"),
    ],
)
def test_funding_table_errors_name_the_config(tmp_path, change, message):
    path = _write(tmp_path, _FUNDING_TABLE.replace(*change))
    with pytest.raises(ValueError, match=message) as error:
        report.load_config(path)
    assert "tst.toml" in str(error.value)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        # float() would read true as 1 and false as 0, and "0.06" as 0.06
        (("minimum_cash = 5.0", "minimum_cash = true"), r"\[funding\] minimum_cash must be"),
        (("cost_of_debt = 0.06", 'cost_of_debt = "0.06"'), r"\[funding\] cost_of_debt must be"),
        (("debt_share = 0.5", "debt_share = nan"), r"\[funding\] debt_share must be"),
        (("debt_share = 0.5", "debt_cap = inf"), r"\[funding\] debt_cap must be finite"),
        (("debt_share = 0.5", 'debt_cap = "10"'), r"\[funding\] debt_cap must be finite"),
        (("debt_share = 0.5", 'auto_fund = "true"'), r"\[funding\] auto_fund must be true"),
        (("amount = 20.0", 'amount = "20.0"'), r"entry 1: offering amount must be a positive"),
        (("year = 2028\n", "year = 2028.0\n"), r"entry 1: offering year must be a whole number"),
        (("discount = 0.1", "discount = false"), r"entry 1: offering discount must be a number"),
        (("price = 12.0", "price = true"), r"entry 2: offering price must be a positive number"),
        (('label = "Follow-on"', "label = 3"), r"entry 1: offering label must be text"),
    ],
)
def test_funding_values_must_be_toml_numbers_and_booleans(tmp_path, change, message):
    """Like the ``[commitments]`` numbers, every ``[funding]`` number is a finite TOML
    integer or float and ``auto_fund`` a TOML boolean: true/false, strings and inf or nan
    raise with the file, the table (or the offering entry) and the key."""
    table = _FUNDING_TABLE.replace(*change)
    assert table != _FUNDING_TABLE
    path = _write(tmp_path, table)
    with pytest.raises(ValueError, match=message) as error:
        report.load_config(path)
    assert str(error.value).startswith((f"{path}: [funding] ", f"{path}: [[funding.offerings]] "))


def test_funding_table_needs_shares_and_a_dated_base(tmp_path):
    no_shares = _write(tmp_path, _FUNDING_TABLE)
    no_shares.write_text(
        no_shares.read_text(encoding="utf-8").replace("shares = 10.0\n", ""), encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"\[funding\] needs \[base\] shares"):
        report.load_config(no_shares)
    undated = _write(tmp_path, _FUNDING_TABLE)
    undated.write_text(
        undated.read_text(encoding="utf-8").replace('as_of = "2026-06-30"', 'as_of = "latest"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="as_of to be a date"):
        report.load_config(undated)


def test_a_scenario_may_not_take_the_base_inputs_name(tmp_path):
    table = _COMMITMENTS_TABLE.replace("[scenarios.slow]", '[scenarios."base inputs"]')
    cfg = report.load_config(_write_with_commitments(tmp_path, table))
    with pytest.raises(ValueError, match="reserved for the commitments table"):
        report.run(cfg)
