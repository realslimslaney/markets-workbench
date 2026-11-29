"""Tests for equity/commitments.py: the schedule file, its model-year alignment and the overlay.

Every schedule here is a small synthetic file written to a temporary folder.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import polars as pl
import pytest

from markets_workbench.equity import commitments as cm
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_report as report

_HEADER = (
    "year_start,year_end,category,flow,certainty,timing,amount_usd_m,counterparty,source_id,note"
)


def _write(tmp_path: Path, *lines: str) -> Path:
    path = tmp_path / "TEST_commitments.csv"
    path.write_text("\n".join([_HEADER, *lines]) + "\n", encoding="utf-8")
    return path


def _inputs(**changes) -> im.DcfInputs:
    values = dict(
        revenue=100e9,
        operating_margin=0.10,
        high_growth=0.20,
        target_margin=0.25,
        cost_of_capital=0.10,
        cash=50e9,
    )
    values.update(changes)
    return im.DcfInputs(**values)


def test_span_spreads_evenly_and_sums_to_the_row(tmp_path):
    rows = cm.load(_write(tmp_path, "2027,2030,purchase_commitment,operating,firm,filed,400,,S1,"))
    sched = cm.schedule(rows, base_year=2026)
    assert sched.firm == (100e6, 100e6, 100e6, 100e6)
    assert sum(sched.firm) == pytest.approx(400e6)
    assert sched.conditional == (0.0, 0.0, 0.0, 0.0) and sched.capital == (0.0, 0.0, 0.0, 0.0)
    assert sched.years == 4


def test_load_types_every_column_and_cleans_the_text(tmp_path):
    rows = cm.load(
        _write(
            tmp_path,
            "2027,2028,operating_lease,operating,firm,filed,1000.5,  Lessor   A ,S1,",
            "2029,2029,finance_lease,capital,conditional,assumed,0,,S1,a note",
        )
    )
    assert rows.schema == pl.Schema(cm.COMMITMENTS_SCHEMA)
    assert rows.row(0, named=True) == {
        "year_start": 2027,
        "year_end": 2028,
        "category": "operating_lease",
        "flow": "operating",
        "certainty": "firm",
        "timing": "filed",
        "amount_usd_m": 1000.5,
        "counterparty": "Lessor A",  # whitespace collapsed
        "source_id": "S1",
        "note": None,  # a blank optional cell
    }
    assert rows.get_column("note").to_list() == [None, "a note"]


def test_base_year_bucket_is_a_stub_not_year_one(tmp_path):
    rows = cm.load(
        _write(
            tmp_path,
            "2026,2026,purchase_commitment,operating,firm,filed,50,,S1,fourth quarter",
            "2026,2027,short_term_commitment,operating,conditional,assumed,80,,S1,",
            "2027,2027,purchase_commitment,operating,firm,filed,300,,S1,",
        )
    )
    sched = cm.schedule(rows, base_year=2026)
    assert sched.stub_firm == pytest.approx(50e6)
    assert sched.stub_conditional == pytest.approx(40e6)
    assert sched.firm == (300e6,)
    assert sched.conditional == (40e6,)
    # every dollar is either in the projection or in a stub
    total = sum(sched.firm) + sum(sched.conditional) + sched.stub_firm + sched.stub_conditional
    assert total == pytest.approx(430e6)


def test_a_schedule_inside_the_base_year_still_has_year_one(tmp_path):
    rows = cm.load(_write(tmp_path, "2025,2026,purchase_commitment,operating,firm,filed,20,,S1,"))
    sched = cm.schedule(rows, base_year=2026)
    assert sched.years == 1 and sched.firm == (0.0,)
    assert sched.stub_firm == pytest.approx(20e6)


def test_capital_rows_stay_out_of_the_operating_schedule(tmp_path):
    rows = cm.load(
        _write(
            tmp_path,
            "2027,2028,finance_lease,capital,firm,filed,200,,S1,",
            "2026,2026,finance_lease,capital,conditional,filed,30,,S1,",
            "2027,2027,operating_lease,operating,firm,filed,10,,S1,",
        )
    )
    sched = cm.schedule(rows, base_year=2026)
    assert sched.firm == (10e6, 0.0)
    assert sched.capital == (100e6, 100e6)
    assert sched.stub_capital == pytest.approx(30e6)
    assert sched.committed() == (10e6, 0.0)


def test_window_rows_load_spread_evenly_and_total_by_timing(tmp_path):
    rows = cm.load(
        _write(
            tmp_path,
            "2027,2027,purchase_commitment,operating,firm,filed,30,,S1,",
            "2027,2030,lease_not_commenced,operating,conditional,window,80,Lessor A,S1,",
            "2028,2029,post_period_commitment,operating,firm,assumed,10,,S1,",
        )
    )
    assert cm.TIMINGS == ("filed", "window", "assumed")
    # a window row is spread like any other: evenly over its calendar years
    sched = cm.schedule(rows, base_year=2026)
    assert sched.conditional == (20e6, 20e6, 20e6, 20e6)
    assert sched.firm == (30e6, 5e6, 5e6, 0.0)
    assert cm.timing_totals(rows) == {"filed": 30e6, "window": 80e6, "assumed": 10e6}
    # every timing value is a key, in TIMINGS order, even when no row uses it
    totals = cm.timing_totals(rows.filter(pl.col("timing") == "filed"))
    assert list(totals) == list(cm.TIMINGS) and totals["window"] == 0.0


def test_bad_rows_list_every_line(tmp_path):
    path = _write(
        tmp_path,
        "2030,2027,purchase_commitment,operating,firm,filed,10,,S1,",
        "2027,2027,rent,operating,maybe,guessed,10,,S1,",
        "2027,2027,purchase_commitment,sideways,firm,filed,-5,,S9,",
        "2027,2027,purchase_commitment,operating,firm,filed,,,S1,",
        "1800,2027,purchase_commitment,operating,firm,filed,10,,S1,",
        "2027,2027,purchase_commitment,operating,firm,filed,ten,,S1,",
    )
    with pytest.raises(ValueError) as error:
        cm.load(path, source_ids={"S1"})
    message = str(error.value)
    assert "line 2: year_start 2030 is after year_end 2027" in message
    assert "line 3: category 'rent' is not one of" in message
    assert "line 3: certainty 'maybe'" in message and "line 3: timing 'guessed'" in message
    assert "line 4: flow 'sideways'" in message
    assert "line 4: amount_usd_m must be zero or more" in message
    assert "line 4: source_id 'S9' is not in the sources file" in message
    assert "line 5: amount_usd_m is blank" in message
    assert "line 6: year_start and year_end must be calendar years" in message
    assert "line 7: amount_usd_m: 'ten' is not a number" in message
    assert message.startswith("TEST_commitments.csv line 2:")


def test_columns_must_be_exactly_the_schema(tmp_path):
    path = tmp_path / "TEST_commitments.csv"
    path.write_text("year_start,year_end,amount_usd_m,extra\n2027,2027,1,x\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"columns must be exactly.*unexpected \['extra'\]"):
        cm.load(path)


def test_missing_and_empty_files_are_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="No commitments file"):
        cm.load(tmp_path / "nothing.csv")
    with pytest.raises(ValueError, match="no commitments below the header"):
        cm.load(_write(tmp_path))


def test_rows_must_reconcile_to_stated_totals(tmp_path):
    rows = cm.load(
        _write(
            tmp_path,
            "2027,2027,purchase_commitment,operating,firm,filed,900,,S1,",
            "2027,2027,lease_not_commenced,operating,conditional,assumed,100,,S1,",
        )
    )
    cm.reconcile(rows, stated_total_usd_m=1000.4, stated_conditional_usd_m=100)
    with pytest.raises(ValueError, match="the total rows sum to 1,000.0 against the stated 1,200.0"):
        cm.reconcile(rows, stated_total_usd_m=1200)
    with pytest.raises(
        ValueError, match="the conditional rows sum to 100.0 against the stated 250.0"
    ):
        cm.reconcile(rows, stated_total_usd_m=1000, stated_conditional_usd_m=250)


def test_reconcile_takes_a_share_of_the_total_by_default_and_a_fixed_allowance_when_given(
    tmp_path,
):
    rows = cm.load(
        _write(
            tmp_path,
            "2027,2027,purchase_commitment,operating,firm,filed,99000,,S1,",
            "2027,2027,lease_not_commenced,operating,conditional,assumed,1000,,S1,",
        )
    )
    # default: 0.1% of each stated figure, $100M on a $100,000M total
    cm.reconcile(rows, stated_total_usd_m=100_090)
    with pytest.raises(ValueError, match=r"stated 100,110.0 \(\$ millions, tolerance 100.1\)"):
        cm.reconcile(rows, stated_total_usd_m=100_110)
    # a fixed allowance replaces the share, tighter or looser, for every check
    with pytest.raises(ValueError, match=r"stated 100,090.0 \(\$ millions, tolerance 50.0\)"):
        cm.reconcile(rows, stated_total_usd_m=100_090, tolerance_usd_m=50)
    cm.reconcile(rows, stated_total_usd_m=100_250, tolerance_usd_m=250)
    cm.reconcile(
        rows, stated_total_usd_m=100_000, stated_conditional_usd_m=1_200, tolerance_usd_m=250
    )
    with pytest.raises(ValueError, match="the conditional rows sum to 1,000.0 against the stated"):
        cm.reconcile(
            rows, stated_total_usd_m=100_000, stated_conditional_usd_m=1_300, tolerance_usd_m=250
        )
    cm.reconcile(rows, stated_total_usd_m=100_000, tolerance_usd_m=0)
    with pytest.raises(ValueError, match="tolerance_usd_m must be zero or more"):
        cm.reconcile(rows, stated_total_usd_m=100_000, tolerance_usd_m=-1)


def test_overlay_shortfall_is_committed_less_need_floored_at_zero():
    inputs = _inputs()
    sched = cm.Schedule(
        base_year=2026, firm=(90e9, 60e9), conditional=(20e9, 0.0), capital=(0.0, 0.0)
    )
    frame = cm.overlay(inputs, sched, compute_ratio=0.5, conditional_weight=0.5)
    assert frame.height == inputs.horizon and frame.schema == cm.OVERLAY_SCHEMA
    first, second, third = (
        frame.row(0, named=True),
        frame.row(1, named=True),
        frame.row(2, named=True),
    )
    # year 1: revenue 120, need 60, committed 90 + half of 20
    assert first["calendar_year"] == 2027
    assert first["compute_need"] == pytest.approx(60e9)
    assert first["committed_conditional"] == pytest.approx(10e9)
    assert first["shortfall"] == pytest.approx(40e9)
    # year 2: revenue 144, need 72, committed 60: nothing is unused
    assert second["shortfall"] == 0.0
    # past the schedule nothing is committed
    assert third["committed"] == 0.0 and third["shortfall"] == 0.0
    projection = im.project(inputs)
    assert first["cumulative_cash"] == pytest.approx(inputs.cash + projection["fcff"][0] - 40e9)
    assert second["cumulative_cash"] == pytest.approx(
        first["cumulative_cash"] + projection["fcff"][1]
    )


def test_compute_ratio_converges_over_the_margin_years():
    inputs = _inputs(margin_years=4)
    path = cm.compute_ratio_path(inputs, 0.60, 0.40)
    assert path[:4] == pytest.approx([0.55, 0.50, 0.45, 0.40])
    assert path[4:] == pytest.approx([0.40] * 6)
    assert cm.compute_ratio_path(inputs, 0.60) == pytest.approx([0.60] * 10)
    with pytest.raises(ValueError, match="between 0 and 1"):
        cm.compute_ratio_path(inputs, 1.2)
    # the overlay and the valuation draw the same path
    valued = replace(inputs, compute_ratio=0.60, target_compute_ratio=0.40)
    assert im.compute_ratio_path(valued) == path


_SCHED = cm.Schedule(
    base_year=2026, firm=(90e9, 60e9, 80e9), conditional=(20e9, 0.0, 10e9), capital=(0.0,) * 3
)


def test_overlay_of_inputs_that_carry_commitments_reads_the_valuation():
    """With the schedule inside the value the overlay shows the valuation's own split, and
    cash does not take the shortfall off a second time."""
    inputs = cm.with_schedule(_inputs(), _SCHED, compute_ratio=0.5, conditional_weight=0.5)
    assert inputs.carries_commitments
    frame = cm.overlay(inputs, _SCHED)
    statement = im.statements(inputs)
    assert frame.schema == cm.OVERLAY_SCHEMA
    for column in ("compute_need", "committed", "shortfall", "fcff", "revenue"):
        assert frame[column].equals(statement[column]), column
    assert frame["committed"].to_list() == pytest.approx(
        (frame["committed_firm"] + frame["committed_conditional"]).to_list()
    )
    assert frame["shortfall"][0] == pytest.approx(90e9 + 10e9 - 60e9)
    # fcff already carries the shortfall after tax: cash is opening cash plus fcff to date
    assert frame["cumulative_cash"].to_list() == pytest.approx(
        (inputs.cash + statement["fcff"].cum_sum()).to_list()
    )
    # the keywords may repeat the inputs' settings but not change them
    assert frame.equals(cm.overlay(inputs, _SCHED, compute_ratio=0.5, conditional_weight=0.5))
    with pytest.raises(ValueError, match="conditional_weight"):
        cm.overlay(inputs, _SCHED, conditional_weight=1.0)
    other = cm.Schedule(base_year=2026, firm=(1.0,), conditional=(0.0,), capital=(0.0,))
    with pytest.raises(ValueError, match="schedule differs"):
        cm.overlay(inputs, other)


def test_overlay_without_commitments_needs_a_ratio():
    with pytest.raises(ValueError, match="needs compute_ratio"):
        cm.overlay(_inputs(), _SCHED)


def test_conditional_weight_is_bounded():
    sched = cm.Schedule(base_year=2026, firm=(1.0,), conditional=(2.0,), capital=(0.0,))
    assert sched.committed(0.25) == (1.5,)
    with pytest.raises(ValueError, match="between 0 and 1"):
        sched.committed(1.5)


# ---------------------------------------------------------------- a file tied to its filing

#: A synthetic filing: a contractual obligations table by year to 2029 (purchase
#: commitments, operating and finance leases), a lease not yet commenced over a stated
#: window, and a commitment made after the period, its years assumed.
_FILING_ROWS = (
    "2026,2026,purchase_commitment,operating,firm,filed,400,,S1,fourth quarter",
    "2027,2027,purchase_commitment,operating,firm,filed,1500,Supplier A,S1,",
    "2028,2028,purchase_commitment,operating,firm,filed,1800,Supplier A,S1,",
    "2029,2029,purchase_commitment,operating,firm,filed,1700,,S1,",
    "2027,2027,operating_lease,operating,firm,filed,120,,S1,",
    "2028,2028,operating_lease,operating,firm,filed,130,,S1,",
    "2028,2029,finance_lease,capital,firm,filed,600,Lessor B,S1,",
    "2027,2030,lease_not_commenced,operating,conditional,window,1000,Lessor C,S2,",
    "2029,2031,post_period_commitment,operating,firm,assumed,750,Supplier D,S2,",
)
_SOURCES = (
    "source_id,theme,kind,publisher,title,published,url,retrieved,summary\n"
    "S1,primary_filings,primary,Synthetic,Annual report,2026,https://example.com/a,2026-11-10,Table\n"
    "S2,primary_filings,primary,Synthetic,Later report,2026,https://example.com/b,2026-11-10,Notes\n"
)
_CONFIG = """[company]
ticker = "TEST"
name = "Test Co"
as_of = "2026-06-30"

[base]
revenue = 10.0e9
operating_margin = 0.05
high_growth = 0.25
target_margin = 0.25
cost_of_capital = 0.10
sales_to_capital = 2.0
cash = 3.0e9
shares = 1.0e9

[commitments]
file = "TEST_commitments.csv"
compute_ratio = 0.5
stated_total_usd_m = {total}
stated_conditional_usd_m = 1000
tolerance_usd_m = 5
"""


def _filing(tmp_path: Path, total: float = 8000, *rows: str) -> Path:
    """The synthetic config under ``implied/`` with its research folder beside it."""
    research = tmp_path / "research"
    research.mkdir(exist_ok=True)
    _write(research, *(rows or _FILING_ROWS))
    (research / "TEST_sources.csv").write_text(_SOURCES, encoding="utf-8")
    folder = tmp_path / "implied"
    folder.mkdir(exist_ok=True)
    path = folder / "test.toml"
    path.write_text(_CONFIG.format(total=total), encoding="utf-8")
    return path


def test_a_research_file_ties_to_the_totals_its_config_states(tmp_path):
    cfg = report.load_config(_filing(tmp_path))
    rows = cfg.commitments.rows
    assert cfg.commitments.path == tmp_path.resolve() / "research" / "TEST_commitments.csv"

    def total(mask: pl.Expr) -> float:
        return float(rows.filter(mask).get_column("amount_usd_m").sum())

    # the obligations table by category and by year, and the buckets outside it
    table = pl.col("category").is_in(["purchase_commitment", "operating_lease", "finance_lease"])
    assert total(table) == pytest.approx(6250)
    by_year = {2026: 400, 2027: 1620, 2028: 1930}
    for year, amount in by_year.items():
        in_year = table & (pl.col("year_start") == year) & (pl.col("year_end") == year)
        assert total(in_year) == pytest.approx(amount), year
    assert total(pl.col("category") == "lease_not_commenced") == pytest.approx(1000)
    assert total(pl.col("certainty") == "conditional") == pytest.approx(1000)
    capital = rows.filter(pl.col("flow") == "capital")
    assert set(capital.get_column("counterparty")) == {"Lessor B"}
    assert cm.timing_totals(rows) == {"filed": 6250e6, "window": 1000e6, "assumed": 750e6}

    # dollars by model year: the 2026 stub, then 2027 to 2031
    sched = cfg.commitments.schedule
    assert sched.base_year == 2026 and sched.years == 5
    assert sched.stub_firm == pytest.approx(400e6)
    assert sched.firm == pytest.approx((1620e6, 1930e6, 1950e6, 250e6, 250e6))
    assert sched.conditional == pytest.approx((250e6,) * 4 + (0.0,))
    assert sched.capital == pytest.approx((0.0, 300e6, 300e6, 0.0, 0.0))
    spread = sum(sched.firm) + sum(sched.conditional) + sum(sched.capital) + sched.stub_firm
    assert spread == pytest.approx(8000e6)
    # in the value by default: the base inputs carry the operating split
    assert cfg.base.carries_commitments
    assert cfg.base.committed_firm == sched.firm


def test_a_file_that_does_not_reconcile_names_the_config(tmp_path):
    path = _filing(tmp_path, total=8100)
    with pytest.raises(ValueError) as error:
        report.load_config(path)
    message = str(error.value)
    assert message.startswith(f"{path}: [commitments] commitments do not reconcile")
    assert "the total rows sum to 8,000.0 against the stated 8,100.0" in message


def test_every_source_id_must_be_in_the_sources_file(tmp_path):
    rows = (*_FILING_ROWS[:-1], "2029,2031,post_period_commitment,operating,firm,assumed,750,,S3,")
    with pytest.raises(ValueError, match="source_id 'S3' is not in the sources file"):
        report.load_config(_filing(tmp_path, 8000, *rows))
