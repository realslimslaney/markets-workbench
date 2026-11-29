from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from markets_workbench.equity import segments as sg

ROOT = Path(__file__).resolve().parents[1]
M = 1e6


def test_revenue_shapes_by_hand():
    seg = sg.Segment(
        "a", revenue=100.0, target_revenue=400.0, margin=0.1, target_margin=0.2, sales_to_capital=2.0
    )
    # year 5 = 100 + 300 / 3 = 200; year 1 closes 20% of the gap to 200, year 2 30% of the rest
    path = sg.revenue_path(seg, 10, 5)
    assert path[:2] == pytest.approx((120.0, 144.0))
    assert path[4] == pytest.approx(200.0) and path[-1] == 400.0
    assert path[5] == pytest.approx(240.0)  # 200 + 20% of the 200 left to 400
    late = replace(seg, shape="late_linear", revenue=0.0, target_revenue=100.0)
    assert sg.revenue_path(late, 10, 5) == pytest.approx((0,) * 5 + (20, 40, 60, 80, 100))
    line = replace(seg, shape="linear")
    assert sg.revenue_path(line, 3, 1) == pytest.approx((200.0, 300.0, 400.0))
    listed = replace(seg, revenue_path=(110.0, 130.0, 160.0))
    assert sg.revenue_path(listed, 3, 1) == (110.0, 130.0, 160.0)
    with pytest.raises(ValueError, match="revenue_path has 3 values but the model runs 10 years"):
        sg.revenue_path(listed, 10, 5)
    assert sg.margin_path(seg, 4) == pytest.approx((0.125, 0.15, 0.175, 0.2))


def _one(**changes) -> sg.SegmentModel:
    seg = sg.Segment(
        "a",
        revenue=100.0,
        target_revenue=120.0,
        margin=0.20,
        target_margin=0.20,
        sales_to_capital=2.0,
        shape="linear",
    )
    base = dict(
        segments=(seg,),
        cost_of_capital=0.10,
        terminal_cost_of_capital=0.10,
        terminal_growth=0.02,
        terminal_roic=0.10,
        tax_rate=0.25,
        marginal_tax_rate=0.25,
        shares=10.0,
        years=2,
        switch_year=1,
    )
    return sg.SegmentModel(**{**base, **changes})


def test_a_two_year_case_by_hand():
    result = sg.segment_dcf(_one(debt=30.0, cash=10.0))
    # revenue 110, 120; EBIT 22, 24; after tax 16.5, 18; reinvestment 10 / 2 = 5 each year
    assert result.projection.get_column("fcff").to_list() == pytest.approx([11.5, 13.0])
    # terminal: 120 x 1.02 x 0.20 x 0.75 = 18.36; keep 1 - 0.02 / 0.10 = 0.8 -> 14.688; / 0.08
    assert result.terminal_fcff == pytest.approx(14.688)
    assert result.terminal_value == pytest.approx(183.6)
    pv = 11.5 / 1.1 + 13.0 / 1.21 + 183.6 / 1.21
    assert result.operating_value == pytest.approx(pv)
    assert result.equity_value == pytest.approx(pv - 20.0)
    assert result.per_share == pytest.approx((pv - 20.0) / 10.0)
    assert result.upside is None and result.shares_after_offering is None


def test_losses_carried_forward_failure_and_the_offering():
    # A 30 balance shields year 1's EBIT of 22 in full and 8 of year 2's 24.
    shielded = sg.segment_dcf(_one(nol=30.0))
    assert shielded.projection.get_column("nopat").to_list() == pytest.approx([22.0, 24 - 16 * 0.25])
    going = sg.segment_dcf(_one())
    # 20% chance of failure recovering half the going-concern value
    risky = sg.segment_dcf(_one(failure_probability=0.2, failure_recovery=0.5))
    assert risky.operating_value == pytest.approx(going.operating_value * 0.9)
    assert risky.by_segment["value"][0] == pytest.approx(risky.operating_value)
    # Proceeds raised at the value per share leave the value per share where it was.
    offered = sg.segment_dcf(_one(ipo_proceeds=50.0, price=20.0))
    assert offered.per_share == pytest.approx(going.per_share)
    assert offered.equity_value == pytest.approx(going.equity_value + 50.0)
    assert offered.shares_after_offering == pytest.approx(10.0 + 50.0 / going.per_share)
    assert offered.upside == pytest.approx(going.per_share / 20.0 - 1)
    # no growth in perpetuity: nothing is reinvested in the terminal year
    flat = sg.segment_dcf(_one(terminal_growth=0.0))
    assert flat.terminal_fcff == pytest.approx(120 * 0.20 * 0.75)


def test_a_stem_from_the_file_cannot_write_outside_the_output_folder(tmp_path):
    """The command line builds the stem from the file's as_of, text a shared file controls."""
    out = tmp_path / "deep" / "out"
    written = sg.write_outputs(None, sg.segment_dcf(_one()), out, "acme_x/../../ESCAPED")
    assert len(written) == 3 and all(p.resolve().parent == out.resolve() for p in written)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (dict(terminal_growth=0.10), "terminal_growth must be below"),
        (dict(shares=0.0), "shares must be positive"),
        (dict(switch_year=2), "switch_year from 1 to years - 1"),
        (dict(tax_rate=1.5), "tax_rate must be between 0 and 1"),
        (dict(terminal_roic=0.0), "terminal_roic must be positive"),
        (dict(years=2.5), "years must be a whole number"),
        (dict(nol=-1.0), "nol must be zero or positive"),
        (dict(segments=()), "at least one segment"),
    ],
)
def test_model_validation(changes, message):
    with pytest.raises(ValueError, match=message):
        _one(**changes)


def test_segment_validation():
    good = dict(revenue=1.0, target_revenue=2.0, margin=0.1, target_margin=0.2, sales_to_capital=2.0)
    with pytest.raises(ValueError, match="shape must be one of"):
        sg.Segment("a", **{**good, "shape": "s-curve"})
    with pytest.raises(ValueError, match="sales_to_capital must be positive"):
        sg.Segment("a", **{**good, "sales_to_capital": 0.0})
    with pytest.raises(ValueError, match="must not be negative"):
        sg.Segment("a", **{**good, "revenue": -1.0})
    assert sg.Segment("space_launch", **good).label == "Space Launch"
    with pytest.raises(ValueError, match="segment names repeat"):
        _one(segments=(sg.Segment("a", **good), sg.Segment("a", **good)))
