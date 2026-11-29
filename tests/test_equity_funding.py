"""Tests for funding and dilution after the reverse DCF (markets_workbench.equity.funding)."""

from __future__ import annotations

import math
from dataclasses import replace

import polars as pl
import pytest

from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im


def _inputs(**overrides) -> im.DcfInputs:
    """A firm that burns cash for three years before its cash flows turn."""
    values = dict(
        revenue=100.0,
        operating_margin=-0.20,
        high_growth=0.50,
        high_years=3,
        target_margin=0.25,
        margin_years=10,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.09,
        terminal_growth=0.03,
        sales_to_capital=1.5,
        tax_rate=0.25,
        cash=40.0,
        debt=5.0,
        shares=10.0,
    )
    values.update(overrides)
    return im.DcfInputs(**values)


#: The same firm with a failure haircut, a take-or-pay schedule that runs past the horizon
#: and committed capital that floors reinvestment in years 2 and 3.
_LOADED = dict(
    failure_probability=0.15,
    failure_recovery=0.4,
    compute_ratio=0.5,
    committed_firm=(150.0,) * 4 + (0.0,) * 6 + (900.0,) * 3,
    committed_capital=(0.0, 400.0, 400.0),
)


def _plan(inputs: im.DcfInputs | None = None, **settings) -> fd.FundingResult:
    return fd.funding_plan(inputs or _inputs(), fd.FundingInputs(**settings), base_year=2026)


def _rows(result: fd.FundingResult) -> list[dict]:
    return list(result.frame.iter_rows(named=True))


# ---------------------------------------------------------------- the value roll


@pytest.mark.parametrize(
    "inputs",
    [_inputs(), _inputs(**_LOADED), _inputs(failure_probability=0.3, liquidation_value=50.0)],
    ids=["plain", "commitments-floor-failure", "liquidation-floor"],
)
def test_roll_forward_lands_on_terminal_value(inputs):
    valuation = im.value(inputs)
    path = fd.operating_value_path(inputs)
    assert len(path) == inputs.horizon + 1
    assert path[0] == valuation.operating_value
    discount = im.project(inputs).get_column("discount_factor")[-1]
    at_horizon = valuation.terminal_value - valuation.pv_tail_shortfall / discount
    assert path[-1] == pytest.approx(at_horizon, rel=1e-9)
    # the frame's operating value is the same roll
    frame = _plan(inputs).frame
    assert frame.get_column("operating_value").to_list() == pytest.approx(path[1:], rel=1e-12)


def test_loaded_case_carries_a_tail_and_a_binding_floor():
    # guards the parameterized case above: it must exercise the tail and the floor
    inputs = _inputs(**_LOADED)
    assert im.value(inputs).pv_tail_shortfall > 0
    assert sum(im.floor_excess(inputs)) > 0


@pytest.mark.parametrize(
    "inputs",
    [
        _inputs(),
        _inputs(**_LOADED),
        _inputs(failure_probability=0.2),
        _inputs(committed_capital=(0.0, 400.0)),
        _inputs(operating_margin=-0.9, target_margin=-0.1, failure_probability=0.5),
    ],
    ids=["plain", "commitments-floor-failure", "failure", "floor", "negative-operating-value"],
)
def test_opening_equity_matches_value(inputs):
    valuation = im.value(inputs)
    summary = _plan(inputs).summary
    # read from the valuation, so equal to the last bit
    assert summary.opening_equity == valuation.equity_value
    assert summary.value_per_share_today == pytest.approx(valuation.per_share, rel=1e-12)
    assert summary.shares_today == inputs.shares


# ---------------------------------------------------------------- the failure rule at each date


def _engine_equity(inputs: im.DcfInputs, row: dict) -> float:
    """Equity before issue on the engine's own failure rule at the row's date."""
    return im.failure_adjusted(row["operating_value"], inputs)[1] + row["cash"] - row["debt"]


def test_failure_rule_applies_at_each_date_once_a_negative_value_turns_positive():
    # operating value negative at year 0 and positive from year 5: a share frozen at year 0
    # would be 1 and leave the later positive values unhaircut
    turn = im.DcfInputs(
        revenue=100.0,
        operating_margin=-0.6,
        high_growth=0.25,
        target_margin=0.12,
        cost_of_capital=0.10,
        sales_to_capital=1.0,
        cash=900.0,
        shares=10.0,
        failure_probability=0.4,
        failure_recovery=0.25,
    )
    valuation = im.value(turn)
    assert valuation.operating_value < 0
    assert valuation.failure_adjusted_value == valuation.operating_value
    rows = _rows(fd.funding_plan(turn, fd.FundingInputs(auto_fund=False)))
    values = [r["operating_value"] for r in rows]
    assert values[3] < 0 < values[4]
    for row in rows:
        v = row["operating_value"]
        # nothing is raised, so equity before issue is equity after the year
        assert row["equity_before_issue"] == _engine_equity(turn, row)
        if v > 0:
            # p x (1 - recovery) = 30% off a positive value
            assert row["equity_before_issue"] == pytest.approx(0.7 * v + row["cash"], rel=1e-12)
        else:
            assert row["equity_before_issue"] == pytest.approx(v + row["cash"], rel=1e-12)
    # the year-0 share (1, from a negative value) would leave 30% of 559.5 unhaircut in 2036
    assert values[-1] == pytest.approx(559.5, abs=0.05)


def test_a_negative_value_is_never_made_less_negative():
    # operating value positive at year 0 and negative from year 2: a share frozen at 0.7
    # would shrink the later negative values by 30%
    flip = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.3,
        high_growth=0.02,
        high_years=1,
        target_margin=-0.05,
        margin_years=10,
        cost_of_capital=0.10,
        sales_to_capital=3.0,
        cash=50.0,
        shares=10.0,
        failure_probability=0.4,
        failure_recovery=0.25,
        terminal_growth=0.02,
    )
    valuation = im.value(flip)
    assert valuation.operating_value > 0
    assert valuation.failure_adjusted_value == pytest.approx(0.7 * valuation.operating_value)
    rows = _rows(fd.funding_plan(flip, fd.FundingInputs(auto_fund=False)))
    negative = [r for r in rows if r["operating_value"] < 0]
    assert len(negative) == 9
    for row in negative:
        assert row["equity_before_issue"] == row["operating_value"] + row["cash"] - row["debt"]
    assert rows[0]["equity_before_issue"] == pytest.approx(
        0.7 * rows[0]["operating_value"] + rows[0]["cash"], rel=1e-12
    )


def test_liquidation_floor_moves_the_haircut_with_the_value():
    # with a liquidation value the haircut is not a fixed share: the engine's rule at each date
    inputs = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.05,
        high_growth=0.4,
        target_margin=0.25,
        cost_of_capital=0.1,
        cash=10.0,
        shares=10.0,
        failure_probability=0.3,
        failure_recovery=0.2,
        liquidation_value=400.0,
    )
    valuation = im.value(inputs)
    frozen = valuation.failure_adjusted_value / valuation.operating_value
    rows = _rows(fd.funding_plan(inputs, fd.FundingInputs(auto_fund=False)))
    for row in rows:
        assert row["equity_before_issue"] == _engine_equity(inputs, row)
    last = rows[-1]
    # 2,128.2 on the rule at year 10, against 2,212.5 on the year-0 share
    assert last["equity_before_issue"] - last["cash"] == pytest.approx(2128.2, abs=0.05)
    assert frozen * last["operating_value"] == pytest.approx(2212.5, abs=0.05)


def test_operating_value_of_exactly_zero_carries_no_haircut():
    # no margin and no growth: every cash flow and the terminal value are exactly zero, so
    # the operating value is 0.0 at every date; a liquidation value above it adds nothing
    zero = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.0,
        high_growth=0.0,
        target_margin=0.0,
        cost_of_capital=0.10,
        terminal_growth=0.0,
        cash=30.0,
        debt=10.0,
        shares=10.0,
        failure_probability=0.3,
        failure_recovery=0.2,
        liquidation_value=50.0,
    )
    valuation = im.value(zero)
    assert valuation.operating_value == 0.0 and valuation.failure_adjusted_value == 0.0
    assert im.failure_adjusted(0.0, zero) == (50.0, 0.0)
    result = fd.funding_plan(zero, fd.FundingInputs(minimum_cash=5.0))
    assert result.summary.opening_equity == valuation.equity_value == 20.0
    assert result.frame["operating_value"].to_list() == [0.0] * 10
    assert result.frame["equity_before_issue"].to_list() == [20.0] * 10
    assert result.frame["fair_value_per_share"].to_list() == [2.0] * 10


# ---------------------------------------------------------------- cash and funding


def test_cash_identity_each_year():
    inputs = _inputs(**_LOADED)
    offerings = (
        fd.Offering(2028, 30.0, discount=0.1),
        fd.Offering(2028, 5.0, "fixed", price=2.0),
        fd.Offering(2031, 12.0),
    )
    result = _plan(
        inputs,
        minimum_cash=25.0,
        cash_yield=0.04,
        cost_of_debt=0.07,
        debt_share=0.4,
        debt_cap=60.0,
        auto_discount=0.05,
        issue_cost=0.03,
        offerings=offerings,
    )
    previous = inputs.cash
    for row in _rows(result):
        expected = (
            previous
            + row["fcff"]
            + row["interest_income"]
            - row["interest_expense"]
            + row["debt_issued"]
            + row["equity_raised"]
            - row["issue_costs"]
        )
        assert row["cash"] == pytest.approx(expected, rel=1e-12, abs=1e-9)
        # equity after the year's funding is the failure-adjusted value plus cash less debt
        equity = _engine_equity(inputs, row)
        assert row["value_per_share"] * row["shares"] == pytest.approx(equity, rel=1e-9)
        # interest on the opening balances, after tax; a negative balance earns nothing
        assert row["interest_income"] == pytest.approx(0.04 * max(previous, 0.0) * 0.75)
        previous = row["cash"]
    assert result.frame.schema == pl.Schema(fd.FUNDING_SCHEMA)


def test_no_gap_means_no_issuance():
    rich = _inputs(cash=1_000.0)
    result = _plan(rich, minimum_cash=5.0, debt_share=0.5)
    frame = result.frame
    assert (frame["funding_gap"] == 0).all() and (frame["equity_raised"] == 0).all()
    assert (frame["debt_issued"] == 0).all() and (frame["shares"] == rich.shares).all()
    assert frame["issue_price"].is_null().all()
    s = result.summary
    assert s.first_shortfall_year is None and s.unfunded_years == ()
    assert s.value_per_share_after_terms == s.value_per_share_today
    assert s.ownership_retained == 1.0 and s.value_transferred == 0.0


def test_cash_never_below_minimum_when_auto_funded():
    inputs = _inputs(**_LOADED)
    for share in (0.0, 0.3, 1.0):
        for cap in (None, 10.0):
            result = _plan(
                inputs,
                minimum_cash=20.0,
                debt_share=share,
                debt_cap=cap,
                cost_of_debt=0.08,
                auto_discount=0.1,
                issue_cost=0.02,
            )
            cash = result.frame.get_column("cash").to_list()
            assert min(cash) >= 20.0 - 1e-9, (share, cap)
            assert (result.frame["unfunded"] == 0).all()
            assert result.summary.first_shortfall_year is not None
            assert result.summary.equity_raised + result.summary.debt_issued > 0


def test_debt_share_and_cap_are_respected():
    inputs = _inputs()
    rows = _rows(_plan(inputs, minimum_cash=10.0, debt_share=0.25))
    for row in rows:
        if row["funding_gap"] > 0:
            assert row["debt_issued"] == pytest.approx(0.25 * row["funding_gap"])
            # the rest, net of fees, comes from the automatic offering
            assert row["equity_raised"] - row["issue_costs"] == pytest.approx(
                0.75 * row["funding_gap"]
            )
    capped = _rows(_plan(inputs, minimum_cash=10.0, debt_share=1.0, debt_cap=20.0))
    assert max(r["debt"] for r in capped) == pytest.approx(20.0)
    assert sum(r["debt_issued"] for r in capped) == pytest.approx(20.0 - inputs.debt)
    # once the cap binds the offering covers what debt cannot
    assert sum(r["equity_raised"] for r in capped) > 0
    # opening debt above the cap: nothing more is borrowed
    above = _rows(_plan(_inputs(debt=50.0), minimum_cash=10.0, debt_share=1.0, debt_cap=20.0))
    assert all(r["debt_issued"] == 0.0 for r in above)


def test_manual_only_reports_the_unfunded_gap():
    inputs = _inputs()
    result = _plan(inputs, minimum_cash=10.0, debt_share=0.5, auto_fund=False)
    frame = result.frame
    assert (frame["debt_issued"] == 0).all() and (frame["equity_raised"] == 0).all()
    assert (frame["shares"] == inputs.shares).all()
    below = frame.filter(pl.col("cash") < 10.0)
    assert not below.is_empty()
    assert below["unfunded"].to_list() == pytest.approx((10.0 - below["cash"]).to_list())
    assert frame["cash"].min() < 0  # cash is allowed to fall
    s = result.summary
    assert s.unfunded_years == tuple(below["calendar_year"].to_list())
    assert s.largest_unfunded == pytest.approx(below["unfunded"].max())
    assert s.first_shortfall_year == below["calendar_year"][0]
    # cash is lowest in model year 7, calendar 2033, after any funding
    assert s.lowest_cash == frame["cash"].min() == pytest.approx(-547.3425, abs=1e-4)
    assert s.lowest_cash_year == 2033
    # a hand-set offering still happens, and narrows the gap that year by its proceeds
    helped = _plan(inputs, minimum_cash=10.0, auto_fund=False, offerings=(fd.Offering(2027, 50.0),))
    assert helped.frame["equity_raised"][0] == 50.0
    assert helped.frame["unfunded"][0] == pytest.approx(max(frame["unfunded"][0] - 50.0, 0.0))


def test_negative_cash_earns_and_costs_nothing():
    # with funding off cash falls below zero after year 1; a negative balance is a gap left
    # unfunded, so it earns no interest at the cash yield (and is not charged any)
    inputs = _inputs()
    rows = _rows(_plan(inputs, cash_yield=0.05, auto_fund=False))
    previous, negative = inputs.cash, 0
    for row in rows:
        if previous < 0:
            negative += 1
            assert row["interest_income"] == 0.0
        else:
            assert row["interest_income"] == pytest.approx(0.05 * previous * 0.75)
        assert row["interest_expense"] == pytest.approx(0.0)
        previous = row["cash"]
    assert negative == 9 and rows[0]["interest_income"] == pytest.approx(1.5)


def test_borrowing_does_not_need_positive_equity():
    # equity is never positive, so no offering at the model's value can be priced, but the
    # debt share of each gap is still borrowed; the rest is reported, not made
    inputs = _inputs(operating_margin=-0.9, target_margin=-0.2, cash=1.0, debt=0.0)
    result = _plan(inputs, minimum_cash=5.0, debt_share=0.5)
    first = result.frame.row(0, named=True)
    assert first["equity_before_issue"] < 0
    assert first["debt_issued"] == pytest.approx(0.5 * first["funding_gap"])
    assert first["unpriced"] == pytest.approx(0.5 * first["funding_gap"])
    assert first["unfunded"] == pytest.approx(0.5 * first["funding_gap"])
    assert result.summary.debt_issued > 0 and result.summary.equity_raised == 0.0
    assert (result.frame["debt_issued"] > 0).all()


def test_unpriced_is_the_largest_year_not_a_sum_of_carried_gaps():
    # a firm whose equity is never positive: each year's automatic remainder cannot be
    # priced, stays unfunded and is in the next year's remainder again
    inputs = _inputs(operating_margin=-0.9, target_margin=-0.2, cash=1.0, debt=0.0)
    result = _plan(inputs, minimum_cash=5.0)
    frame = result.frame
    assert (frame["equity_before_issue"] <= 0).all()
    unpriced = frame["unpriced"].to_list()
    assert unpriced == pytest.approx(frame["unfunded"].to_list(), rel=1e-12)
    assert all(b > a for a, b in zip(unpriced, unpriced[1:], strict=False))
    s = result.summary
    # the unfunded need is the largest level, 4,379.6, where a sum would say 20,568.3
    assert s.unpriced == max(unpriced) == s.largest_unfunded
    assert s.unpriced == pytest.approx(4379.6, abs=0.05)
    assert sum(unpriced) == pytest.approx(20568.3, abs=0.05)
    assert s.unpriced_years == tuple(range(2027, 2037)) == s.unfunded_years
    assert s.shares_at_horizon == inputs.shares and s.equity_raised == 0.0


# ---------------------------------------------------------------- pricing


def _one_offering(offering: fd.Offering, *, issue_cost: float = 0.0, **overrides):
    """A rich firm (no automatic funding) with one hand-set offering in 2028."""
    inputs = _inputs(cash=1_000.0, **overrides)
    plain = _plan(inputs)
    result = _plan(inputs, issue_cost=issue_cost, offerings=(offering,))
    return plain, result, result.frame.row(1, named=True)


def test_issuance_at_fair_value_leaves_value_per_share_unchanged():
    plain, result, row = _one_offering(fd.Offering(2028, 300.0))
    assert row["new_shares"] == pytest.approx(300.0 / row["fair_value_per_share"])
    assert row["issue_price"] == pytest.approx(row["fair_value_per_share"])
    assert row["value_per_share"] == pytest.approx(row["fair_value_per_share"], rel=1e-12)
    s = result.summary
    assert s.value_per_share_after_terms == pytest.approx(s.value_per_share_today, rel=1e-12)
    assert s.value_transferred == pytest.approx(0.0, abs=1e-9)
    assert s.ownership_retained < 1.0  # ownership moves, value per share does not
    # before the offering nothing differs from the plan without it
    assert result.frame.row(0, named=True) == plain.frame.row(0, named=True)


def test_discount_transfers_value_by_the_share_ratio():
    amount, discount = 300.0, 0.2
    plain, result, row = _one_offering(fd.Offering(2028, amount, discount=discount))
    before_shares = 10.0
    equity = row["equity_before_issue"]
    fair = row["fair_value_per_share"]
    assert fair == pytest.approx(equity / before_shares)
    # v / f = (E + R) / (E + R / (1 - d))
    ratio = (equity + amount) / (equity + amount / (1 - discount))
    assert row["value_per_share"] == pytest.approx(fair * ratio, rel=1e-12)
    # what new holders gain is what existing holders lose
    gain = row["new_shares"] * row["value_per_share"] - amount
    assert gain > 0
    assert result.summary.value_transferred == pytest.approx(gain, rel=1e-12)
    assert before_shares * (fair - row["value_per_share"]) == pytest.approx(gain, rel=1e-9)
    # today's value restated: the same ratio, applied to today's value per share
    s = result.summary
    assert s.value_per_share_after_terms == pytest.approx(s.value_per_share_today * ratio, rel=1e-12)
    # what today's holders lose, in today's dollars: a second measure, not the transfer
    cost = before_shares * s.value_per_share_today * (1 - ratio)
    assert s.cost_to_holders_today == pytest.approx(cost, rel=1e-9)
    assert 0 < s.cost_to_holders_today < s.value_transferred
    # the plan without the offering is untouched by it
    assert plain.summary.value_per_share_after_terms == plain.summary.value_per_share_today
    assert plain.summary.cost_to_holders_today == 0.0


def test_fixed_price_below_fair_value_dilutes_and_above_accretes():
    _, _, row = _one_offering(fd.Offering(2028, 300.0))
    fair = row["fair_value_per_share"]
    low = _one_offering(fd.Offering(2028, 300.0, "fixed", price=0.5 * fair))[1].summary
    high = _one_offering(fd.Offering(2028, 300.0, "fixed", price=2.0 * fair))[1].summary
    assert low.value_per_share_after_terms < low.value_per_share_today
    assert low.value_transferred > 0
    assert high.value_per_share_after_terms > high.value_per_share_today
    assert high.value_transferred < 0


def test_issue_costs_reduce_value_per_share():
    _, result, row = _one_offering(fd.Offering(2028, 300.0), issue_cost=0.05)
    assert row["issue_costs"] == pytest.approx(15.0)
    assert row["value_per_share"] < row["fair_value_per_share"]
    s = result.summary
    assert s.value_per_share_after_terms < s.value_per_share_today
    # at fair value the fee is shared pro rata: new holders lose their share of it too
    assert s.value_transferred < 0
    assert s.issue_costs == pytest.approx(15.0)
    equity = row["equity_before_issue"]
    existing = 10.0 * (row["fair_value_per_share"] - row["value_per_share"])
    assert existing == pytest.approx(15.0 * equity / (equity + 300.0), rel=1e-9)
    assert -s.value_transferred == pytest.approx(15.0 * 300.0 / (equity + 300.0), rel=1e-9)
    assert s.cost_to_holders_today > 0


def test_fixed_price_offering_pays_the_fee():
    plain, result, row = _one_offering(fd.Offering(2028, 300.0, "fixed", price=50.0), issue_cost=0.05)
    assert row["equity_raised"] == 300.0 and row["new_shares"] == pytest.approx(6.0)
    assert row["issue_costs"] == pytest.approx(15.0)
    assert row["issue_price"] == pytest.approx(50.0)
    assert row["cash"] - plain.frame["cash"][1] == pytest.approx(285.0)
    assert result.summary.issue_costs == pytest.approx(15.0)


def test_offering_on_thin_equity_is_made_and_flagged():
    # a hand-set offering more than ten times equity before it
    _, result, row = _one_offering(fd.Offering(2028, 30_000.0))
    equity = row["equity_before_issue"]
    assert 0 < equity < fd.THIN_EQUITY * 30_000.0
    assert row["new_shares"] == pytest.approx(30_000.0 / row["fair_value_per_share"])
    assert result.summary.thin_equity_years == (2028,)
    assert _one_offering(fd.Offering(2028, 300.0))[1].summary.thin_equity_years == ()
    # an automatic offering: equity of 20 before a gap of 470 in 2027
    zero = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.0,
        high_growth=0.0,
        target_margin=0.0,
        cost_of_capital=0.10,
        terminal_growth=0.0,
        cash=30.0,
        debt=10.0,
        shares=10.0,
    )
    auto = _plan(zero, minimum_cash=500.0)
    first = auto.frame.row(0, named=True)
    assert first["equity_before_issue"] == 20.0 and first["equity_raised"] == pytest.approx(470.0)
    assert first["new_shares"] == pytest.approx(235.0)
    assert auto.summary.thin_equity_years == (2027,)
    assert _plan(zero, minimum_cash=100.0).summary.thin_equity_years == ()


def test_non_positive_equity_cannot_price_an_offering():
    # a firm whose operating value is deeply negative: equity is never positive
    inputs = _inputs(operating_margin=-0.9, target_margin=-0.2, cash=1.0, debt=0.0)
    assert im.value(inputs).equity_value < 0
    model = fd.Offering(2027, 30.0)
    result = _plan(inputs, minimum_cash=5.0, offerings=(model,))
    first = result.frame.row(0, named=True)
    assert first["equity_before_issue"] <= 0
    assert first["new_shares"] == 0.0 and first["equity_raised"] == 0.0
    assert first["issue_price"] is None
    # the hand-set offering and the automatic one are both reported, not made
    assert first["unpriced"] == pytest.approx(30.0 + first["funding_gap"])
    assert first["unfunded"] == pytest.approx(first["funding_gap"])
    s = result.summary
    assert s.unpriced >= 30.0 and s.shares_at_horizon == inputs.shares
    assert all(math.isfinite(v) for v in result.frame["value_per_share"].to_list())
    # a fixed price is a price: that offering is made, and no restated value is given
    fixed = _plan(inputs, offerings=(fd.Offering(2027, 30.0, "fixed", price=1.0),)).summary
    assert fixed.shares_at_horizon == pytest.approx(inputs.shares + 30.0)
    assert fixed.value_per_share_after_terms is None


def _negative_today(offering: fd.Offering, **settings) -> fd.FundingResult:
    """Opening equity of -10 that turns positive by year 2: debt of 160 costs 3.75% after
    tax while the operating value of 150 rolls at 10% and pays its free cash flow as cash."""
    inputs = im.DcfInputs(
        revenue=100.0,
        operating_margin=0.2,
        high_growth=0.0,
        target_margin=0.2,
        cost_of_capital=0.1,
        terminal_growth=0.0,
        debt=160.0,
        shares=10.0,
        tax_rate=0.25,
    )
    funding = fd.FundingInputs(cost_of_debt=0.05, auto_fund=False, offerings=(offering,), **settings)
    return fd.funding_plan(inputs, funding, base_year=0)


def test_a_discount_on_a_negative_value_today_is_not_restated_as_a_gain():
    """today's value per share is -1.00 and equity before the
    offering in year 2 is +8. A 50% discount moves value from today's holders to new ones,
    but today's value times the reference shares over the actual (35 / 60) is -0.58, above
    -1.00, which read as a gain of 4.17 to today's holders. Neither figure is given."""
    result = _negative_today(fd.Offering(2, 20.0, discount=0.5))
    s, row = result.summary, result.frame.row(1, named=True)
    assert s.opening_equity == pytest.approx(-10.0) and s.value_per_share_today < 0
    assert row["equity_before_issue"] == pytest.approx(8.0)
    assert row["fair_value_per_share"] == pytest.approx(0.8)
    # the offering itself dilutes: value per share falls from 0.80 to 0.47 at the date
    assert row["value_per_share"] == pytest.approx(28.0 / 60.0)
    assert s.value_transferred == pytest.approx(10.0 / 3.0)
    assert s.value_per_share_after_terms is None
    assert s.cost_to_holders_today is None
    # a fee at fair value moves value too, and is not restated either
    fee = _negative_today(fd.Offering(2, 20.0), issue_cost=0.05).summary
    assert fee.value_per_share_after_terms is None and fee.cost_to_holders_today is None
    # so is a fixed price away from fair value, though equity before it is positive
    fixed = _negative_today(fd.Offering(2, 20.0, "fixed", price=0.4)).summary
    assert fixed.value_per_share_after_terms is None and fixed.cost_to_holders_today is None


def test_fair_value_on_a_negative_value_today_costs_nothing():
    """The same plan with no discount and no fee: new holders pay what their shares are
    worth, so the value after the terms is today's and today's holders lose nothing."""
    result = _negative_today(fd.Offering(2, 20.0))
    s, row = result.summary, result.frame.row(1, named=True)
    assert row["new_shares"] == pytest.approx(25.0)
    assert row["value_per_share"] == pytest.approx(row["fair_value_per_share"], rel=1e-12)
    assert s.value_per_share_after_terms == s.value_per_share_today < 0
    assert s.cost_to_holders_today == 0.0
    assert s.value_transferred == pytest.approx(0.0, abs=1e-12)


def test_no_offering_on_a_negative_value_today_keeps_today():
    # automatic offerings are left unpriced at negative equity, so none is made
    s = _plan(_inputs(cash=0.0, debt=1e4), minimum_cash=5.0).summary
    assert s.value_per_share_today < 0 and s.unpriced > 0 and s.equity_raised == 0.0
    assert s.value_per_share_after_terms == s.value_per_share_today
    assert s.cost_to_holders_today == 0.0


def test_offerings_in_one_year_are_priced_in_order():
    # a discounted offering then one at fair value: the second prices after the first
    inputs = _inputs(cash=1_000.0)
    result = _plan(
        inputs, offerings=(fd.Offering(2028, 200.0, discount=0.3), fd.Offering(2028, 100.0))
    )
    row = result.frame.row(1, named=True)
    equity, shares = row["equity_before_issue"], 10.0
    first_new = 200.0 / (equity / shares * 0.7)
    equity, shares = equity + 200.0, shares + first_new
    second_new = 100.0 / (equity / shares)
    assert row["new_shares"] == pytest.approx(first_new + second_new)
    assert row["issue_price"] == pytest.approx(300.0 / (first_new + second_new))


# ---------------------------------------------------------------- a case by hand


def test_hand_computed_three_year_case():
    """Three years worked by hand: burn, interest, a hand-set offering, debt and automatic
    offerings, with every column checked.

    Revenue 100 grows 50%, then 34% and 18% (the fade to 2% in three steps of -16%); the
    margin moves from -20% to 20% over three years; one dollar of capital per dollar of new
    revenue; tax 25% after a loss carryforward; a flat 10% cost of capital; no failure.
    """
    inputs = im.DcfInputs(
        revenue=100.0,
        operating_margin=-0.20,
        high_growth=0.50,
        high_years=1,
        horizon=3,
        target_margin=0.20,
        margin_years=3,
        sales_to_capital=1.0,
        tax_rate=0.25,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.10,
        terminal_growth=0.02,
        cash=10.0,
        debt=0.0,
        shares=10.0,
    )
    # free cash flow: EBIT -10, 13.4 and 47.436; the year-1 loss shields year 2
    fcff = [-10.0 - 50.0, (13.4 - 0.25 * 3.4) - 51.0, 47.436 * 0.75 - 36.18]
    assert fcff == pytest.approx([-60.0, -38.45, -0.603])
    assert im.project(inputs).get_column("fcff").to_list() == pytest.approx(fcff)
    # terminal value: year-4 NOPAT 237.18 x 1.02 x 20% x 75%, reinvesting 2% / 10% of it
    tv = 237.18 * 1.02 * 0.20 * 0.75 * 0.8 / 0.08
    v0 = -60.0 / 1.1 - 38.45 / 1.21 - 0.603 / 1.331 + tv / 1.331
    assert im.value(inputs).operating_value == pytest.approx(v0)

    settings = fd.FundingInputs(
        minimum_cash=5.0,
        cash_yield=0.04,
        cost_of_debt=0.08,
        debt_share=0.5,
        auto_discount=0.10,
        issue_cost=0.02,
        offerings=(fd.Offering(2028, 20.0, discount=0.05, label="hand"),),
    )
    result = fd.funding_plan(inputs, settings, base_year=2026, price=4.0)
    rows = _rows(result)

    # year 1 (2027): cash 10 - 60 + 0.3 of after-tax interest = -49.7, 54.7 below the
    # minimum; half is borrowed, half raised at 90% of fair value, grossed up for 2% fees
    v1 = v0 * 1.1 + 60.0
    e1 = v1 - 49.7
    f1 = e1 / 10
    gross1 = 27.35 / 0.98
    new1 = gross1 / (0.9 * f1)
    s1 = 10 + new1
    ref1 = 10 + 27.35 / f1
    want1 = {
        "year": 1,
        "calendar_year": 2027,
        "fcff": -60.0,
        "interest_income": 0.3,
        "interest_expense": 0.0,
        "funding_gap": 54.7,
        "debt_issued": 27.35,
        "equity_raised": gross1,
        "issue_costs": gross1 - 27.35,
        "cash": 5.0,
        "debt": 27.35,
        "unfunded": 0.0,
        "unpriced": 0.0,
        "operating_value": v1,
        "equity_before_issue": e1,
        "fair_value_per_share": f1,
        "issue_price": 0.9 * f1,
        "new_shares": new1,
        "shares": s1,
        "value_per_share": (e1 + 27.35) / s1,
        "ownership_retained": 10 / s1,
    }

    # year 2 (2028): interest 0.04 x 5 x 0.75 = 0.15 on cash and 0.08 x 27.35 x 0.75 =
    # 1.641 on debt; cash 5 - 38.45 + 0.15 - 1.641 = -34.941. The hand-set offering of 20
    # at 95% of fair value nets 19.6; the remaining 20.341 is half debt, half offering.
    v2 = v1 * 1.1 + 38.45
    e2 = v2 - 34.941 - 27.35
    f2 = e2 / s1
    new2a = 20.0 / (0.95 * f2)
    e2a, s2a = e2 + 19.6, s1 + new2a
    ref2 = ref1 + 19.6 / (e2 / ref1)
    gross2b = 10.1705 / 0.98
    new2b = gross2b / (0.9 * e2a / s2a)
    ref2 += 10.1705 / (e2a / ref2)
    s2 = s2a + new2b
    want2 = {
        "year": 2,
        "calendar_year": 2028,
        "fcff": -38.45,
        "interest_income": 0.15,
        "interest_expense": 1.641,
        "funding_gap": 39.941,
        "debt_issued": 10.1705,
        "equity_raised": 20.0 + gross2b,
        "issue_costs": 0.4 + gross2b - 10.1705,
        "cash": 5.0,
        "debt": 37.5205,
        "unfunded": 0.0,
        "unpriced": 0.0,
        "operating_value": v2,
        "equity_before_issue": e2,
        "fair_value_per_share": f2,
        "issue_price": (20.0 + gross2b) / (new2a + new2b),
        "new_shares": new2a + new2b,
        "shares": s2,
        "value_per_share": (e2a + 10.1705) / s2,
        "ownership_retained": 10 / s2,
    }

    # year 3 (2029): interest 0.15 on cash and 0.08 x 37.5205 x 0.75 = 2.25123 on debt;
    # cash 5 - 0.603 + 0.15 - 2.25123 = 2.29577, 2.70423 short
    v3 = v2 * 1.1 + 0.603
    e3 = v3 + 2.29577 - 37.5205
    f3 = e3 / s2
    gross3 = 1.352115 / 0.98
    new3 = gross3 / (0.9 * f3)
    ref3 = ref2 + 1.352115 / (e3 / ref2)
    s3 = s2 + new3
    want3 = {
        "year": 3,
        "calendar_year": 2029,
        "fcff": -0.603,
        "interest_income": 0.15,
        "interest_expense": 2.25123,
        "funding_gap": 2.70423,
        "debt_issued": 1.352115,
        "equity_raised": gross3,
        "issue_costs": gross3 - 1.352115,
        "cash": 5.0,
        "debt": 38.872615,
        "unfunded": 0.0,
        "unpriced": 0.0,
        "operating_value": v3,
        "equity_before_issue": e3,
        "fair_value_per_share": f3,
        "issue_price": 0.9 * f3,
        "new_shares": new3,
        "shares": s3,
        "value_per_share": (e3 + 1.352115) / s3,
        "ownership_retained": 10 / s3,
    }
    for got, want in zip(rows, (want1, want2, want3), strict=True):
        assert set(got) == set(fd.FUNDING_SCHEMA)
        for column, value in want.items():
            assert got[column] == pytest.approx(value, rel=1e-10, abs=1e-10), (
                got["year"],
                column,
            )
    # at the horizon operating value is the terminal value
    assert v3 == pytest.approx(tv, rel=1e-12)

    s = result.summary
    today = im.value(inputs).equity_value / 10
    assert s.value_per_share_today == pytest.approx(today)
    assert s.value_per_share_after_terms == pytest.approx(today * ref3 / s3, rel=1e-10)
    assert s.equity_raised == pytest.approx(gross1 + 20.0 + gross2b + gross3)
    assert s.debt_issued == pytest.approx(27.35 + 10.1705 + 1.352115)
    assert s.shares_at_horizon == pytest.approx(s3)
    assert s.ownership_retained == pytest.approx(10 / s3)
    assert s.first_shortfall_year == 2027
    assert s.horizon_value_per_share == pytest.approx(want3["value_per_share"])
    assert s.return_from_price == pytest.approx((want3["value_per_share"] / 4.0) ** (1 / 3) - 1)
    transferred = (
        new1 * want1["value_per_share"]
        - gross1
        + new2a * (e2a / s2a)
        - 20.0
        + new2b * want2["value_per_share"]
        - gross2b
        + new3 * want3["value_per_share"]
        - gross3
    )
    assert s.value_transferred == pytest.approx(transferred, rel=1e-10)
    assert s.cost_to_holders_today == pytest.approx(10 * (today - today * ref3 / s3), rel=1e-10)
    assert s.unpriced == 0.0 and s.unpriced_years == () and s.thin_equity_years == ()
    assert (s.lowest_cash, s.lowest_cash_year) == (pytest.approx(5.0), 2027)


# ---------------------------------------------------------------- validation


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"year": 2028.0, "amount": 1.0}, "whole number"),
        ({"year": True, "amount": 1.0}, "whole number"),
        ({"year": 2028, "amount": 0.0}, "positive number of dollars"),
        ({"year": 2028, "amount": math.inf}, "positive number of dollars"),
        ({"year": 2028, "amount": "5"}, "positive number of dollars"),
        ({"year": 2028, "amount": 1.0, "basis": "market"}, "basis"),
        ({"year": 2028, "amount": 1.0, "discount": 1.0}, "discount"),
        ({"year": 2028, "amount": 1.0, "discount": -0.1}, "discount"),
        ({"year": 2028, "amount": 1.0, "basis": "fixed"}, "needs a price"),
        ({"year": 2028, "amount": 1.0, "basis": "fixed", "price": 0.0}, "price"),
        (
            {"year": 2028, "amount": 1.0, "basis": "fixed", "price": 5.0, "discount": 0.1},
            "no discount",
        ),
        ({"year": 2028, "amount": 1.0, "price": 5.0}, "fixed"),
        ({"year": 2028, "amount": 1.0, "label": 3}, "label"),
    ],
)
def test_offering_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        fd.Offering(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"minimum_cash": -1.0}, "minimum_cash"),
        ({"minimum_cash": math.nan}, "minimum_cash"),
        ({"cash_yield": 1.0}, "cash_yield"),
        ({"cost_of_debt": -0.01}, "cost_of_debt"),
        ({"debt_share": 1.5}, "debt_share"),
        ({"debt_share": True}, "debt_share"),
        ({"debt_cap": -5.0}, "debt_cap"),
        ({"auto_fund": 1}, "auto_fund"),
        ({"auto_discount": 1.0}, "auto_discount"),
        ({"issue_cost": 1.0}, "issue_cost"),
        ({"offerings": "none"}, "offerings"),
        ({"offerings": ({"year": 2028},)}, "offerings"),
    ],
)
def test_funding_inputs_validation(kwargs, message):
    with pytest.raises(ValueError, match=message):
        fd.FundingInputs(**kwargs)


def test_defaults_and_inputs_hashable():
    settings = fd.FundingInputs(offerings=[fd.Offering(2028, 5)])
    assert isinstance(settings.offerings, tuple) and settings.offerings[0].amount == 5.0
    assert hash(settings) == hash(fd.FundingInputs(offerings=(fd.Offering(2028, 5.0),)))
    default = fd.FundingInputs()
    assert (default.minimum_cash, default.debt_share, default.auto_discount) == (0.0, 0.0, 0.0)
    assert default.issue_cost == 0.0 and default.debt_cap is None and default.offerings == ()
    assert (default.cash_yield, default.cost_of_debt) == (0.0, 0.0)


def test_borrows_free_flags_debt_at_no_cost():
    assert fd.FundingInputs(debt_share=0.5).borrows_free
    assert not fd.FundingInputs(debt_share=0.5, cost_of_debt=0.06).borrows_free
    assert not fd.FundingInputs().borrows_free
    # a cap of zero leaves nothing to borrow
    assert not fd.FundingInputs(debt_share=0.5, debt_cap=0.0).borrows_free
    assert fd.FundingInputs(debt_share=0.5, debt_cap=1.0).borrows_free


def test_funding_plan_needs_shares_and_years_inside_the_projection():
    with pytest.raises(ValueError, match="share count"):
        fd.funding_plan(replace(_inputs(), shares=None), fd.FundingInputs())
    for year in (2026, 2037):
        with pytest.raises(ValueError, match="outside the projection"):
            _plan(offerings=(fd.Offering(year, 1.0),))
    with pytest.raises(ValueError, match="price"):
        fd.funding_plan(_inputs(), fd.FundingInputs(), price=0.0)
    # base year 0 makes the years model years
    model_years = fd.funding_plan(
        _inputs(cash=1_000.0), fd.FundingInputs(offerings=(fd.Offering(2, 1.0),))
    )
    assert model_years.frame["calendar_year"].to_list() == list(range(1, 11))
    assert model_years.frame["equity_raised"][1] == 1.0
