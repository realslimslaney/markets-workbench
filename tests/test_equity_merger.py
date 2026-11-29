"""Tests for the all-stock merger arithmetic (markets_workbench.equity.merger).

The base case is worked by hand: an acquirer at $100 with 10 shares buys a target at $50
with 4 shares at a 20% premium and no synergies.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

from markets_workbench.equity import merger as m

BASE = m.AllStockInputs(
    acquirer_price=100.0, acquirer_shares=10.0, target_price=50.0, target_shares=4.0, premium=0.2
)


def test_hand_worked_case():
    out = m.all_stock_merger(BASE)
    # offer 50 x 1.2 = 60; ratio 60 / 100 = 0.6; new shares 0.6 x 4 = 2.4
    assert out.offer_price == pytest.approx(60.0, abs=1e-6)
    assert out.exchange_ratio == pytest.approx(0.6, abs=1e-6)
    assert out.new_shares == pytest.approx(2.4, abs=1e-6)
    # target ownership 2.4 / 12.4 = 19.35%
    assert out.target_ownership == pytest.approx(2.4 / 12.4, abs=1e-6)
    assert out.target_ownership == pytest.approx(0.193548, abs=1e-6)
    # combined 100 x 10 + 50 x 4 = 1,200; post 1,200 / 12.4 = 96.774
    assert out.combined_equity == pytest.approx(1200.0, abs=1e-6)
    assert out.acquirer_value_per_share_post == pytest.approx(96.774194, abs=1e-6)
    # value transfer 0.2 x 50 x 4 = 40; repricing 96.774 / 100 - 1 = -3.226%
    assert out.value_transfer == pytest.approx(40.0, abs=1e-6)
    assert out.acquirer_repricing == pytest.approx(-0.032258, abs=1e-6)


def test_synergies_equal_to_the_value_transfer_leave_the_acquirer_whole():
    out = m.all_stock_merger(replace(BASE, synergies=40.0))
    assert out.acquirer_value_per_share_post == pytest.approx(100.0)
    assert out.acquirer_repricing == pytest.approx(0.0, abs=1e-12)
    no_premium = m.all_stock_merger(replace(BASE, premium=0.0))
    assert no_premium.acquirer_repricing == pytest.approx(0.0, abs=1e-12)
    assert no_premium.value_transfer == 0.0


def test_grid_shape_order_and_monotonic_repricing():
    premiums, synergies = [0.1, 0.2, 0.3], [0.0, 20.0]
    grid = m.merger_grid(BASE, premiums=premiums, synergies=synergies)
    assert grid.shape == (6, len(m.GRID_COLUMNS))
    assert grid.columns == list(m.GRID_COLUMNS)
    assert grid.get_column("premium").to_list() == [0.1, 0.1, 0.2, 0.2, 0.3, 0.3]
    assert grid.get_column("synergies").to_list() == synergies * 3
    for synergy in synergies:
        repricing = grid.filter(grid["synergies"] == synergy).get_column("acquirer_repricing")
        assert all(d < 0 for d in repricing.diff().drop_nulls())  # a higher premium costs more
    for premium in premiums:
        rows = grid.filter(grid["premium"] == premium).get_column("acquirer_repricing")
        assert rows[1] > rows[0]  # synergies lift the acquirer's value per share
    row = grid.row(2, named=True)  # 20% premium, no synergies: the hand-worked case
    assert row["acquirer_value_per_share_post"] == pytest.approx(1200 / 12.4)


def test_probability_weighting_endpoints():
    assert m.probability_weighted(110.0, 96.0, 0.0) == 110.0
    assert m.probability_weighted(110.0, 96.0, 1.0) == 96.0
    assert m.probability_weighted(110.0, 96.0, 0.5) == pytest.approx(103.0)
    assert m.probability_weighted(110.0, 96.0, 0.25) == pytest.approx(0.75 * 110 + 0.25 * 96)


def test_weighted_outcomes_frame():
    frame = m.weighted_outcomes(
        replace(BASE, premium=0.0),
        standalone_per_share=110.0,
        premiums=[0.2, 0.3],
        probabilities=[0.0, 0.5, 1.0],
    )
    assert frame.columns == list(m.WEIGHTED_COLUMNS)
    assert frame.height == 6
    assert frame.get_column("probability").to_list() == [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]
    assert frame.get_column("synergies").to_list() == [0.0] * 6
    first = frame.row(0, named=True)
    assert first["weighted_per_share"] == 110.0 and first["upside_vs_price"] == pytest.approx(0.1)
    certain = frame.row(4, named=True)  # p = 1 at a 20% premium: the hand-worked value
    assert certain["pro_forma_per_share"] == pytest.approx(1200 / 12.4)
    assert certain["weighted_per_share"] == pytest.approx(1200 / 12.4)
    half = frame.row(3, named=True)  # p = 0.5 at 30%: offer 65, 2.6 new shares
    assert half["weighted_per_share"] == pytest.approx(0.5 * 110 + 0.5 * 1200 / 12.6)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"acquirer_price": 0.0}, "acquirer_price must be positive"),
        ({"acquirer_shares": -1.0}, "acquirer_shares must be positive"),
        ({"target_price": -5.0}, "target_price must be positive"),
        ({"target_shares": 0.0}, "target_shares must be positive"),
        ({"premium": -1.5}, "premium must be at least -1"),
        ({"synergies": math.nan}, "synergies must be finite"),
        ({"target_price": math.inf}, "target_price must be finite"),
        ({"premium": "0.2"}, "premium must be a number"),
    ],
)
def test_input_validation(changes, message):
    with pytest.raises(ValueError, match=message):
        replace(BASE, **changes)


def test_other_validation():
    assert m.all_stock_merger(replace(BASE, premium=-1.0)).new_shares == 0.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        m.probability_weighted(100.0, 90.0, 1.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        m.probability_weighted(100.0, 90.0, -0.1)
    with pytest.raises(ValueError, match="standalone_per_share must be finite"):
        m.probability_weighted(math.nan, 90.0, 0.5)
    with pytest.raises(ValueError, match="premiums must be a non-empty"):
        m.merger_grid(BASE, premiums=[], synergies=[0.0])
    with pytest.raises(ValueError, match=r"synergies\[1\] must be finite"):
        m.merger_grid(BASE, premiums=[0.2], synergies=[0.0, math.inf])
    with pytest.raises(ValueError, match="premium must be at least -1"):
        m.merger_grid(BASE, premiums=[-2.0], synergies=[0.0])
    with pytest.raises(ValueError, match="between 0 and 1"):
        m.weighted_outcomes(BASE, standalone_per_share=100.0, premiums=[0.2], probabilities=[2.0])
