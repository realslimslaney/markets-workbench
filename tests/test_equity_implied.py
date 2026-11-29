"""Tests for the reverse DCF (markets_workbench.equity.implied)."""

from __future__ import annotations

import math
from dataclasses import replace

import polars as pl
import pytest

from markets_workbench.equity import implied as im


def _base(**overrides) -> im.DcfInputs:
    base = dict(
        revenue=100.0,
        operating_margin=0.10,
        high_growth=0.20,
        target_margin=0.25,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.09,
        terminal_growth=0.03,
        sales_to_capital=2.0,
        tax_rate=0.25,
        cash=10.0,
        debt=5.0,
        shares=10.0,
    )
    base.update(overrides)
    # margins must converge by the horizon; short horizons in tests converge at the end
    base.setdefault("margin_years", base.get("horizon", 10))
    return im.DcfInputs(**base)


#: A stressed case for the characterization tests: a loss-making start with an opening loss
#: balance, a failure haircut above a liquidation floor, and a shock from year 4.
_STRESSED = dict(
    operating_margin=-0.30,
    nol=20.0,
    failure_probability=0.15,
    failure_recovery=0.4,
    liquidation_value=5.0,
    shock_year=4,
    shock_growth_delta=-0.05,
    shock_margin_delta=-0.03,
    shock_cost_of_capital_delta=0.01,
)


def _old_project(inputs: im.DcfInputs) -> pl.DataFrame:
    """``implied.project`` as it stood before the commitments schedule entered the engine.

    Kept verbatim so the characterization tests can prove the new inputs, when off, leave
    every number of the projection unchanged.
    """
    growth = im.growth_path(inputs)
    margins = im.margin_path(inputs)
    cocs = im.cost_of_capital_path(inputs)
    revenue = inputs.revenue
    nol = float(inputs.nol)
    discount = 1.0
    rows = []
    for t in range(1, inputs.horizon + 1):
        prior = revenue
        revenue = prior * (1 + growth[t - 1])
        ebit = revenue * margins[t - 1]
        if ebit <= 0:
            nol_used, tax = 0.0, 0.0
            nol += -ebit
        else:
            nol_used = min(nol, ebit)
            nol -= nol_used
            tax = (ebit - nol_used) * inputs.tax_rate
        nopat = ebit - tax
        reinvestment = (revenue - prior) / inputs.sales_to_capital
        fcff = nopat - reinvestment
        discount /= 1 + cocs[t - 1]
        rows.append(
            {
                "year": t,
                "growth": growth[t - 1],
                "revenue": revenue,
                "margin": margins[t - 1],
                "ebit": ebit,
                "nol_used": nol_used,
                "tax": tax,
                "nopat": nopat,
                "nol_balance": nol,
                "reinvestment": reinvestment,
                "fcff": fcff,
                "cost_of_capital": cocs[t - 1],
                "discount_factor": discount,
                "pv_fcff": fcff * discount,
            }
        )
    return pl.DataFrame(rows)


class TestCharacterization:
    """Today's numbers, pinned before the commitments schedule entered the engine.

    Nothing added since may move them while the new inputs
    (compute ratio, schedule, conditional weight) are left at their defaults.
    """

    BASE = {
        "pv_fcff": 115.74036410583689,
        "terminal_value": 917.2185833016077,
        "pv_terminal": 363.4377764930605,
        "operating_value": 479.17814059889736,
        "failure_value": 239.58907029944868,
        "failure_adjusted_value": 479.17814059889736,
        "equity_value": 484.17814059889736,
        "per_share": 48.417814059889736,
        "terminal_revenue": 427.4416698881279,
        "revenue_cagr": 0.15634568941978033,
        "terminal_margin": 0.25,
        "unused_nol": 0.0,
    }
    STRESSED = {
        "pv_fcff": -91.67474928542887,
        "terminal_value": 530.236789243074,
        "pv_terminal": 197.15491278876314,
        "operating_value": 105.48016350333427,
        "failure_value": 42.19206540133371,
        "failure_adjusted_value": 95.98694878803418,
        "equity_value": 100.98694878803418,
        "per_share": 10.098694878803418,
        "terminal_revenue": 311.99575713037586,
        "revenue_cagr": 0.12050776063221513,
        "terminal_margin": 0.22000000000000006,
        "unused_nol": 0.0,
    }

    @pytest.mark.parametrize(
        ("inputs", "pinned"),
        [(_base(), BASE), (_base(**_STRESSED), STRESSED)],
        ids=["base", "stressed"],
    )
    def test_value_is_unchanged(self, inputs, pinned):
        got = im.value(inputs).as_dict()
        for key, want in pinned.items():
            assert got[key] == pytest.approx(want, rel=1e-12, abs=1e-12), key

    @pytest.mark.parametrize("overrides", [{}, _STRESSED], ids=["base", "stressed"])
    def test_projection_is_unchanged(self, overrides):
        inputs = _base(**overrides)
        new = im.project(inputs)
        assert new.columns == _old_project(inputs).columns
        assert new.equals(_old_project(inputs))


class TestPaths:
    def test_growth_fades_to_terminal_the_year_after_the_horizon(self):
        inputs = _base(high_growth=0.20, high_years=5, horizon=10, terminal_growth=0.02)
        path = im.growth_path(inputs)
        assert path[:5] == [0.20] * 5
        step = (0.02 - 0.20) / 6
        assert path[5] == pytest.approx(0.20 + step)
        assert path[9] == pytest.approx(0.20 + 5 * step)
        # one more step would land on the terminal rate
        assert path[9] + step == pytest.approx(0.02)

    def test_margin_reaches_target_at_margin_years_then_holds(self):
        inputs = _base(operating_margin=0.10, target_margin=0.30, margin_years=4, horizon=6)
        path = im.margin_path(inputs)
        assert path == pytest.approx([0.15, 0.20, 0.25, 0.30, 0.30, 0.30])

    def test_cost_of_capital_drifts_to_mature_by_the_horizon(self):
        inputs = _base(cost_of_capital=0.12, mature_cost_of_capital=0.08, high_years=2, horizon=6)
        path = im.cost_of_capital_path(inputs)
        assert path == pytest.approx([0.12, 0.12, 0.11, 0.10, 0.09, 0.08])

    def test_cost_of_capital_constant_when_growth_phase_fills_the_horizon(self):
        inputs = _base(cost_of_capital=0.11, mature_cost_of_capital=0.08, high_years=3, horizon=3)
        assert im.cost_of_capital_path(inputs) == [0.11, 0.11, 0.11]


class TestHandComputedCase:
    """Two-year toy case worked by hand (financial-expert review, 2026-10-31)."""

    INPUTS = dict(
        revenue=100.0,
        operating_margin=0.10,
        high_growth=0.20,
        high_years=1,
        horizon=2,
        target_margin=0.20,
        margin_years=2,
        sales_to_capital=2.0,
        tax_rate=0.25,
        nol=0.0,
        cost_of_capital=0.10,
        mature_cost_of_capital=0.10,
        terminal_growth=0.02,
        failure_probability=0.1,
        failure_recovery=0.5,
        cash=10.0,
        debt=5.0,
        shares=10.0,
    )

    def test_projection(self):
        proj = im.project(im.DcfInputs(**self.INPUTS))
        y1, y2 = proj.row(0, named=True), proj.row(1, named=True)
        assert y1["growth"] == pytest.approx(0.20)
        assert y2["growth"] == pytest.approx(0.11)  # step (0.02 - 0.20) / 2
        assert y1["revenue"] == pytest.approx(120.0)
        assert y2["revenue"] == pytest.approx(133.2)
        assert y1["ebit"] == pytest.approx(18.0)  # margin 15%
        assert y2["ebit"] == pytest.approx(26.64)  # margin 20%
        assert y1["tax"] == pytest.approx(4.5)
        assert y2["tax"] == pytest.approx(6.66)
        assert y1["reinvestment"] == pytest.approx(10.0)
        assert y2["reinvestment"] == pytest.approx(6.6)
        assert y1["fcff"] == pytest.approx(3.5)
        assert y2["fcff"] == pytest.approx(13.38)
        assert y1["discount_factor"] == pytest.approx(1 / 1.10)
        assert y2["discount_factor"] == pytest.approx(1 / 1.21)
        assert y1["pv_fcff"] == pytest.approx(3.181818182, abs=1e-9)
        assert y2["pv_fcff"] == pytest.approx(11.057851240, abs=1e-9)

    def test_value(self):
        v = im.value(im.DcfInputs(**self.INPUTS))
        assert v.pv_fcff == pytest.approx(14.239669421, abs=1e-9)
        # FCFF_3 = 133.2 * 1.02 * 0.20 * 0.75 * (1 - 0.02 / 0.10) = 16.30368
        assert v.terminal_value == pytest.approx(203.796, abs=1e-9)
        assert v.pv_terminal == pytest.approx(168.426446281, abs=1e-9)
        assert v.operating_value == pytest.approx(182.666115702, abs=1e-9)
        assert v.failure_adjusted_value == pytest.approx(173.532809917, abs=1e-9)
        assert v.equity_value == pytest.approx(178.532809917, abs=1e-9)
        assert v.per_share == pytest.approx(17.853280992, abs=1e-9)
        assert v.terminal_revenue == pytest.approx(133.2)
        assert v.terminal_margin == pytest.approx(0.20)
        assert v.revenue_cagr == pytest.approx(0.154123044, abs=1e-9)


class TestValidation:
    @pytest.mark.parametrize(
        "overrides",
        [
            {"revenue": 0.0},
            {"high_years": 0},
            {"high_years": 11},
            {"margin_years": 11},
            {"tax_rate": 1.5},
            {"shares": 0.0},
            {"sales_to_capital": 0.0},
            {"failure_probability": 1.5},
            {"failure_recovery": -0.1},
            {"liquidation_value": -1.0},
            {"liquidation_value": math.inf},
            {"nol": -1.0},
            {"nol": math.inf},
            {"mature_cost_of_capital": 0.03, "terminal_growth": 0.03},
            {"terminal_roic": 0.0},
        ],
    )
    def test_rejects_bad_inputs(self, overrides):
        with pytest.raises(ValueError):
            _base(**overrides)

    def test_inputs_from_dict_ignores_annotations(self):
        raw = {
            "revenue": 50.0,
            "operating_margin": 0.1,
            "high_growth": 0.3,
            "target_margin": 0.2,
            "cost_of_capital": 0.09,
            "source_note": "10-Q",
            "as_of": "2026-09-30",
        }
        inputs = im.inputs_from_dict(raw)
        assert inputs.revenue == 50.0
        assert inputs.cost_of_capital == 0.09


class TestProjection:
    def test_nol_shields_tax_until_exhausted(self):
        # margin fixed at 10% so EBIT = 10% of revenue every year; growth zero
        inputs = _base(
            high_growth=0.0,
            terminal_growth=0.0,
            target_margin=0.10,
            nol=15.0,
            mature_cost_of_capital=0.10,
            high_years=3,
            horizon=3,
        )
        proj = im.project(inputs)
        assert proj.get_column("ebit").to_list() == pytest.approx([10.0, 10.0, 10.0])
        assert proj.get_column("nol_used").to_list() == pytest.approx([10.0, 5.0, 0.0])
        assert proj.get_column("tax").to_list() == pytest.approx([0.0, 1.25, 2.5])

    def test_losses_add_to_the_nol_balance(self):
        inputs = _base(
            operating_margin=-0.20,
            target_margin=0.20,
            margin_years=2,
            high_growth=0.0,
            terminal_growth=0.0,
            mature_cost_of_capital=0.10,
            high_years=2,
            horizon=2,
        )
        proj = im.project(inputs)
        # year 1 margin 0, year 2 margin 20%: EBIT 0 then 20; no NOL created from a zero year
        assert proj.get_column("ebit").to_list() == pytest.approx([0.0, 20.0])
        assert proj.get_column("tax").to_list() == pytest.approx([0.0, 5.0])

    def test_reinvestment_is_revenue_change_over_sales_to_capital(self):
        inputs = _base(high_growth=0.5, high_years=1, horizon=1, sales_to_capital=4.0)
        row = im.project(inputs).row(0, named=True)
        assert row["revenue"] == pytest.approx(150.0)
        assert row["reinvestment"] == pytest.approx(50.0 / 4.0)
        assert row["fcff"] == pytest.approx(row["nopat"] - 12.5)

    def test_discount_factors_compound_year_specific_rates(self):
        inputs = _base(cost_of_capital=0.10, mature_cost_of_capital=0.05, high_years=1, horizon=2)
        proj = im.project(inputs)
        assert proj.get_column("cost_of_capital").to_list() == pytest.approx([0.10, 0.05])
        assert proj.get_column("discount_factor").to_list() == pytest.approx(
            [1 / 1.10, 1 / 1.10 / 1.05]
        )


class TestValue:
    def test_terminal_growth_adds_nothing_when_roic_equals_cost_of_capital(self):
        # Damodaran's default: with ROIC = cost of capital the terminal value collapses to
        # NOPAT_{T+1} / r, so the (1 - g/ROIC) reinvestment exactly offsets the (r - g)
        # denominator and growth beyond year 10 adds nothing per dollar of earnings.
        for g in (0.01, 0.04):
            inputs = _base(terminal_growth=g, mature_cost_of_capital=0.09, high_years=10)
            v = im.value(inputs)
            next_nopat = v.terminal_revenue * (1 + g) * v.terminal_margin * (1 - inputs.tax_rate)
            assert v.terminal_value == pytest.approx(next_nopat / 0.09)

    def test_failure_haircut_and_bridge_to_equity(self):
        clean = _base(failure_probability=0.0)
        hit = _base(failure_probability=0.2, failure_recovery=0.5)
        v0, v1 = im.value(clean), im.value(hit)
        assert v1.operating_value == pytest.approx(v0.operating_value)
        assert v1.failure_adjusted_value == pytest.approx(v0.operating_value * 0.9)
        assert v1.equity_value == pytest.approx(v1.failure_adjusted_value + 10.0 - 5.0)
        assert v1.per_share == pytest.approx(v1.equity_value / 10.0)

    def test_per_share_is_none_without_a_share_count(self):
        assert im.value(_base(shares=None)).per_share is None

    def test_unused_nol_is_reported_and_the_terminal_year_taxed_in_full(self):
        # Flat revenue 100 at a 10% margin with an opening NOL of 1,000: EBIT of 10 in
        # each of two years is shielded, leaving 980. The terminal year is taxed in full:
        # NOPAT 10 x 0.75 = 7.5, no reinvestment at zero growth, TV = 7.5 / 0.10 = 75.
        inputs = _base(
            operating_margin=0.10,
            target_margin=0.10,
            high_growth=0.0,
            terminal_growth=0.0,
            nol=1000.0,
            cost_of_capital=0.10,
            mature_cost_of_capital=0.10,
            high_years=2,
            horizon=2,
        )
        proj = im.project(inputs)
        assert proj.get_column("tax").to_list() == pytest.approx([0.0, 0.0])
        assert proj.get_column("nol_balance").to_list() == pytest.approx([990.0, 980.0])
        v = im.value(inputs)
        assert v.unused_nol == pytest.approx(980.0)
        assert v.terminal_value == pytest.approx(75.0)
        assert v.operating_value == pytest.approx(10 / 1.1 + 10 / 1.21 + 75 / 1.21)

    def test_terminal_loss_earns_no_refund_and_releases_no_capital(self):
        # A margin still negative in year 10: the terminal FCFF is the loss itself. No
        # perpetual refund at 25%, so the value is the same at any tax rate, and no
        # reinvestment of g / ROIC x NOPAT, which on a loss would release capital each year
        # (it cut this perpetual loss by a third, 0.03 / 0.09).
        loss = _base(operating_margin=-0.40, target_margin=-0.05)
        v = im.value(loss)
        next_ebit = v.terminal_revenue * 1.03 * -0.05
        assert v.terminal_value == pytest.approx(next_ebit / (0.09 - 0.03))
        assert v.equity_value == pytest.approx(im.value(replace(loss, tax_rate=0.0)).equity_value)


class TestFailureBranch:
    """The haircut acts on the going-concern value only; the failure branch has a floor."""

    def _loss(self, **overrides) -> im.DcfInputs:
        # margins stay negative, so the going-concern operating value is negative
        return _base(operating_margin=-0.50, target_margin=-0.10, **overrides)

    def test_negative_value_is_never_raised_by_the_haircut(self):
        clean = im.value(self._loss(failure_probability=0.0))
        assert clean.operating_value < 0
        for p in (0.1, 0.25, 0.5, 1.0):
            hit = im.value(self._loss(failure_probability=p, failure_recovery=0.5))
            # before the fix: V (1 - p) + V p 0.5 = V (1 - p / 2), less negative than V
            assert hit.failure_value == 0.0  # max(0.5 x V, liquidation 0)
            assert hit.failure_adjusted_value == pytest.approx(clean.operating_value)
            assert hit.equity_value <= clean.equity_value + 1e-9

    @pytest.mark.parametrize("margin", [-0.10, 0.25])
    def test_equity_never_rises_with_failure_probability(self, margin):
        values = [
            im.value(_base(target_margin=margin, failure_probability=p)).equity_value
            for p in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
        ]
        assert all(b <= a + 1e-9 for a, b in zip(values, values[1:], strict=False))

    def test_liquidation_floor_applies(self):
        # Going concern 100, recovery 10%, liquidation 50, p = 20%:
        # branch = max(10, 50) = 50; value = 100 - 0.2 x (100 - 50) = 90
        inputs = _base(failure_probability=0.2, failure_recovery=0.1, liquidation_value=50.0)
        assert im.failure_adjusted(100.0, inputs) == pytest.approx((50.0, 90.0))
        # no floor: 100 - 0.2 x (100 - 10) = 82 = 100 x 0.8 + 100 x 0.2 x 0.1, as before
        assert im.failure_adjusted(100.0, replace(inputs, liquidation_value=0.0)) == (
            pytest.approx((10.0, 82.0))
        )
        # a floor above the going-concern value: the haircut is zero, never an increase
        assert im.failure_adjusted(40.0, inputs) == pytest.approx((50.0, 40.0))
        # a negative going-concern value with a floor: unchanged
        assert im.failure_adjusted(-100.0, inputs) == pytest.approx((50.0, -100.0))

    def test_weighted_scenarios_inherit_the_floor(self):
        scenarios = {"base": {}, "higher_failure": {"failure_probability": 0.25}}
        table = im.weighted_scenarios(
            self._loss(failure_probability=0.1), scenarios, {"base": 1, "higher_failure": 1}
        )
        eq = table.get_column("equity_value").to_list()
        assert eq[1] == pytest.approx(eq[0])  # more failure risk does not lift a loss
        assert eq[2] == pytest.approx(eq[0])

    def test_solver_backs_out_the_failure_probability(self):
        inputs = _base(failure_probability=0.2)
        target = im.value(inputs).equity_value
        p = im.solve(inputs, target_equity=target, field="failure_probability")
        assert p == pytest.approx(0.2, abs=1e-6)

    @pytest.mark.parametrize("offset", [0.0, 1.0])
    def test_solver_raises_when_equity_does_not_depend_on_p(self, offset):
        # A negative going-concern value sits below the failure branch, so equity is the
        # same at every p. An equal target used to make every mesh point a root and
        # return the input's 0.2; neither target has an implied probability.
        inputs = self._loss(failure_probability=0.2)
        target = im.value(inputs).equity_value + offset
        with pytest.raises(im.NoSolutionError, match="does not depend on failure_probability"):
            im.solve(inputs, target_equity=target, field="failure_probability")

    def test_solver_raises_on_any_flat_objective(self):
        # No growth: no reinvestment in any year or in the terminal year, so equity does
        # not depend on sales to capital and no ratio is implied, even at its own value.
        inputs = _base(high_growth=0.0, terminal_growth=0.0)
        target = im.value(inputs).equity_value
        with pytest.raises(im.NoSolutionError, match="does not depend on sales_to_capital"):
            im.solve(inputs, target_equity=target, field="sales_to_capital")

    def test_revenue_cagr_matches_terminal_revenue(self):
        v = im.value(_base())
        assert (1 + v.revenue_cagr) ** 10 * 100.0 == pytest.approx(v.terminal_revenue)


class TestSolve:
    def test_round_trips_the_forward_value(self):
        inputs = _base()
        target = im.value(inputs).equity_value
        for field in ("high_growth", "target_margin", "cost_of_capital", "sales_to_capital"):
            x = im.solve(inputs, target_equity=target, field=field)
            assert x == pytest.approx(getattr(inputs, field), abs=1e-6), field

    def test_higher_price_implies_higher_growth(self):
        inputs = _base()
        g1 = im.solve(inputs, target_equity=200.0)
        g2 = im.solve(inputs, target_equity=400.0)
        assert g2 > g1

    def test_no_solution_outside_bracket(self):
        with pytest.raises(im.NoSolutionError):
            im.solve(_base(), target_equity=1e9, field="high_growth", bounds=(0.0, 0.1))

    def test_u_shaped_value_curve_finds_an_interior_root(self):
        # Marginal economics: terminal ROIC (12% x 0.75 x 1.0 = 9%) barely clears the 8.5%
        # cost of capital, so equity falls with growth before rising. Both bracket ends sit
        # above the target, yet two interior roots exist; the mesh scan must find them.
        inputs = _base(
            operating_margin=-0.60,
            target_margin=0.12,
            sales_to_capital=1.0,
            nol=5.0,
            cost_of_capital=0.12,
            mature_cost_of_capital=0.085,
            terminal_growth=0.04,
            high_growth=0.8,
            cash=10.0,
            debt=0.0,
            revenue=5.0,
        )
        lo = im.value(replace(inputs, high_growth=0.0)).equity_value
        hi = im.value(replace(inputs, high_growth=3.0)).equity_value
        target = min(lo, hi) - 1.0
        g = im.solve(inputs, target_equity=target, field="high_growth")
        assert im.value(replace(inputs, high_growth=g)).equity_value == pytest.approx(
            target, rel=1e-6
        )

    def test_nearest_root_to_the_current_value_wins(self):
        inputs = _base(
            operating_margin=-0.60,
            target_margin=0.12,
            sales_to_capital=1.0,
            nol=5.0,
            cost_of_capital=0.12,
            mature_cost_of_capital=0.085,
            terminal_growth=0.04,
            cash=10.0,
            debt=0.0,
            revenue=5.0,
        )
        lo = im.value(replace(inputs, high_growth=0.0)).equity_value
        hi = im.value(replace(inputs, high_growth=3.0)).equity_value
        target = min(lo, hi) - 1.0
        g_low = im.solve(replace(inputs, high_growth=0.1), target_equity=target)
        g_high = im.solve(replace(inputs, high_growth=2.9), target_equity=target)
        assert g_low < g_high

    def test_invalid_mesh_points_are_skipped(self):
        # mature cost of capital follows the solved rate; the bottom of the bracket sits
        # below terminal growth and must not raise
        inputs = _base(mature_cost_of_capital=None, terminal_growth=0.05, cost_of_capital=0.10)
        target = im.value(inputs).equity_value
        assert im.solve(inputs, target_equity=target, field="cost_of_capital") == pytest.approx(
            0.10, abs=1e-6
        )

    def test_unknown_field(self):
        with pytest.raises(ValueError):
            im.solve(_base(), target_equity=100.0, field="nonsense")

    def test_a_field_without_a_default_bracket_is_a_value_error(self):
        # It was a KeyError from SOLVE_BOUNDS, which a config's solve_for could reach.
        with pytest.raises(ValueError, match="no default bracket to solve for 'cash'"):
            im.solve(_base(), target_equity=100.0, field="cash")


class TestGrid:
    def test_grid_shape_and_monotone_direction(self):
        grid = im.implied_grid(
            _base(),
            target_equity=300.0,
            solve_for="high_growth",
            rows=("cost_of_capital", [0.08, 0.12]),
            cols=("target_margin", [0.15, 0.30]),
        )
        assert grid.shape == (4, 6)
        assert grid.get_column("solved").all()
        by = {
            (r, c): g
            for r, c, g in grid.select("cost_of_capital", "target_margin", "high_growth").rows()
        }
        # a higher margin needs less growth; a higher cost of capital needs more
        assert by[(0.08, 0.30)] < by[(0.08, 0.15)]
        assert by[(0.12, 0.15)] > by[(0.08, 0.15)]

    def test_unsolved_cells_are_flagged_not_dropped(self):
        grid = im.implied_grid(
            _base(),
            target_equity=1e9,
            solve_for="high_growth",
            rows=("cost_of_capital", [0.10]),
            cols=("target_margin", [0.20]),
            bounds=(0.0, 0.1),
        )
        assert grid.shape == (1, 6)
        assert not grid.get_column("solved")[0]
        assert grid.get_column("high_growth")[0] is None

    def test_invalid_cell_is_flagged_not_raised(self):
        grid = im.implied_grid(
            _base(mature_cost_of_capital=None, terminal_growth=0.04),
            target_equity=300.0,
            solve_for="high_growth",
            rows=("cost_of_capital", [0.03, 0.10]),
            cols=("target_margin", [0.25]),
        )
        assert grid.get_column("solved").to_list() == [False, True]

    def test_rejects_overlapping_dimensions(self):
        with pytest.raises(ValueError):
            im.implied_grid(
                _base(),
                target_equity=1.0,
                solve_for="high_growth",
                rows=("high_growth", [0.1]),
                cols=("target_margin", [0.2]),
            )

    def test_a_misspelled_axis_stops_before_any_cell(self):
        # It was a TypeError from dataclasses.replace inside the first cell.
        with pytest.raises(ValueError, match=r"'target_margn' is not an input \(did you mean"):
            im.implied_grid(
                _base(),
                target_equity=300.0,
                solve_for="high_growth",
                rows=("cost_of_capital", [0.10]),
                cols=("target_margn", [0.20]),
            )

    def test_a_solve_for_without_a_bracket_stops_before_any_cell(self):
        # Caught per cell, its ValueError would have marked every cell unsolved instead.
        with pytest.raises(ValueError, match="no default bracket"):
            im.implied_grid(
                _base(),
                target_equity=300.0,
                solve_for="cash",
                rows=("cost_of_capital", [0.10]),
                cols=("target_margin", [0.20]),
            )

    def test_a_schedule_cannot_be_an_axis(self):
        with pytest.raises(ValueError, match="'committed_firm' is a schedule"):
            im.implied_grid(
                _base(),
                target_equity=300.0,
                solve_for="high_growth",
                rows=("committed_firm", [0.10]),
                cols=("target_margin", [0.20]),
            )

    def test_the_nearest_input_is_named(self):
        assert im.unknown_input_message("sales_to_captial") == (
            "'sales_to_captial' is not an input (did you mean 'sales_to_capital'?)"
        )
        assert im.unknown_input_message("zzz") == "'zzz' is not an input"


class TestScenarios:
    def test_scenario_table_carries_inputs_and_outputs(self):
        table = im.scenario_table(
            _base(), {"base": {}, "bear": {"target_margin": 0.10}, "bull": {"target_margin": 0.40}}
        )
        assert table.get_column("scenario").to_list() == ["base", "bear", "bull"]
        assert table.get_column("target_margin").to_list() == [0.25, 0.10, 0.40]
        eq = table.get_column("equity_value").to_list()
        assert eq[1] < eq[0] < eq[2]
        assert isinstance(table, pl.DataFrame)

    def test_unknown_override_is_rejected(self):
        with pytest.raises(ValueError):
            im.scenario_table(_base(), {"x": {"margin": 0.1}})


class TestShock:
    def test_deltas_apply_from_the_shock_year_on(self):
        plain = _base(high_years=10, horizon=10, margin_years=10)
        hit = replace(
            plain,
            shock_year=4,
            shock_growth_delta=-0.05,
            shock_margin_delta=0.02,
            shock_cost_of_capital_delta=0.01,
        )
        g0, g1 = im.growth_path(plain), im.growth_path(hit)
        m0, m1 = im.margin_path(plain), im.margin_path(hit)
        c0, c1 = im.cost_of_capital_path(plain), im.cost_of_capital_path(hit)
        for t in range(1, 11):
            d = 1.0 if t >= 4 else 0.0
            assert g1[t - 1] == pytest.approx(g0[t - 1] - 0.05 * d)
            assert m1[t - 1] == pytest.approx(m0[t - 1] + 0.02 * d)
            assert c1[t - 1] == pytest.approx(c0[t - 1] + 0.01 * d)
        # the terminal rate and margin carry the shock too
        assert hit.terminal_cost_of_capital == pytest.approx(0.10)
        assert im.value(hit).terminal_margin == pytest.approx(0.27)

    def test_no_shock_year_means_no_shock(self):
        plain = _base()
        same = replace(plain, shock_growth_delta=-0.5, shock_margin_delta=-0.5)
        assert im.value(same).equity_value == pytest.approx(im.value(plain).equity_value)

    def test_shock_year_validated(self):
        with pytest.raises(ValueError):
            _base(shock_year=0)
        with pytest.raises(ValueError):
            _base(shock_year=11)
        with pytest.raises(ValueError):
            # the shocked terminal rate falls to the terminal growth rate
            _base(shock_year=3, shock_cost_of_capital_delta=-0.06)

    def test_rates_must_be_finite_and_above_minus_100_percent(self):
        """NaN passes every comparison, growth at -100% flips revenue's sign and a rate at
        -100% divides by zero: each is refused, so a solver's mesh skips the point."""
        for name in ("revenue", "high_growth", "cost_of_capital", "terminal_growth", "cash"):
            with pytest.raises(ValueError, match=f"{name} must be a finite number"):
                _base(**{name: float("nan")})
        with pytest.raises(ValueError, match="revenue growth must stay above -100%"):
            _base(high_growth=-1.5)
        with pytest.raises(ValueError, match="revenue growth must stay above -100%"):
            _base(shock_year=2, shock_growth_delta=-1.3)
        with pytest.raises(ValueError, match="cost of capital must stay above -100%"):
            _base(cost_of_capital=-1.0)
        assert im._equity_with(_base(), "high_growth", -1.5) is None  # skipped, not raised


class TestEventTree:
    def _tree(self) -> im.EventTree:
        return im.EventTree(
            event_year=3,
            probability=0.5,
            branches={
                "capture": (0.4, {"shock_margin_delta": 0.05}),
                "slowdown": (0.6, {"shock_growth_delta": -0.10, "failure_probability": 0.2}),
            },
        )

    def test_table_probabilities_and_weighting(self):
        inputs = _base()
        table = im.event_tree_table(inputs, self._tree())
        assert table.get_column("scenario").to_list() == [
            "no event",
            "capture",
            "slowdown",
            "probability weighted",
        ]
        assert table.get_column("probability").to_list()[:3] == pytest.approx([0.5, 0.2, 0.3])
        eq = table.get_column("equity_value").to_list()
        assert eq[3] == pytest.approx(0.5 * eq[0] + 0.2 * eq[1] + 0.3 * eq[2])
        assert eq[0] == pytest.approx(im.value(inputs).equity_value)
        assert eq[1] > eq[0] > eq[2]
        assert im.weighted_equity(inputs, self._tree()) == pytest.approx(eq[3])

    @pytest.mark.parametrize("name", ["no event", "probability weighted"])
    def test_reserved_branch_names_are_rejected(self, name):
        with pytest.raises(ValueError, match="reserved"):
            im.EventTree(event_year=3, probability=0.5, branches={name: (1.0, {})})

    def test_branch_probabilities_must_sum_to_one(self):
        with pytest.raises(ValueError):
            im.EventTree(event_year=3, probability=0.5, branches={"a": (0.5, {}), "b": (0.3, {})})

    def test_solver_accepts_the_weighted_objective(self):
        inputs = _base()
        tree = self._tree()
        target = im.weighted_equity(inputs, tree)
        g = im.solve(
            inputs,
            target_equity=target,
            field="high_growth",
            objective=lambda i: im.weighted_equity(i, tree),
        )
        assert g == pytest.approx(inputs.high_growth, abs=1e-6)


class TestWeightedScenarios:
    SCENARIOS = {"bear": {"target_margin": 0.10}, "base": {}, "bull": {"target_margin": 0.40}}

    def test_weights_normalize_and_average(self):
        inputs = _base()
        table = im.weighted_scenarios(inputs, self.SCENARIOS, {"bear": 1, "base": 2, "bull": 1})
        assert table.get_column("probability").to_list() == pytest.approx([0.25, 0.5, 0.25, 1.0])
        eq = table.get_column("equity_value").to_list()
        assert eq[3] == pytest.approx(0.25 * eq[0] + 0.5 * eq[1] + 0.25 * eq[2])
        assert im.weighted_scenario_equity(
            inputs, self.SCENARIOS, {"bear": 1, "base": 2, "bull": 1}
        ) == pytest.approx(eq[3])
        ps = table.get_column("per_share").to_list()
        assert ps[3] == pytest.approx(eq[3] / 10.0)

    def test_missing_scenario_weighs_zero_and_unknown_is_rejected(self):
        table = im.weighted_scenarios(_base(), self.SCENARIOS, {"base": 1.0})
        assert table.get_column("probability").to_list() == pytest.approx([0.0, 1.0, 0.0, 1.0])
        with pytest.raises(ValueError):
            im.weighted_scenarios(_base(), self.SCENARIOS, {"nope": 1.0})
        with pytest.raises(ValueError):
            im.normalize_weights({"a": 0.0})
        with pytest.raises(ValueError):
            im.normalize_weights({"a": -1.0, "b": 2.0})

    def test_solver_round_trips_the_weighted_objective(self):
        inputs = _base()
        weights = {"bear": 1, "base": 2, "bull": 1}
        target = im.weighted_scenario_equity(inputs, self.SCENARIOS, weights)
        g = im.solve(
            inputs,
            target_equity=target,
            objective=lambda i: im.weighted_scenario_equity(i, self.SCENARIOS, weights),
        )
        assert g == pytest.approx(inputs.high_growth, abs=1e-6)

    def test_shift_moves_pinned_scenarios_together(self):
        inputs = _base(high_growth=0.20)
        pinned = {"slow": {"high_growth": 0.10}, "fast": {"high_growth": 0.30}}
        weights = {"slow": 1, "fast": 1}
        # without a shift reference, moving the base growth changes nothing
        same = im.weighted_scenario_equity(replace(inputs, high_growth=0.25), pinned, weights)
        assert same == pytest.approx(im.weighted_scenario_equity(inputs, pinned, weights))
        # with it, both scenarios move by +0.05
        shifted = im.weighted_scenario_equity(
            replace(inputs, high_growth=0.25), pinned, weights, shift_from=inputs
        )
        expected = 0.5 * (
            im.value(replace(inputs, high_growth=0.15)).equity_value
            + im.value(replace(inputs, high_growth=0.35)).equity_value
        )
        assert shifted == pytest.approx(expected)
        g = im.solve(
            inputs,
            target_equity=expected,
            objective=lambda i: im.weighted_scenario_equity(i, pinned, weights, shift_from=inputs),
        )
        assert g == pytest.approx(0.25, abs=1e-6)


def _weighted(values: list[float], weights: list[float], *, shares: float | None = None):
    """A ``weighted_scenarios``-shaped frame with an expected-value row on the end."""
    total = sum(weights)
    rows = [
        {
            "scenario": f"s{i}",
            "probability": w / total,
            "equity_value": x,
            "per_share": None if shares is None else x / shares,
        }
        for i, (x, w) in enumerate(zip(values, weights, strict=True))
    ]
    mean = sum(r["probability"] * r["equity_value"] for r in rows)
    rows.append(
        {
            "scenario": im.EXPECTED_VALUE,
            "probability": 1.0,
            "equity_value": mean,
            "per_share": None if shares is None else mean / shares,
        }
    )
    return pl.DataFrame(
        rows,
        schema={
            "scenario": pl.String,
            "probability": pl.Float64,
            "equity_value": pl.Float64,
            "per_share": pl.Float64,
        },
    )


class TestScenarioDistribution:
    @staticmethod
    def _stats(frame: pl.DataFrame) -> dict[str, dict]:
        return {row["statistic"]: row for row in frame.iter_rows(named=True)}

    def test_hand_case(self):
        dist = im.scenario_distribution(
            _weighted([100.0, 200.0, 300.0], [0.2, 0.5, 0.3]), market={"Price": 150.0}
        )
        assert dist.columns == ["statistic", "equity_value", "per_share", "probability"]
        assert dist.get_column("statistic").to_list() == [
            "mean",
            "p10",
            "median",
            "p90",
            "std",
            "P(above Price)",
        ]
        stats = self._stats(dist)
        assert stats["mean"]["equity_value"] == pytest.approx(210.0)
        assert stats["p10"]["equity_value"] == 100.0
        assert stats["median"]["equity_value"] == 200.0
        assert stats["p90"]["equity_value"] == 300.0
        # population standard deviation around the weighted mean: sqrt(4900)
        assert stats["std"]["equity_value"] == pytest.approx(70.0)
        assert stats["P(above Price)"]["probability"] == pytest.approx(0.8)
        assert stats["P(above Price)"]["equity_value"] is None
        assert all(stats[k]["probability"] is None for k in ("mean", "p10", "median", "std"))
        # no share count: per share stays null
        assert dist.get_column("per_share").null_count() == dist.height

    def test_lower_quantile_takes_the_value_where_the_weight_is_reached(self):
        # cumulative weight hits exactly 50% at 200, so the median is 200, not 250
        stats = self._stats(
            im.scenario_distribution(_weighted([100.0, 200.0, 300.0], [0.2, 0.3, 0.5]))
        )
        assert stats["median"]["equity_value"] == 200.0
        assert stats["p90"]["equity_value"] == 300.0

    def test_expected_row_dropped_and_weights_renormalized(self):
        frame = _weighted([100.0, 200.0, 300.0], [0.2, 0.5, 0.3])
        # unnormalized weights (x10) give the same statistics once renormalized
        scaled = frame.with_columns(
            pl.when(pl.col("scenario") == im.EXPECTED_VALUE)
            .then(pl.col("probability"))
            .otherwise(pl.col("probability") * 10)
        )
        a = im.scenario_distribution(frame, market={"m": 250.0})
        b = im.scenario_distribution(scaled, market={"m": 250.0})
        assert a.get_column("equity_value").to_list()[:5] == pytest.approx(
            b.get_column("equity_value").to_list()[:5]
        )
        assert self._stats(b)["P(above m)"]["probability"] == pytest.approx(0.3)
        # the expected row's weight of 1.0 is not counted: the probabilities still total 1
        assert self._stats(a)["P(above m)"]["probability"] == pytest.approx(0.3)

    def test_zero_weight_scenarios_are_left_out(self):
        stats = self._stats(
            im.scenario_distribution(_weighted([50.0, 100.0, 200.0], [0.0, 0.5, 0.5]))
        )
        assert stats["p10"]["equity_value"] == 100.0
        assert stats["mean"]["equity_value"] == pytest.approx(150.0)

    def test_single_scenario_is_degenerate(self):
        dist = im.scenario_distribution(
            _weighted([120.0], [1.0], shares=4.0), market={"low": 100.0, "high": 120.0}
        )
        stats = self._stats(dist)
        for key in ("mean", "p10", "median", "p90"):
            assert stats[key]["equity_value"] == pytest.approx(120.0)
            assert stats[key]["per_share"] == pytest.approx(30.0)
        assert stats["std"]["equity_value"] == 0.0
        assert stats["std"]["per_share"] == 0.0
        assert stats["P(above low)"]["probability"] == 1.0
        # strictly above: a value equal to the market value does not count
        assert stats["P(above high)"]["probability"] == 0.0

    def test_matches_weighted_scenarios_expected_value(self):
        scenarios = {"bear": {"target_margin": 0.10}, "base": {}, "bull": {"target_margin": 0.40}}
        table = im.weighted_scenarios(_base(), scenarios, {"bear": 1, "base": 2, "bull": 1})
        dist = im.scenario_distribution(table)
        expected = table.row(-1, named=True)
        mean = self._stats(dist)["mean"]
        assert mean["equity_value"] == pytest.approx(expected["equity_value"])
        assert mean["per_share"] == pytest.approx(expected["per_share"])

    def test_rejects_weights_that_cannot_be_normalized(self):
        zero = pl.DataFrame(
            {"scenario": ["a", "b"], "probability": [0.0, 0.0], "equity_value": [1.0, 2.0]}
        )
        with pytest.raises(ValueError, match="more than zero"):
            im.scenario_distribution(zero)
        with pytest.raises(ValueError, match="non-negative"):
            im.scenario_distribution(
                pl.DataFrame({"scenario": ["a"], "probability": [-1.0], "equity_value": [1.0]})
            )


# ---------------------------------------------------------------- committed compute


def _committed(firm=(90.0,) * 14, conditional=(20.0,) * 14, **overrides) -> im.DcfInputs:
    """``_base`` with a take-or-pay schedule that binds in the early years and runs past the
    horizon: revenue 100 growing 20% needs 60 of compute in year 1 at a 50% share."""
    values = dict(
        compute_ratio=0.5,
        committed_firm=firm,
        committed_conditional=conditional,
        conditional_weight=0.5,
    )
    values.update(overrides)
    return _base(**values)


def _statement_rows(inputs: im.DcfInputs) -> list[dict]:
    return list(im.statements(inputs).iter_rows(named=True))


class TestCommitmentInputs:
    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"compute_ratio": 1.2}, "compute_ratio must be between 0 and 1"),
            ({"target_compute_ratio": 0.4}, "target_compute_ratio needs compute_ratio"),
            ({"compute_ratio": 0.5, "conditional_weight": 1.5}, "conditional_weight"),
            ({"compute_ratio": 0.5, "committed_firm": (-1.0,)}, "finite amounts of zero or more"),
            ({"compute_ratio": 0.5, "committed_conditional": (math.nan,)}, "finite amounts"),
            ({"committed_firm": (10.0,)}, "schedule needs compute_ratio"),
            ({"compute_ratio": 0.5, "committed_firm": "10"}, "sequence of dollar amounts"),
            # float() would take each of these; a dollar amount must be a real number
            ({"compute_ratio": 0.5, "committed_firm": ("10",)}, "real numbers"),
            ({"compute_ratio": 0.5, "committed_firm": [90.0, True]}, "real numbers"),
            ({"compute_ratio": 0.5, "committed_conditional": (False,)}, "real numbers"),
            ({"compute_ratio": 0.5, "committed_conditional": [1.0, None]}, "real numbers"),
            ({"compute_ratio": 0.5, "committed_firm": (1 + 0j,)}, "real numbers"),
        ],
    )
    def test_rejects_bad_commitment_inputs(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            _base(**overrides)

    def test_schedule_takes_ints_and_floats(self):
        mixed = _base(compute_ratio=0.5, committed_firm=[90, 80.5], committed_conditional=(0,))
        assert mixed.committed_firm == (90.0, 80.5)
        assert all(type(x) is float for x in mixed.committed_firm + mixed.committed_conditional)

    def test_inputs_stay_hashable_with_a_schedule(self):
        # a TOML array arrives as a list; the inputs keep a tuple so the page can cache on them
        listed = _base(compute_ratio=0.5, committed_firm=[90, 80], committed_conditional=[20])
        assert listed.committed_firm == (90.0, 80.0)
        assert isinstance(listed.committed_conditional, tuple)
        same = _base(compute_ratio=0.5, committed_firm=(90.0, 80.0), committed_conditional=(20.0,))
        assert listed == same and hash(listed) == hash(same)
        assert {listed: "cached"}[same] == "cached"
        assert hash(replace(listed, committed_firm=[1, 2, 3])) == hash(
            replace(same, committed_firm=(1.0, 2.0, 3.0))
        )
        # a shorter conditional tuple counts as zero past its end
        assert listed.committed(1) == 90.0 + 20.0 and listed.committed(2) == 80.0
        assert listed.committed(3) == 0.0 and listed.schedule_years == 2

    def test_ratio_without_a_schedule_is_identical(self):
        for overrides in ({}, _STRESSED):
            plain = _base(**overrides)
            ratio = replace(plain, compute_ratio=0.5, target_compute_ratio=0.4)
            assert not ratio.carries_commitments
            assert im.value(ratio) == im.value(plain)
            assert im.project(ratio).equals(im.project(plain))
            # the statements still split the costs, with nothing committed
            rows = _statement_rows(ratio)
            assert all(r["committed"] == 0.0 and r["shortfall"] == 0.0 for r in rows)

    def test_commitments_below_need_change_nothing(self):
        # a schedule that never reaches compute need, in the horizon or after it
        for overrides in ({}, _STRESSED):
            plain = _base(**overrides)
            small = replace(
                plain,
                compute_ratio=0.5,
                committed_firm=(1.0,) * 15,
                committed_conditional=(1.0,) * 15,
            )
            assert small.carries_commitments
            assert im.value(small) == im.value(plain)
            assert im.project(small).equals(im.project(plain))
            assert im.value(small).pv_tail_shortfall == 0.0


class TestHandComputedShortfall:
    """``TestHandComputedCase`` with a compute share of 40% and a take-or-pay schedule.

    Firm (60, 50, 60) and conditional (10, 0, 20) at a weight of one half commit 65, 50 and
    70 in years 1 to 3; year 3 is after the two-year horizon.
    """

    INPUTS = dict(
        TestHandComputedCase.INPUTS,
        compute_ratio=0.40,
        committed_firm=(60.0, 50.0, 60.0),
        committed_conditional=(10.0, 0.0, 20.0),
        conditional_weight=0.5,
    )

    def test_every_line_by_hand(self):
        inputs = im.DcfInputs(**self.INPUTS)
        y1, y2 = _statement_rows(inputs)
        # year 1: revenue 120 at a 15% margin; need 40% x 120 = 48 against 65 committed
        assert y1["revenue"] == pytest.approx(120.0)
        assert y1["compute_need"] == pytest.approx(48.0)
        assert y1["committed"] == pytest.approx(65.0)
        assert y1["compute_cost"] == pytest.approx(65.0)
        assert y1["shortfall"] == pytest.approx(17.0)
        assert y1["other_costs"] == pytest.approx(120.0 * 0.85 - 48.0)  # 54
        assert y1["ebit"] == pytest.approx(18.0 - 17.0)
        assert y1["tax"] == pytest.approx(0.25)
        assert y1["nopat"] == pytest.approx(0.75)
        assert y1["reinvestment"] == pytest.approx(10.0)
        assert y1["fcff"] == pytest.approx(-9.25)
        # year 2: revenue 133.2 at 20%; need 53.28 is above the 50 committed, no shortfall
        assert y2["compute_need"] == pytest.approx(53.28)
        assert y2["committed"] == pytest.approx(50.0)
        assert y2["compute_cost"] == pytest.approx(53.28)
        assert y2["shortfall"] == 0.0
        assert y2["other_costs"] == pytest.approx(133.2 * 0.80 - 53.28)
        assert y2["ebit"] == pytest.approx(26.64)
        assert y2["fcff"] == pytest.approx(13.38)
        assert not y1["capped"] and not y2["capped"]

        v = im.value(inputs)
        pv_fcff = -9.25 / 1.1 + 13.38 / 1.21
        assert v.pv_fcff == pytest.approx(pv_fcff)
        # the terminal value is on the full-use margin, as without commitments
        assert v.terminal_value == pytest.approx(203.796, abs=1e-9)
        # year 3: revenue 133.2 x 1.02 = 135.864, need 54.3456 against 70 committed; the
        # shortfall of 15.6544 costs 15.6544 x 0.75 = 11.7408 after tax, discounted 1.331
        assert v.pv_tail_shortfall == pytest.approx(11.7408 / 1.331)
        operating = pv_fcff + 203.796 / 1.21 - 11.7408 / 1.331
        assert v.operating_value == pytest.approx(operating)
        assert v.failure_adjusted_value == pytest.approx(0.95 * operating)
        assert v.equity_value == pytest.approx(0.95 * operating + 10.0 - 5.0)

    def test_debt_like_view_by_hand(self):
        # A flat 10% cost of capital, discounted at 10%: the two present values agree, and
        # with a 10% failure probability at 50% recovery the debt-like view pays the claim in
        # full where the operating view let it share the haircut: 5% of the payments' value.
        inputs = im.DcfInputs(**self.INPUTS)
        claim = im.commitment_claim(inputs, discount_rate=0.10)
        pv = 65.0 / 1.1 + 50.0 / 1.21 + 70.0 / 1.331
        assert claim.pv_at_cost_of_capital == pytest.approx(pv)
        assert claim.pv_at_discount_rate == pytest.approx(pv)
        assert claim.equity_operating == pytest.approx(im.value(inputs).equity_value)
        assert claim.adjustment == pytest.approx(-0.05 * pv)
        assert claim.equity_debt_like == pytest.approx(claim.equity_operating - 0.05 * pv)
        # at the same flat rate the whole change is the failure effect
        assert claim.rate_effect == pytest.approx(0.0, abs=1e-12)
        assert claim.failure_effect == pytest.approx(-0.05 * pv)


class TestStatements:
    @pytest.mark.parametrize(
        "inputs",
        [
            _committed(),
            _committed(**_STRESSED),
            _committed(target_margin=0.70),  # capped in the late years
            _committed(target_compute_ratio=0.3, firm=(150.0,) * 4),
        ],
        ids=["binding", "stressed", "capped", "converging"],
    )
    def test_statement_identity(self, inputs):
        statement = im.statements(inputs)
        assert statement.schema == pl.Schema(im.STATEMENT_SCHEMA)
        gap = statement["revenue"] - statement["compute_cost"] - statement["other_costs"]
        assert gap.to_list() == pytest.approx(statement["ebit"].to_list(), abs=1e-9)
        # the statements and the projection come from one loop
        projection = im.project(inputs)
        for column in ("year", "revenue", "ebit", "tax", "nopat", "reinvestment", "fcff"):
            assert statement[column].equals(projection[column]), column
        assert (statement["shortfall"] >= 0).all()
        assert (statement["compute_cost"] >= statement["committed"]).all()

    def test_project_keeps_its_columns(self):
        assert im.project(_committed()).columns == list(im.PROJECTION_COLUMNS)

    def test_statements_need_a_compute_ratio(self):
        with pytest.raises(ValueError, match="compute_ratio"):
            im.statements(_base())

    def test_negative_residual_is_capped_and_flagged_not_raised(self):
        # Margin 10% rising to 70%: once it passes 50% the 50% compute share leaves the
        # other costs below zero. Need is capped at the cost total and the year flagged.
        inputs = _committed(target_margin=0.70, firm=(400.0,) * 14)
        rows = _statement_rows(inputs)
        margins = im.margin_path(inputs)
        assert [r["capped"] for r in rows] == [m > 0.5 for m in margins]
        assert [r["capped"] for r in rows] == [False] * 6 + [True] * 4
        for row, margin in zip(rows, margins, strict=True):
            if row["capped"]:
                assert row["compute_need"] == pytest.approx(row["revenue"] * (1 - margin))
                assert row["other_costs"] == 0.0
            assert row["revenue"] - row["compute_cost"] - row["other_costs"] == pytest.approx(
                row["ebit"]
            )
        im.value(inputs)
        # the solver scans the target margin up to 0.9 without tripping on the cap
        target = im.value(inputs).equity_value
        assert im.solve(inputs, target_equity=target, field="target_margin") == pytest.approx(
            0.70, abs=1e-6
        )
        # a margin above 100% leaves no room for any cost: need is zero, not negative
        over = replace(inputs, target_margin=0.9, shock_year=8, shock_margin_delta=0.25)
        last = _statement_rows(over)[-1]
        assert last["capped"] and last["compute_need"] == 0.0 and last["other_costs"] < 0
        assert last["revenue"] - last["compute_cost"] - last["other_costs"] == pytest.approx(
            last["ebit"]
        )

    def test_a_growth_shock_lowers_need_and_raises_the_shortfall(self):
        # the event tree's slowdown branch picks up unused capacity through lower revenue
        plain = _committed(firm=(150.0,) * 14)
        slow = replace(plain, shock_year=3, shock_growth_delta=-0.15)
        assert sum(r["shortfall"] for r in _statement_rows(slow)) > sum(
            r["shortfall"] for r in _statement_rows(plain)
        )


class TestCommitmentValue:
    def test_shortfall_lowers_value(self):
        with_schedule = im.value(_committed())
        without = im.value(_base())
        assert with_schedule.equity_value < without.equity_value
        assert with_schedule.terminal_value == without.terminal_value

    def test_equity_non_decreasing_in_growth_with_commitments(self):
        for inputs in (_committed(), _committed(**_STRESSED)):
            values = [im.value(replace(inputs, high_growth=0.05 * i)).equity_value for i in range(31)]
            assert all(b >= a - 1e-9 * abs(a) for a, b in zip(values, values[1:], strict=False))

    def test_equity_non_increasing_in_conditional_weight(self):
        for inputs in (_committed(), _committed(**_STRESSED)):
            values = [
                im.value(replace(inputs, conditional_weight=0.1 * i)).equity_value for i in range(11)
            ]
            assert all(b <= a + 1e-9 * abs(a) for a, b in zip(values, values[1:], strict=False))
            assert values[-1] < values[0]

    def test_tail_shortfall_is_a_finite_sum(self):
        # Nothing binds inside the horizon; 300 a year is committed for years 11 to 15.
        inputs = _committed(firm=(10.0,) * 10 + (300.0,) * 5, conditional=())
        plain = im.value(_base())
        v = im.value(inputs)
        last = im.project(inputs).row(-1, named=True)
        revenue, discount, expected = last["revenue"], last["discount_factor"], 0.0
        for _ in range(5):
            revenue *= 1.03
            discount /= 1.09
            shortfall = max(0.0, 300.0 - 0.5 * revenue)
            assert revenue * 0.25 > shortfall  # still profitable after it: taxed in full
            expected += shortfall * 0.75 * discount
        assert expected > 0
        assert v.pv_tail_shortfall == pytest.approx(expected, rel=1e-12)
        assert v.pv_fcff == plain.pv_fcff and v.terminal_value == plain.terminal_value
        assert v.operating_value == pytest.approx(plain.operating_value - expected, rel=1e-12)
        # a schedule that ends inside the horizon leaves nothing after it
        inside = im.value(_committed(firm=(300.0,) * 8, conditional=()))
        assert inside.pv_tail_shortfall == 0.0
        assert inside.equity_value < plain.equity_value
        # fifty committed years after the horizon: still a finite sum, never capitalized
        long = im.value(_committed(firm=(0.0,) * 10 + (1000.0,) * 50, conditional=()))
        assert math.isfinite(long.pv_tail_shortfall) and long.pv_tail_shortfall > 0
        assert long.terminal_value == plain.terminal_value

    def test_tail_cost_on_a_loss_is_the_whole_shortfall(self):
        # A terminal margin below zero pays no tax, so a shortfall then costs its full amount.
        inputs = _committed(
            operating_margin=-0.20, target_margin=-0.05, firm=(0.0,) * 10 + (400.0,), conditional=()
        )
        last = im.project(inputs).row(-1, named=True)
        revenue = last["revenue"] * 1.03
        expected = (400.0 - 0.5 * revenue) * last["discount_factor"] / 1.09
        assert im.value(inputs).pv_tail_shortfall == pytest.approx(expected, rel=1e-12)

    def test_debt_like_equals_operating_at_the_same_rate_without_failure(self):
        inputs = _committed(
            cost_of_capital=0.10, mature_cost_of_capital=0.10, failure_probability=0.0
        )
        claim = im.commitment_claim(inputs, discount_rate=0.10)
        assert claim.pv_at_cost_of_capital == pytest.approx(claim.pv_at_discount_rate, rel=1e-12)
        assert claim.equity_debt_like == pytest.approx(claim.equity_operating, rel=1e-12)
        assert claim.adjustment == pytest.approx(0.0, abs=1e-9)
        # no schedule: nothing to revalue
        bare = im.commitment_claim(_base(failure_probability=0.0), discount_rate=0.05)
        assert bare.pv_at_discount_rate == 0.0 and bare.adjustment == 0.0

    def test_debt_like_is_lower_at_a_lower_rate(self):
        inputs = _committed(
            cost_of_capital=0.10, mature_cost_of_capital=0.10, failure_probability=0.0
        )
        low = im.commitment_claim(inputs, discount_rate=0.05)
        high = im.commitment_claim(inputs, discount_rate=0.15)
        assert low.equity_debt_like < low.equity_operating < high.equity_debt_like
        assert low.pv_at_discount_rate > low.pv_at_cost_of_capital
        # under failure the debt-like view pays the claim in full: lower at the same rate
        risky = im.commitment_claim(replace(inputs, failure_probability=0.2), discount_rate=0.10)
        assert risky.adjustment == pytest.approx(-0.2 * 0.5 * risky.pv_at_cost_of_capital)
        assert risky.failure_effect == pytest.approx(risky.adjustment)
        # without failure the change is the rate effect alone
        assert low.failure_effect == pytest.approx(0.0, abs=1e-9)
        assert low.rate_effect == pytest.approx(low.adjustment, rel=1e-12)
        assert low.rate_effect == pytest.approx(
            low.pv_at_cost_of_capital - low.pv_at_discount_rate, rel=1e-12
        )
        with pytest.raises(ValueError, match="discount_rate"):
            im.commitment_claim(inputs, discount_rate=math.nan)

    def test_failure_effect_where_the_liquidation_floor_sets_the_branch(self):
        # p = 20% at 10% recovery. With no floor each dollar added back keeps 10% under
        # failure: -p x (1 - recovery) x PV_c. A floor above recovery x (V + PV_c) and below
        # V sets the failure branch at both values, so each added dollar takes the whole
        # haircut: -p x PV_c. A floor between recovery x V and recovery x (V + PV_c) binds at
        # V only, and only the general form H(V) - H(V + PV_c) holds.
        free = _committed(failure_probability=0.2, failure_recovery=0.1)
        claim = im.commitment_claim(free, discount_rate=0.08)
        operating, pv_c = im.value(free).operating_value, claim.pv_at_cost_of_capital
        assert claim.failure_effect == pytest.approx(-0.2 * 0.9 * pv_c)

        floor = 0.5 * operating
        assert 0.1 * (operating + pv_c) < floor < operating
        floored = im.commitment_claim(replace(free, liquidation_value=floor), discount_rate=0.08)
        assert floored.pv_at_cost_of_capital == pytest.approx(pv_c)
        assert floored.failure_effect == pytest.approx(-0.2 * pv_c)
        assert floored.adjustment == pytest.approx(floored.rate_effect + floored.failure_effect)

        between = 0.1 * operating + 0.05 * pv_c
        mixed = im.commitment_claim(replace(free, liquidation_value=between), discount_rate=0.08)
        general = 0.2 * (operating - between) - 0.2 * 0.9 * (operating + pv_c)
        assert mixed.failure_effect == pytest.approx(general)
        # neither closed form
        assert general != pytest.approx(-0.2 * pv_c)
        assert general != pytest.approx(-0.2 * 0.9 * pv_c)

    def test_scenario_table_is_scalar_and_writes_csv(self, tmp_path):
        table = im.scenario_table(
            _committed(),
            {"base": {}, "firm_only": {"conditional_weight": 0.0}, "share": {"compute_ratio": 0.6}},
        )
        assert not any(isinstance(dtype, pl.List) for dtype in table.schema.values())
        assert not set(im.SCHEDULE_FIELDS) & set(table.columns)
        assert {"compute_ratio", "conditional_weight", "pv_tail_shortfall"} <= set(table.columns)
        path = tmp_path / "scenarios.csv"
        table.write_csv(path)
        back = pl.read_csv(path)
        assert back.get_column("conditional_weight").to_list() == [0.5, 0.0, 0.5]
        eq = back.get_column("equity_value").to_list()
        assert eq[1] > eq[0] and eq[2] > eq[0]  # less committed, or more of it used
        assert im.scenario_table(_committed(), {}).columns == table.columns

    def test_scenario_table_ratio_columns_are_float_when_unset(self):
        # an unset ratio would otherwise make a Null column
        for table in (im.scenario_table(_base(), {"a": {}}), im.scenario_table(_base(), {})):
            assert table.schema["compute_ratio"] == pl.Float64
            assert table.schema["target_compute_ratio"] == pl.Float64
        mixed = im.scenario_table(_base(), {"plain": {}, "ratio": {"compute_ratio": 0.5}})
        assert mixed["compute_ratio"].to_list() == [None, 0.5]
        assert mixed["target_compute_ratio"].dtype == pl.Float64

    @pytest.mark.parametrize(
        "field", ["high_growth", "target_margin", "cost_of_capital", "sales_to_capital"]
    )
    def test_solver_round_trips_with_commitments(self, field):
        inputs = _committed()
        target = im.value(inputs).equity_value
        assert target != pytest.approx(im.value(_base()).equity_value)
        x = im.solve(inputs, target_equity=target, field=field)
        assert x == pytest.approx(getattr(inputs, field), abs=1e-6)


#: The independent finance review's hand case (2026-11-10): ``TestHandComputedCase`` with an
#: opening loss balance of 5, a 40% compute share and a schedule that runs two years past
#: the two-year horizon. Firm (70, 50, 60, 58) plus half of conditional (10, 0, 20, 0)
#: commits 75, 50, 70 and 58 in years 1 to 4. Revenue is 120 and 133.2 in years 1 and 2
#: at margins of 15% and 20%, then grows 2% a year: 135.864 and 138.58128 in years 3 and 4,
#: where full-use operating income is 27.1728 and 27.716256. Every expected value below was
#: worked again by hand for this file.
_REVIEW = dict(
    TestHandComputedCase.INPUTS,
    nol=5.0,
    compute_ratio=0.40,
    committed_firm=(70.0, 50.0, 60.0, 58.0),
    committed_conditional=(10.0, 0.0, 20.0, 0.0),
    conditional_weight=0.5,
)


def _after_tax(ebit: float) -> float:
    """After-tax income on the terminal year's rule at 25%: taxed in full, no refund."""
    return ebit - 0.25 * max(ebit, 0.0)


def _explicit_operating(inputs: im.DcfInputs) -> float:
    """Operating value with the committed years after the horizon projected one by one.

    Years 1 to ``horizon`` come from :func:`implied.project`. Each later committed year
    has revenue growing at terminal growth, the year-``horizon`` margin and compute share,
    the terminal tax rule and terminal reinvestment on full-use income, and is discounted at
    the terminal cost of capital; a Gordon value then starts the year after the last
    committed year. Written out from the methodology, not from ``implied.value``.
    """
    projection = im.project(inputs)
    last = projection.row(-1, named=True)
    g = inputs.terminal_growth
    rate = inputs.terminal_cost_of_capital
    roic = inputs.terminal_roic_value
    tax = inputs.tax_rate
    # margin_years <= horizon, so the share has reached its target by the horizon
    if inputs.target_compute_ratio is None:
        ratio = inputs.compute_ratio
    else:
        ratio = inputs.target_compute_ratio

    def after_tax(ebit: float) -> float:
        return ebit - tax * max(ebit, 0.0)

    revenue, margin, discount = last["revenue"], last["margin"], last["discount_factor"]
    total = float(projection["pv_fcff"].sum())
    for t in range(inputs.horizon + 1, max(inputs.schedule_years, inputs.horizon) + 1):
        revenue *= 1 + g
        discount /= 1 + rate
        full_use = revenue * margin
        need = min(revenue * ratio, max(revenue * (1 - margin), 0.0))
        shortfall = max(0.0, inputs.committed(t) - need)
        reinvestment = max(after_tax(full_use), 0.0) * g / roic
        total += (after_tax(full_use - shortfall) - reinvestment) * discount
    next_nopat = after_tax(revenue * (1 + g) * margin)
    terminal_fcff = next_nopat - max(next_nopat, 0.0) * g / roic
    return total + terminal_fcff / (rate - g) * discount


class TestReviewCases:
    """Cases from the independent finance review. Each catches a deliberate error that every
    earlier test let through: the review's mutants of ``implied.py`` named in each test."""

    def test_horizon_shortfall_stays_out_of_the_terminal_value_and_the_tail(self):
        # Firm 60 in year 2 puts a shortfall in the horizon year as well: committed 75, 60, 70,
        # 58. Mutants: terminal value on net EBIT, tail counting year 2 again, a shortfall
        # loss left out of the loss balance.
        inputs = im.DcfInputs(**dict(_REVIEW, committed_firm=(70.0, 60.0, 60.0, 58.0)))
        p1, p2 = im.project(inputs).iter_rows(named=True)
        # year 1: need 48 against 75, shortfall 27, EBIT 18 - 27 = -9; the loss joins the
        # opening balance of 5
        assert p1["ebit"] == pytest.approx(-9.0)
        assert p1["tax"] == 0.0
        assert p1["nol_balance"] == pytest.approx(14.0)
        assert p1["fcff"] == pytest.approx(-19.0)
        # year 2: need 53.28 against 60, shortfall 6.72, EBIT 19.92; the balance of 14 is
        # used up, tax 25% x 5.92 = 1.48, FCFF 19.92 - 1.48 - 6.6 = 11.84
        assert p2["ebit"] == pytest.approx(19.92)
        assert p2["nol_used"] == pytest.approx(14.0)
        assert p2["tax"] == pytest.approx(1.48)
        assert p2["fcff"] == pytest.approx(11.84)
        v = im.value(inputs)
        # terminal value on full-use year-3 income 27.1728: NOPAT 20.3796 less 20% of it
        # reinvested, over 10% - 2%; the year-2 shortfall does not carry forward
        assert v.terminal_value == pytest.approx(20.3796 * 0.8 / 0.08)
        assert v.terminal_value == pytest.approx(203.796)
        # tail: years 3 and 4 only. Year 3 need 54.3456 against 70, year 4 need 55.432512
        # against 58; both shortfalls are below full-use income, so taxed at 25%
        tail = 15.6544 * 0.75 / 1.331 + 2.567488 * 0.75 / 1.4641
        assert v.pv_tail_shortfall == pytest.approx(tail)
        operating = -19.0 / 1.1 + 11.84 / 1.21 + 203.796 / 1.21 - tail
        assert v.operating_value == pytest.approx(operating)
        assert v.equity_value == pytest.approx(0.95 * operating + 10.0 - 5.0)

    def test_tail_uses_the_year_ten_compute_share(self):
        # A target share of 30%: 35% in year 1, 30% from year 2, and 30% after the horizon.
        # Mutant: the tail at the base share of 40%.
        inputs = im.DcfInputs(**dict(_REVIEW, target_compute_ratio=0.30))
        assert im.compute_ratio_path(inputs) == pytest.approx([0.35, 0.30])
        y1, y2 = _statement_rows(inputs)
        assert y1["compute_need"] == pytest.approx(42.0)
        assert y1["shortfall"] == pytest.approx(33.0)
        assert y2["compute_need"] == pytest.approx(39.96)
        assert y2["shortfall"] == pytest.approx(10.04)
        # Year 3: need 30% x 135.864 = 40.7592 against 70, shortfall 29.2408, more than the
        # full-use income of 27.1728, so the cost is 20.3796 + 2.068 (no refund on the
        # loss). Year 4: need 41.574384 against 58, shortfall 16.425616, taxed at 25%.
        year3 = _after_tax(27.1728) - _after_tax(27.1728 - 29.2408)
        assert year3 == pytest.approx(22.4476)
        tail = year3 / 1.331 + 16.425616 * 0.75 / 1.4641
        assert im.value(inputs).pv_tail_shortfall == pytest.approx(tail)

    def test_tail_tax_when_the_shortfall_exceeds_full_use_income(self):
        # Nothing committed in the horizon; 90 in year 3. Mutant: a full tax shield on the
        # whole shortfall.
        inputs = im.DcfInputs(
            **dict(_REVIEW, nol=0.0, committed_firm=(0.0, 0.0, 90.0), committed_conditional=())
        )
        # need 54.3456, shortfall 35.6544 against full-use income of 27.1728: the first
        # 27.1728 saves tax at 25%, the rest is a loss with no refund
        cost = _after_tax(27.1728) - _after_tax(27.1728 - 35.6544)
        assert cost == pytest.approx(20.3796 + 8.4816)
        assert cost != pytest.approx(35.6544 * 0.75)
        assert im.value(inputs).pv_tail_shortfall == pytest.approx(cost / 1.331)

    def test_tail_honors_the_cap_on_compute_need(self):
        # A 70% margin leaves 30% of revenue for all costs, below the 50% compute share, so
        # need is capped in every year. Mutant: the tail without the cap, where need of
        # 59.466 would exceed the 50 committed and leave no shortfall.
        inputs = im.DcfInputs(
            revenue=100.0,
            operating_margin=0.70,
            high_growth=0.10,
            high_years=1,
            horizon=2,
            target_margin=0.70,
            margin_years=2,
            sales_to_capital=2.0,
            tax_rate=0.25,
            cost_of_capital=0.10,
            terminal_growth=0.02,
            compute_ratio=0.50,
            committed_firm=(44.0, 20.0, 50.0),
        )
        y1, _ = _statement_rows(inputs)
        # year 1: revenue 110, room 33, need capped at 33 against 44, shortfall 11
        assert y1["capped"] and y1["compute_need"] == pytest.approx(33.0)
        assert y1["shortfall"] == pytest.approx(11.0)
        # year 3: revenue 116.6 x 1.02 = 118.932, room and capped need 35.6796 against 50
        shortfall = 50.0 - 0.30 * 118.932
        assert shortfall == pytest.approx(14.3204)
        assert im.value(inputs).pv_tail_shortfall == pytest.approx(shortfall * 0.75 / 1.331)

    def test_claim_discounts_on_a_drifting_cost_of_capital(self):
        # Mature rate 8%: 10% in year 1, 8% in year 2 and after. Mutant: every payment at the
        # initial 10%.
        inputs = im.DcfInputs(**dict(_REVIEW, mature_cost_of_capital=0.08))
        assert im.cost_of_capital_path(inputs) == pytest.approx([0.10, 0.08])
        claim = im.commitment_claim(inputs, discount_rate=0.06)
        pv_c = 75 / 1.1 + 50 / (1.1 * 1.08) + 70 / (1.1 * 1.08**2) + 58 / (1.1 * 1.08**3)
        pv_d = 75 / 1.06 + 50 / 1.06**2 + 70 / 1.06**3 + 58 / 1.06**4
        assert claim.pv_at_cost_of_capital == pytest.approx(pv_c)
        assert claim.pv_at_cost_of_capital != pytest.approx(
            75 / 1.1 + 50 / 1.21 + 70 / 1.331 + 58 / 1.4641
        )
        assert claim.pv_at_discount_rate == pytest.approx(pv_d)
        # split: the rate effect, and 10% x (1 - 50%) of the payments' value for failure
        assert claim.rate_effect == pytest.approx(pv_c - pv_d)
        assert claim.failure_effect == pytest.approx(-0.05 * pv_c)
        assert claim.adjustment == pytest.approx(claim.rate_effect + claim.failure_effect)
        assert claim.equity_debt_like == pytest.approx(
            im.value(inputs).equity_value + pv_c - pv_d - 0.05 * pv_c
        )

    @pytest.mark.parametrize(
        "inputs",
        [
            im.DcfInputs(**_REVIEW),
            im.DcfInputs(**dict(_REVIEW, committed_firm=(70.0, 60.0, 60.0, 58.0))),
            im.DcfInputs(**dict(_REVIEW, target_compute_ratio=0.30)),
            im.DcfInputs(**dict(_REVIEW, nol=0.0, committed_firm=(0.0, 0.0, 90.0))),
            _committed(firm=(10.0,) * 10 + (300.0,) * 5, conditional=()),
            _committed(firm=(10.0,) * 10 + (300.0,) * 5, conditional=(), terminal_roic=0.15),
            _committed(firm=(150.0,) * 16, target_compute_ratio=0.35, **_STRESSED),
            _committed(target_margin=0.70, firm=(400.0,) * 14),
            _committed(operating_margin=-0.20, target_margin=-0.05, firm=(0.0,) * 10 + (400.0,)),
            _committed(firm=(300.0,) * 8, conditional=()),
        ],
        ids=[
            "review",
            "horizon-shortfall",
            "target-share",
            "mixed-tax",
            "tail",
            "tail-roic",
            "stressed",
            "capped",
            "loss-margin",
            "ends-in-horizon",
        ],
    )
    def test_explicit_years_then_gordon_reproduce_operating_value(self, inputs):
        # The Gordon value at the horizon less the tail sum equals projecting each committed
        # year after the horizon and starting the Gordon value after the last of them.
        assert _explicit_operating(inputs) == pytest.approx(
            im.value(inputs).operating_value, rel=1e-12, abs=1e-9
        )


class TestReinvestmentFloor:
    """``committed_capital`` floors reinvestment at committed capital."""

    @pytest.mark.parametrize("overrides", [{}, _STRESSED], ids=["base", "stressed"])
    def test_floor_off_is_identical(self, overrides):
        plain = _base(**overrides)
        assert plain.committed_capital == ()
        # an all-zero schedule commits nothing, so nothing moves
        zeros = replace(plain, committed_capital=(0.0,) * 12)
        assert im.value(zeros) == im.value(plain)
        assert im.project(zeros).equals(im.project(plain))
        assert im.project(zeros).equals(_old_project(plain))
        rows = _statement_rows(replace(zeros, compute_ratio=0.5))
        assert all(r["committed_capital"] == 0.0 and r["reinvestment_floor"] == 0.0 for r in rows)
        assert im.floor_excess(plain) == [0.0] * plain.horizon

    def test_hand_case_where_the_floor_binds_in_one_year(self):
        # TestHandComputedCase reinvests 10 and 6.6. Committed capital of 5 and 9: the model's
        # 10 is above 5 in year 1; in year 2 the floor of 9 replaces 6.6, so FCFF falls by 2.4
        inputs = im.DcfInputs(**dict(TestHandComputedCase.INPUTS, committed_capital=(5.0, 9.0)))
        p1, p2 = im.project(inputs).iter_rows(named=True)
        assert p1["reinvestment"] == pytest.approx(10.0) and p1["fcff"] == pytest.approx(3.5)
        assert p2["reinvestment"] == pytest.approx(9.0)
        assert p2["fcff"] == pytest.approx(19.98 - 9.0)
        assert im.floor_excess(inputs) == pytest.approx([0.0, 2.4])
        v = im.value(inputs)
        # the terminal value reinvests on its own rule: unchanged
        assert v.terminal_value == pytest.approx(203.796, abs=1e-9)
        pv = 3.5 / 1.1 + 10.98 / 1.21
        assert v.pv_fcff == pytest.approx(pv)
        operating = pv + 203.796 / 1.21
        assert v.operating_value == pytest.approx(operating)
        assert v.equity_value == pytest.approx(0.95 * operating + 10.0 - 5.0)
        # the statements show the floor and its excess
        s1, s2 = _statement_rows(replace(inputs, compute_ratio=0.4))
        assert (s1["committed_capital"], s1["reinvestment_floor"]) == (5.0, 0.0)
        assert s2["committed_capital"] == 9.0
        assert s2["reinvestment_floor"] == pytest.approx(2.4)
        assert s2["reinvestment"] - s2["reinvestment_floor"] == pytest.approx(6.6)

    def test_a_falling_revenue_releases_capital_only_where_nothing_is_committed(self):
        # revenue shrinks 10% a year at first; the model reinvests a negative amount
        plain = _base(high_growth=-0.10)
        floored = replace(plain, committed_capital=(0.0, 3.0))
        model = im.project(plain).get_column("reinvestment").to_list()
        assert model[0] < 0 and model[1] < 0
        got = im.project(floored).get_column("reinvestment").to_list()
        assert got[0] == model[0]  # zero committed: the release stands
        assert got[1] == 3.0  # committed capital is paid even as revenue falls
        assert got[2:] == model[2:]

    def test_equity_non_increasing_as_committed_capital_rises(self):
        for inputs in (_base(), _committed(**_STRESSED)):
            values = [
                im.value(
                    replace(inputs, committed_capital=(0.0, 20.0 * k, 20.0 * k, 5.0 * k))
                ).equity_value
                for k in range(11)
            ]
            assert all(b <= a + 1e-12 * abs(a) for a, b in zip(values, values[1:], strict=False))
            assert values[-1] < values[0]

    def test_capital_after_the_horizon_changes_nothing(self):
        plain = _base()
        late = replace(plain, committed_capital=(0.0,) * 10 + (500.0,) * 3)
        assert im.value(late) == im.value(plain)
        assert late.capital_after_horizon == 1500.0
        assert plain.capital_after_horizon == 0.0

    def test_a_floor_late_in_the_horizon_binds_and_year_10_is_inside_it(self):
        # capital of 30 in year 8 and 25 in year 10, above the model's 19.17 and 11.78, then
        # 500 a year in years 11 to 13
        plain = _base()
        model = im.project(plain).get_column("reinvestment").to_list()
        late = replace(plain, committed_capital=(0.0,) * 7 + (30.0, 0.0, 25.0) + (500.0,) * 3)
        excess = im.floor_excess(late)
        assert excess[7] == pytest.approx(30.0 - model[7]) and excess[7] > 10.0
        assert excess[9] == pytest.approx(25.0 - model[9]) and excess[9] > 13.0
        assert [x for i, x in enumerate(excess) if i not in (7, 9)] == [0.0] * 8
        got = im.project(late).get_column("reinvestment").to_list()
        assert got[7] == 30.0 and got[9] == 25.0
        # year 10 is inside the horizon: only years 11 to 13 are after it
        assert late.capital_after_horizon == 1500.0
        assert im.value(late).equity_value < im.value(plain).equity_value
        # the terminal value reinvests on its own rule
        assert im.value(late).terminal_value == im.value(plain).terminal_value

    def test_inputs_stay_hashable_and_validated(self):
        listed = _base(committed_capital=[0, 20])
        assert listed.committed_capital == (0.0, 20.0)
        same = _base(committed_capital=(0.0, 20.0))
        assert listed == same and hash(listed) == hash(same)
        assert listed.capital_floor(2) == 20.0 and listed.capital_floor(3) == 0.0
        # no compute ratio is needed for a capital floor
        assert listed.compute_ratio is None
        for bad, message in (
            ((-1.0,), "finite amounts"),
            (("5",), "real numbers"),
            ("5", "sequence"),
        ):
            with pytest.raises(ValueError, match=message):
                _base(committed_capital=bad)
        table = im.scenario_table(listed, {"a": {}})
        assert "committed_capital" not in table.columns

    @pytest.mark.parametrize("field", ["high_growth", "target_margin", "cost_of_capital"])
    def test_solver_round_trips_with_a_floor(self, field):
        inputs = _committed(committed_capital=(0.0, 60.0, 60.0))
        assert sum(im.floor_excess(inputs)) > 0
        target = im.value(inputs).equity_value
        x = im.solve(inputs, target_equity=target, field=field)
        assert x == pytest.approx(getattr(inputs, field), abs=1e-6)


class TestTwoRootSolve:
    """Growth that destroys value, with a schedule that binds at low growth: two roots.

    A 10% target margin with $1 of capital per $1 of new revenue cannot cover a 10% cost of
    capital, so without commitments equity falls as growth rises. Take-or-pay commitments
    of 80 a year for five years cost most at low growth, where the revenue path uses least
    of them, so with them equity first rises with growth and then falls, and a target of 20
    is reached twice. The two roots, 0.0805866737 and 0.2602977680, were found with the
    review's independent first-principles model and a bisection of its own.

    ``solve`` returns the root nearest the solved field's own value in the inputs: the
    smallest move from the author's assumption that reproduces the price. That keeps the
    answer on the same side of the hump as the assumption and continuous as the price moves;
    a value-destroying root is reported, not hidden, when it is the nearer one.
    """

    INPUTS = dict(
        target_margin=0.10,
        mature_cost_of_capital=0.10,
        sales_to_capital=1.0,
        compute_ratio=0.5,
        committed_firm=(80.0,) * 5,
    )
    LOW, HIGH = 0.0805866737, 0.2602977680

    def test_two_roots_and_the_nearest_is_returned(self):
        inputs = _base(**self.INPUTS)
        plain = replace(inputs, committed_firm=())
        grid = [0.05 * i for i in range(13)]
        without = [im.value(replace(plain, high_growth=g)).equity_value for g in grid]
        assert all(b < a for a, b in zip(without, without[1:], strict=False))
        with_ = [im.value(replace(inputs, high_growth=g)).equity_value for g in grid]
        peak = with_.index(max(with_))
        assert 0 < peak < len(grid) - 1 and max(with_) > 20.0
        for root in (self.LOW, self.HIGH):
            equity = im.value(replace(inputs, high_growth=root)).equity_value
            assert equity == pytest.approx(20.0, abs=1e-6)
        # the inputs' own growth of 20% is nearer the higher root
        assert inputs.high_growth == 0.20
        assert im.solve(inputs, target_equity=20.0) == pytest.approx(self.HIGH, abs=1e-8)
        # an assumption of 5% growth gives the lower one
        low = replace(inputs, high_growth=0.05)
        assert im.solve(low, target_equity=20.0) == pytest.approx(self.LOW, abs=1e-8)
        # without the schedule there is one root, beyond the higher one
        single = im.solve(plain, target_equity=20.0)
        assert single > self.HIGH
