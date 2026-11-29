"""Synthetic threshold checks for all six neutral driver readings."""

from dataclasses import replace

import polars as pl
import pytest

from markets_workbench.fixed_income import bond_config as bc, credit
from markets_workbench.fixed_income.synthetic import config, history, scores


@pytest.fixture(scope="module")
def baseline():
    return bc.run(config(), scores=scores(), oas_history=history())


def reading(result, driver):
    return result.flags().filter(pl.col("driver") == driver).row(0, named=True)


@pytest.mark.parametrize(
    "gap,expected", [(-26, "tight"), (-25, "in line"), (0, "in line"), (25, "in line"), (26, "wide")]
)
def test_spread_tolerance_includes_boundary_in_both_readings(baseline, gap, expected):
    result = replace(baseline, spreads=replace(baseline.spreads, g_spread=(116 + gap) / 10000))
    assert reading(result, "spread_vs_bucket")["reading"] == expected
    checks = credit.rating_consistency(
        bucket="BBB",
        g_spread_bp=116 + gap,
        oas_by_bucket={"BBB": 116},
        leverage=None,
        coverage=None,
        tolerance_bp=25,
        leverage_max=config().thresholds.leverage_max,
        coverage_min=config().thresholds.coverage_min,
    )
    assert checks["consistent"][0] == (abs(gap) <= 25)


@pytest.mark.parametrize(
    "roll,expected", [(-0.02001, "negative"), (-0.02, "positive"), (0, "positive")]
)
def test_carry_and_roll_zero_boundary(baseline, roll, expected):
    result = replace(
        baseline, horizon=replace(baseline.horizon, income_return=0.02, roll_return=roll)
    )
    assert reading(result, "carry_and_roll")["reading"] == expected


@pytest.mark.parametrize(
    "value,solved,expected",
    [
        (-0.05001, True, "exceeds limit"),
        (-0.05, True, "within limit"),
        (0, True, "within limit"),
        (None, False, "n/a"),
    ],
)
def test_drawdown_boundary_and_unsolved_cells(baseline, value, solved, expected):
    scenarios = baseline.scenarios.with_columns(
        pl.lit(value, dtype=pl.Float64).alias("total_return"), pl.lit(solved).alias("solved")
    )
    assert reading(replace(baseline, scenarios=scenarios), "duration_risk")["reading"] == expected


@pytest.mark.parametrize(
    "falling,debt_change,pct,expected",
    [
        (1, -0.1, 50, "improving"),
        (1, -0.1, 49, "mixed"),
        (0, 0.1, 49, "deteriorating"),
        (0, 0.1, 50, "mixed"),
        (0, 0, 49, "mixed"),
        (1, -0.1, None, "n/a"),
        (None, None, 75, "n/a"),
        (None, 0.1, 49, "deteriorating"),
    ],
)
def test_credit_trend_coverage_boundary_and_missing_peers(
    baseline, falling, debt_change, pct, expected
):
    issuer = replace(
        baseline.issuer,
        metrics={
            **baseline.issuer.metrics,
            "f_leverage_falling": falling,
            "debt_change_1y": debt_change,
        },
        comparison=baseline.issuer.comparison.with_columns(
            pl.lit(pct, dtype=pl.Float64).alias("percentile_favorable")
        ),
    )
    assert reading(replace(baseline, issuer=issuer), "credit_trend")["reading"] == expected


@pytest.mark.parametrize(
    "wide,breakeven,expected",
    [
        (50, 49.99, "does not cover"),
        (50, 50, "covers the 12-month wide"),
        (0, 0, "covers the 12-month wide"),
        (-10, 0, "covers the 12-month wide"),
        (0, -1, "does not cover"),
        (None, 50, "n/a"),
    ],
)
def test_historical_widening_boundary_zero_gap_and_missing_history(
    baseline, wide, breakeven, expected
):
    oas = replace(baseline.oas, latest_bp=100, high_12m_bp=100 + wide if wide is not None else None)
    result = replace(
        baseline, oas=oas, horizon=replace(baseline.horizon, breakeven_spread_widening_bp=breakeven)
    )
    flag = reading(result, "breakeven_widening")
    assert flag["reading"] == expected
    if wide is None or wide <= 0:
        assert flag["value"] is None


@pytest.mark.parametrize(
    "values,expected",
    [
        ([True, True, True], "consistent"),
        ([None, None, None], "n/a"),
        ([True, None, None], "partial data"),
        ([False, True, True], "outside grid"),
    ],
)
def test_rating_consistency_complete_partial_missing_and_failed(baseline, values, expected):
    checks = baseline.consistency.with_columns(
        pl.Series("consistent", values, dtype=pl.Boolean), pl.lit("outside grid").alias("reading")
    )
    assert reading(replace(baseline, consistency=checks), "rating_consistency")["reading"] == expected
