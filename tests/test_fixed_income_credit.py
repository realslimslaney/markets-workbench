"""Synthetic hand arithmetic for optional issuer credit."""

from __future__ import annotations

import polars as pl
import pytest

from markets_workbench.fixed_income.synthetic import scores
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import credit as c


def test_credit_ratios_and_peer_selection():
    frame = c.credit_frame(scores())
    row = frame.filter(pl.col("ticker") == "ABC").row(0, named=True)
    # 100/10=10, 80/10=8, 60/300=.2, 300/(300+700)=.3, 300/330-1=-.090909.
    assert [
        row[k]
        for k in (
            "interest_coverage",
            "ebit_coverage",
            "fcf_to_debt",
            "debt_to_capital",
            "debt_change_1y",
        )
    ] == pytest.approx([10, 8, 0.2, 0.3, -0.0909090909])
    compared = c.credit_comparison(scores(), "ABC")
    own = compared.filter(pl.col("factor") == "interest_coverage").row(0, named=True)
    assert own["peer_count"] == 3
    assert own["peer_median"] == 8
    assert own["gap"] == 2
    assert own["percentile"] == pytest.approx(2 / 3 * 100)
    assert own["percentile_favorable"] == own["percentile"]
    leverage = compared.filter(pl.col("factor") == "net_debt_to_ebitda").row(0, named=True)
    # Same-period leverage is 250/EBITDA: peers 5, 3.125, 2.0833 versus issuer 2.5.
    assert leverage["percentile"] == pytest.approx(100 / 3)
    assert leverage["percentile_favorable"] == pytest.approx(200 / 3)
    assert c.issuer_view(scores(), "abc").metrics["interest_coverage"] == 10


def test_missing_zero_and_string_inputs():
    frame = scores().with_columns(
        pl.lit("0").alias("interest_expense_fy"), pl.col("total_debt_fye").cast(pl.String)
    )
    assert c.credit_frame(frame)["interest_coverage"].null_count() == frame.height
    assert c.credit_frame(frame)["fcf_to_debt"][0] == pytest.approx(0.2)
    assert c.credit_frame(pl.DataFrame()).is_empty()
    single = scores().head(1)
    comparison = c.credit_comparison(single, "ABC")
    assert comparison["peer_count"].sum() == 0
    assert comparison["percentile"].null_count() == len(c.CREDIT_FACTORS)
    with pytest.raises(ValueError, match="not in"):
        c.credit_comparison(scores(), "MISSING")
    with pytest.raises(ValueError, match="median or mean"):
        c.credit_comparison(scores(), "ABC", stat="mode")


def test_indicative_grids_and_consistency():
    defaults = bc.load_defaults(bc.default_path())
    assert c.implied_bucket_from_leverage(2.5, defaults["leverage_max"]) == "A"
    assert c.implied_bucket_from_leverage(3, defaults["leverage_max"]) == "BBB"
    assert c.implied_bucket_from_leverage(7, defaults["leverage_max"]) == "CCC"
    assert c.implied_bucket_from_leverage(None, defaults["leverage_max"]) is None
    assert c.implied_bucket_from_coverage(10, defaults["coverage_min"]) == "A"
    assert c.implied_bucket_from_coverage(4, defaults["coverage_min"]) == "BB"
    indices = {"A": 80, "BBB": 116, "BB": 200}
    assert c.implied_bucket_from_spread(150, indices) == "BBB"
    assert c.implied_bucket_from_spread(170, indices) == "BB"
    frame = c.rating_consistency(
        bucket="BBB",
        g_spread_bp=150,
        oas_by_bucket=indices,
        leverage=2.5,
        coverage=10,
        tolerance_bp=25,
        leverage_max=defaults["leverage_max"],
        coverage_min=defaults["coverage_min"],
    )
    assert frame.height == 3
    assert "wide by 34 bp" in frame["reading"][0]
    assert frame["consistent"].to_list() == [False, False, False]


def test_fiscal_leverage_replaces_unreported_current_debt_and_preserves_missing_data():
    rows = (
        scores()
        .head(1)
        .with_columns(
            pl.lit(0.0).alias("total_debt"),
            pl.lit("none_reported").alias("debt_source"),
            pl.lit(-0.0944).alias("net_debt_to_ebitda"),
            pl.lit(158.15).alias("total_debt_fye"),
            pl.lit(19.05).alias("cash_fye"),
            pl.lit(47.61).alias("ebitda_fy"),
        )
    )
    # (158.15 - 19.05) / 47.61 = 2.921655..., regardless of the current frames zero.
    value = c.credit_frame(rows)["net_debt_to_ebitda"][0]
    assert value == pytest.approx(139.1 / 47.61)
    defaults = bc.load_defaults(bc.default_path())
    assert c.implied_bucket_from_leverage(value, defaults["leverage_max"]) == "BBB"
    for field in ("total_debt_fye", "cash_fye", "ebitda_fy"):
        missing = rows.with_columns(pl.lit(None).alias(field))
        assert c.credit_frame(missing)["net_debt_to_ebitda"][0] is None
    net_cash = rows.with_columns(pl.lit(0).alias("total_debt_fye"))
    assert c.credit_frame(net_cash)["net_debt_to_ebitda"][0] == pytest.approx(-19.05 / 47.61)


def test_fiscal_leverage_does_not_require_a_screen_ratio():
    # (300 - 50) / 100 = 2.5 from fiscal-year inputs even without a scored ratio.
    assert c.credit_frame(scores().drop("net_debt_to_ebitda"))["net_debt_to_ebitda"][0] == 2.5
