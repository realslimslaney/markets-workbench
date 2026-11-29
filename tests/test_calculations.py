"""Tests for the ratio and DuPont expressions in calculations (hand-computed, no network)."""

import polars as pl
import pytest

from markets_workbench.calculations import (
    asset_turnover,
    average_balance,
    dupont_five_step,
    dupont_three_step,
    equity_multiplier,
    safe_ratio,
    weighted_mean,
    weighted_share,
)


def _company(**overrides) -> pl.DataFrame:
    """One fiscal year: NI 60, EBT 80, EBIT 100, revenue 580, assets 1000/900, equity 500/450."""
    row = {
        "net_income": 60.0,
        "pretax_income": 80.0,
        "ebit": 100.0,
        "revenue": 580.0,
        "assets": 1000.0,
        "assets_prior": 900.0,
        "equity": 500.0,
        "equity_prior": 450.0,
    }
    row.update(overrides)
    return pl.DataFrame([row], schema={k: pl.Float64 for k in row})


def _five_step(df: pl.DataFrame, suffix: str = "") -> dict:
    c = pl.col
    exprs = dupont_five_step(
        net_income=c("net_income"),
        pretax_income=c("pretax_income"),
        ebit=c("ebit"),
        revenue=c("revenue"),
        assets=average_balance(c("assets"), c("assets_prior")),
        equity=average_balance(c("equity"), c("equity_prior")),
        suffix=suffix,
    )
    return df.select(exprs).row(0, named=True)


def test_safe_ratio_nulls_non_positive_denominators():
    df = pl.DataFrame({"n": [10.0, 10.0, 10.0, 10.0], "d": [4.0, 0.0, -5.0, None]})
    out = df.select(safe_ratio(pl.col("n"), pl.col("d")).alias("r"))["r"].to_list()
    assert out == [2.5, None, None, None]


def test_average_balance_requires_both_balances():
    df = pl.DataFrame({"cur": [1000.0, 1000.0], "prior": [900.0, None]})
    out = df.select(average_balance(pl.col("cur"), pl.col("prior")).alias("a"))["a"].to_list()
    assert out == [950.0, None]


def test_average_balance_ending_fallback_never_crosses_zero():
    # both positive, crosses zero, missing prior, ending negative, ending missing
    df = pl.DataFrame(
        {"cur": [1000.0, 500.0, 500.0, -100.0, None], "prior": [900.0, -400.0, None, 450.0, 900.0]}
    )
    avg = average_balance(pl.col("cur"), pl.col("prior"), ending_fallback=True)
    assert df.select(avg.alias("a"))["a"].to_list() == [950.0, 500.0, 500.0, -100.0, None]


def test_turnover_and_multiplier_on_average_balances():
    df = _company()
    c = pl.col
    row = df.select(
        asset_turnover(c("revenue"), average_balance(c("assets"), c("assets_prior"))),
        equity_multiplier(
            average_balance(c("assets"), c("assets_prior")),
            average_balance(c("equity"), c("equity_prior")),
        ),
    ).row(0, named=True)
    assert row["asset_turnover"] == pytest.approx(580 / 950)
    assert row["equity_multiplier"] == pytest.approx(950 / 475)


def test_five_step_hand_computed_and_multiplies_back_to_roe():
    row = _five_step(_company())
    assert row["tax_burden"] == pytest.approx(0.75)
    assert row["interest_burden"] == pytest.approx(0.8)
    assert row["ebit_margin"] == pytest.approx(100 / 580)
    assert row["net_margin"] == pytest.approx(60 / 580)
    assert row["asset_turnover"] == pytest.approx(580 / 950)
    assert row["equity_multiplier"] == pytest.approx(2.0)
    assert row["roe"] == pytest.approx(60 / 475)
    five = (
        row["tax_burden"]
        * row["interest_burden"]
        * row["ebit_margin"]
        * row["asset_turnover"]
        * row["equity_multiplier"]
    )
    assert five == pytest.approx(row["roe"])
    margin = row["tax_burden"] * row["interest_burden"] * row["ebit_margin"]
    assert margin == pytest.approx(row["net_margin"])


def test_three_step_matches_five_step_and_reconciles():
    c = pl.col
    row = (
        _company()
        .select(
            dupont_three_step(
                net_income=c("net_income"),
                revenue=c("revenue"),
                assets=average_balance(c("assets"), c("assets_prior")),
                equity=average_balance(c("equity"), c("equity_prior")),
            )
        )
        .row(0, named=True)
    )
    assert list(row) == ["net_margin", "asset_turnover", "equity_multiplier", "roe"]
    product = row["net_margin"] * row["asset_turnover"] * row["equity_multiplier"]
    assert product == pytest.approx(row["roe"]) and row["roe"] == pytest.approx(60 / 475)


def test_interest_burden_exceeds_one_when_other_income_beats_interest():
    # Costco FY2026 shape: pretax income above operating income.
    row = _five_step(_company(pretax_income=104.8, net_income=78.9))
    assert row["interest_burden"] == pytest.approx(1.048)


def test_pretax_loss_nulls_tax_burden_but_keeps_roe():
    row = _five_step(_company(pretax_income=-10.0, net_income=-12.0))
    assert row["tax_burden"] is None
    assert row["interest_burden"] == pytest.approx(-0.1)
    assert row["roe"] == pytest.approx(-12 / 475)


def test_non_positive_equity_or_revenue_and_missing_prior_give_nulls():
    negative_equity = _five_step(_company(equity=-100.0, equity_prior=-50.0))
    assert negative_equity["equity_multiplier"] is None and negative_equity["roe"] is None
    assert negative_equity["asset_turnover"] == pytest.approx(580 / 950)

    no_revenue = _five_step(_company(revenue=0.0))
    assert no_revenue["ebit_margin"] is None and no_revenue["net_margin"] is None

    no_prior = _five_step(_company(assets_prior=None, equity_prior=None))
    assert no_prior["asset_turnover"] is None
    assert no_prior["equity_multiplier"] is None and no_prior["roe"] is None
    assert no_prior["tax_burden"] == pytest.approx(0.75)


def _portfolio() -> pl.DataFrame:
    """Four holdings: durations 2, 6, missing and 10 on market values 100, 300, 50 and 0."""
    return pl.DataFrame(
        {
            "group": ["a", "a", "a", "b"],
            "duration": [2.0, 6.0, None, 10.0],
            "mv": [100.0, 300.0, 50.0, 0.0],
            "private": [False, True, None, True],
        }
    )


def test_weighted_mean_counts_only_rows_with_value_and_weight():
    out = (
        _portfolio()
        .group_by("group", maintain_order=True)
        .agg(weighted_mean(pl.col("duration"), pl.col("mv")).alias("duration"))
    )
    # (2 x 100 + 6 x 300) / 400 = 5.0; the holding without a duration is left out of the base
    assert out.row(0, named=True)["duration"] == pytest.approx(5.0)
    assert out.row(1, named=True)["duration"] is None  # weight sum zero


def test_weighted_share_keeps_unknown_flags_in_the_base():
    out = (
        _portfolio()
        .group_by("group", maintain_order=True)
        .agg(weighted_share(pl.col("private"), pl.col("mv")).alias("private_share"))
    )
    assert out.row(0, named=True)["private_share"] == pytest.approx(300 / 450)
    assert out.row(1, named=True)["private_share"] is None  # total weight zero


def test_suffix_applies_to_every_column():
    row = _five_step(_company(), suffix="_fy")
    assert set(row) == {
        "tax_burden_fy",
        "interest_burden_fy",
        "ebit_margin_fy",
        "net_margin_fy",
        "asset_turnover_fy",
        "equity_multiplier_fy",
        "roe_fy",
    }
