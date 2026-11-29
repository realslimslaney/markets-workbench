"""Pricing a chain: implied volatility, greeks, term structure and summary."""

from __future__ import annotations

import math
import warnings
from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest

from markets_workbench import provenance
from markets_workbench.fixed_income.curve import SpotCurve
from markets_workbench.options import chains, pricing
from markets_workbench.options.snapshot import ChainSnapshot, empty_chain
from markets_workbench.options import synthetic as fx


def _with_frame(snap: ChainSnapshot, frame: pl.DataFrame) -> ChainSnapshot:
    return replace(snap, frame=frame)


# ---------------------------------------------------------------------------- enrich
def test_enrich_recovers_the_smile_and_flags_out_of_the_money():
    frame = chains.enrich(fx.snapshot(), rate=fx.RATE).frame
    assert set(chains.ENRICHED_COLUMNS) <= set(frame.columns)
    # Far out-of-the-money short-dated contracts are worth a cent or less in the fixture:
    # no bid, or a spread wider than half the mid, so their quotes are not usable.
    assert frame.filter(pl.col("usable")).height > 0.85 * frame.height
    for row in frame.filter(pl.col("usable")).iter_rows(named=True):
        expected = fx.smile(math.log(row["strike"] / row["forward"]), row["years"])
        assert row["iv"] == pytest.approx(expected, abs=1e-7)
        assert row["otm"] == (
            (row["right"] == "call" and row["strike"] >= row["forward"])
            or (row["right"] == "put" and row["strike"] < row["forward"])
        )


def test_call_and_put_share_the_strike_iv_and_satisfy_parity():
    frame = chains.enrich(fx.snapshot(), rate=fx.RATE).frame
    pair = frame.filter((pl.col("strike") == 90.0) & (pl.col("expiry") == fx.expiries()[1]))
    assert pair.get_column("strike_iv").n_unique() == 1
    assert pair.get_column("gamma").n_unique() == 1
    call, put = pair.sort("right").iter_rows(named=True)
    # delta_call - delta_put = e^(-qT), here q = 0.
    assert call["delta"] - put["delta"] == pytest.approx(1.0)


def test_enrich_without_a_two_sided_quote_gives_no_iv():
    snap = fx.snapshot()
    frame = snap.frame.with_columns(
        pl.when(pl.col("strike") == 100.0).then(0.0).otherwise(pl.col("bid")).alias("bid")
    )
    at_100 = chains.enrich(_with_frame(snap, frame), rate=fx.RATE).frame.filter(
        pl.col("strike") == 100.0
    )
    assert at_100.get_column("mid").null_count() == at_100.height
    assert at_100.get_column("iv").null_count() == at_100.height


def test_enrich_drops_expired_contracts_and_takes_a_rate_function():
    snap = fx.snapshot()
    expired = snap.frame.head(2).with_columns(pl.lit(date(2026, 11, 1)).alias("expiry"))
    priced = chains.enrich(
        _with_frame(snap, pl.concat([snap.frame, expired])), rate=lambda t: 0.03 + 0.01 * t
    )
    assert priced.frame.get_column("expiry").min() > date(2026, 11, 18)
    rates = priced.frame.group_by("expiry").agg(pl.col("rate").first(), pl.col("years").first())
    for row in rates.iter_rows(named=True):
        assert row["rate"] == pytest.approx(0.03 + 0.01 * row["years"])


def test_parity_recovers_a_known_dividend_yield():
    snap = fx.snapshot()
    frame = snap.frame
    t = [pricing.year_fraction(fx.FETCHED, e) for e in frame.get_column("expiry").to_list()]
    prices = pricing.bsm_price(
        fx.SPOT,
        frame.get_column("strike").to_numpy(),
        t,
        fx.RATE,
        0.02,
        0.4,
        (frame.get_column("right") == "call").to_numpy(),
    )
    frame = frame.with_columns(pl.Series("bid", prices * 0.99), pl.Series("ask", prices * 1.01))
    priced = chains.enrich(_with_frame(snap, frame), rate=fx.RATE, dividend_yield="parity")
    assert priced.frame.get_column("dividend_yield").to_numpy() == pytest.approx(0.02, abs=1e-9)


def test_parity_without_a_pair_falls_back_to_zero():
    snap = fx.snapshot()
    month = fx.expiries()[1]
    # The 30-day expiry loses every put quote, so it has no call-put pair.
    frame = snap.frame.filter(~((pl.col("expiry") == month) & (pl.col("right") == "put")))
    priced = chains.enrich(_with_frame(snap, frame), rate=fx.RATE, dividend_yield="parity")
    q = priced.frame.filter(pl.col("expiry") == month).get_column("dividend_yield")
    assert q.to_list() == [0.0] * q.len()


def test_a_noisy_chain_prices_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        priced = chains.enrich(fx.noisy_snapshot(), rate=fx.RATE)
        term = chains.term_structure(priced)
    assert term.height == len(fx.NOISY_DAYS)
    assert priced.frame.get_column("iv").drop_nulls().len() > 0.6 * priced.frame.height
    # Wide quotes stay near the smile: every expiry's ATM IV within a few points of it.
    for row in term.iter_rows(named=True):
        assert row["atm_iv"] == pytest.approx(0.45 - 0.05 * row["days"] / 365, abs=0.05)


def test_rate_from_curve():
    assert chains.rate_from_curve(None) == pricing.DEFAULT_RATE
    assert chains.rate_from_curve(None, 0.05) == 0.05
    spots = SpotCurve(date(2026, 11, 17), (1 / 12, 0.25, 1.0), (0.04, 0.042, 0.044), "fred")
    rate = chains.rate_from_curve(spots)
    assert rate(0.25) == pytest.approx(pricing.continuous_rate(0.042))
    # Shorter than a day reads the curve at one day, which is flat below one month.
    assert rate(0.0) == pytest.approx(pricing.continuous_rate(0.04))


# ---------------------------------------------------------------------------- term structure
def test_term_structure_and_summary():
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    term = chains.term_structure(priced)
    assert term.schema == pl.Schema(chains.TERM_SCHEMA)
    assert term.get_column("expiry").to_list() == fx.expiries()
    for row in term.iter_rows(named=True):
        # At the forward the smile is 0.45 - 0.05 T; linear interpolation in
        # log-moneyness between the two nearest strikes adds a little curvature.
        assert row["atm_iv"] == pytest.approx(0.45 - 0.05 * row["days"] / 365, abs=0.004)
        # Downward skew: 25-delta puts are richer than calls.
        assert row["risk_reversal_25d"] < 0
        assert row["one_sd_move_pct"] == pytest.approx(row["atm_iv"] * math.sqrt(row["days"] / 365))
        # The straddle runs about 0.8 of the one-standard-deviation move.
        assert row["expected_move_pct"] / row["one_sd_move_pct"] == pytest.approx(0.8, abs=0.05)
        assert row["call_oi"] == 100 * len(fx.STRIKES)
        assert row["put_oi"] == 120 * len(fx.STRIKES)
        assert row["parity_q"] == pytest.approx(0.0, abs=1e-6)

    head = chains.summary(priced, term)
    assert set(head) == set(chains.SUMMARY_SCHEMA)
    assert head["expiries"] == 3 and head["contracts"] == 2 * 3 * len(fx.STRIKES)
    assert head["put_call_oi"] == pytest.approx(1.2)
    assert head["front_expiry"] == fx.expiries()[0]
    assert 0.40 < head["atm_iv_30d"] < 0.46


def test_straddle_is_centered_on_the_forward():
    # A high rate puts the forward of the 91-day expiry well above the spot of 100.
    priced = chains.enrich(fx.snapshot(), rate=0.40)
    term = chains.term_structure(priced)
    quarter = priced.frame.filter(pl.col("expiry") == fx.expiries()[2])
    forward = quarter.item(0, "forward")
    assert forward > 107.5
    strike = 110.0 if abs(110 - forward) < abs(105 - forward) else 105.0
    mids = quarter.filter(pl.col("strike") == strike).get_column("mid").sum()
    assert term.item(2, "straddle") == pytest.approx(mids)


def test_constant_maturity_interpolates_total_variance():
    term = pl.DataFrame({"days": [10.0, 50.0], "atm_iv": [0.6, 0.4]})
    w = 0.6**2 * 10 + (0.4**2 * 50 - 0.6**2 * 10) * (30 - 10) / 40
    assert chains.constant_maturity_iv(term, 30) == pytest.approx(math.sqrt(w / 30))
    assert chains.constant_maturity_iv(term, 5) == 0.6
    assert chains.constant_maturity_iv(term, 90) == 0.4
    assert chains.constant_maturity_iv(term.clear(), 30) is None


def test_nearest_and_default_expiries():
    term = chains.term_structure(chains.enrich(fx.snapshot(), rate=fx.RATE))
    week, month, quarter = fx.expiries()
    assert chains.nearest_expiry(term, 30) == month
    assert chains.nearest_expiry(term, 1000) == quarter
    assert chains.default_expiries(term) == [week, month, quarter]
    # An expiry without an ATM IV is never picked.
    blank = term.with_columns(
        pl.when(pl.col("expiry") == month).then(None).otherwise(pl.col("atm_iv")).alias("atm_iv")
    )
    assert chains.nearest_expiry(blank, 30) != month
    assert chains.nearest_expiry(blank.clear(), 30) is None


def test_empty_chain_enriches_and_summarizes_cleanly():
    snap = ChainSnapshot("TEST", empty_chain(), 50.0, fx.FETCHED, 0.1, "yfinance")
    priced = chains.enrich(snap)
    assert priced.frame.is_empty() and set(chains.ENRICHED_COLUMNS) <= set(priced.frame.columns)
    term = chains.term_structure(priced)
    assert term.is_empty()
    head = chains.summary(priced, term)
    assert head["atm_iv_30d"] is None and head["put_call_oi"] is None


def test_option_sources_are_restricted():
    frame = fx.chain_frame()
    for source in ("yfinance", "schwab", "opra"):
        with pytest.raises(provenance.ProvenanceError):
            provenance.assert_publishable(frame.with_columns(pl.lit(source).alias("source")))


def test_numpy_inputs_broadcast_with_the_call_flags():
    prices = pricing.bsm_price(np.array([90.0, 110.0]), 100, 0.5, 0.03, 0.0, 0.3, [True, False])
    assert prices.shape == (2,)


def test_a_duplicated_contract_is_priced_once():
    snap = fx.snapshot()
    doubled = _with_frame(snap, pl.concat([snap.frame, snap.frame]))
    once = chains.enrich(snap, rate=fx.RATE)
    twice = chains.enrich(doubled, rate=fx.RATE)
    assert twice.frame.height == once.frame.height
    assert chains.term_structure(twice).equals(chains.term_structure(once))


def test_an_expiry_without_puts_sums_to_zero_not_null():
    # Polars sums an empty or all-null group to 0.0, so a side with no contracts or no
    # open interest reads as zero (this pins it).
    snap = fx.snapshot()
    week = fx.expiries()[0]
    frame = snap.frame.filter(~((pl.col("expiry") == week) & (pl.col("right") == "put")))
    frame = frame.with_columns(
        pl.when(pl.col("expiry") == fx.expiries()[1])
        .then(None)
        .otherwise(pl.col("open_interest"))
        .alias("open_interest")
    )
    term = chains.term_structure(chains.enrich(_with_frame(snap, frame), rate=fx.RATE))
    first, second = term.row(0, named=True), term.row(1, named=True)
    assert (first["put_volume"], first["put_oi"]) == (0.0, 0.0)
    assert (second["call_oi"], second["put_oi"]) == (0.0, 0.0)
    head = chains.summary(chains.enrich(_with_frame(snap, frame), rate=fx.RATE), term)
    assert head["put_call_volume"] is not None


def test_only_usable_quotes_get_an_implied_volatility():
    snap = fx.snapshot()
    month, strike = fx.expiries()[1], 100.0
    wide = (pl.col("expiry") == month) & (pl.col("strike") == strike) & (pl.col("right") == "call")
    frame = snap.frame.with_columns(
        pl.when(wide).then(pl.col("last") * 0.4).otherwise(pl.col("bid")).alias("bid"),
        pl.when(wide).then(pl.col("last") * 1.6).otherwise(pl.col("ask")).alias("ask"),
    )
    row = chains.enrich(_with_frame(snap, frame), rate=fx.RATE).frame.filter(wide).row(0, named=True)
    assert row["mid"] is not None and row["spread_pct"] == pytest.approx(1.2)
    assert row["usable"] is False and row["iv"] is None
