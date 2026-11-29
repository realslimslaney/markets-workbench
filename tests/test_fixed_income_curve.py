"""Synthetic Treasury and ICE fixtures; no test calls FRED."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from markets_workbench import fred, provenance
from markets_workbench.fixed_income import curve as c

AS_OF = date(2026, 11, 6)


def flat(rate=0.04):
    return c.par_curve_from_dict(
        {1 / 12: rate, 0.25: rate, 0.5: rate, 1: rate, 10: rate, 30: rate}, AS_OF
    )


def observations():
    rows = []
    for sid, value in [("DGS1MO", 3.0), ("DGS1", 3.5), ("DGS5", 4.0), ("DGS10", 4.2)]:
        rows.extend(
            [
                {"date": AS_OF - timedelta(days=2), "series": sid, "value": value},
                {"date": AS_OF, "series": sid, "value": None if sid == "DGS5" else value + 0.1},
                {"date": AS_OF + timedelta(days=2), "series": sid, "value": value + 2},
            ]
        )
    return pl.DataFrame(rows, schema=fred.FRED_SERIES_SCHEMA)


def test_observations_pick_latest_available_per_tenor():
    result = c.par_curve_from_frame(observations(), AS_OF)
    assert result.as_of == AS_OF
    assert result.par_yield(5) == 0.04  # Latest on the requested day is null, use earlier 4%.
    assert result.par_yield(10) == pytest.approx(0.043)
    assert result.source == "fred"
    assert c.par_curve_from_frame(observations().filter(pl.col("series") != "DGS10"), AS_OF) is None
    assert c.par_curve_from_frame(pl.DataFrame(), AS_OF) is None
    assert c.par_curve_from_frame(observations(), AS_OF - timedelta(days=3)) is None
    assert c.par_curve_from_frame(observations()).as_of == AS_OF + timedelta(days=2)


def test_par_interpolation_and_flat_endpoints():
    par = c.par_curve_from_dict({1 / 12: 0.03, 5: 0.04, 7: 0.042, 30: 0.045}, AS_OF)
    assert par.par_yield(6) == pytest.approx(0.041)  # Halfway from 4.0% to 4.2%.
    assert par.par_yield(40) == 0.045
    assert par.par_yield(0.01) == 0.03
    assert par.frame()["source"].unique().to_list() == ["user"]


def test_flat_bootstrap_and_shift():
    spots = c.bootstrap_spots(flat())
    assert spots.spots == pytest.approx([0.04] * 62, abs=1e-10)
    # Four semiannual discounts at 2% per period.
    assert spots.discount_factor(2) == pytest.approx(1.02**-4)
    assert spots.shifted(0.001).spots == pytest.approx([0.041] * 62)
    assert spots.spot(0.001) == pytest.approx(0.04)
    assert spots.spot(40) == pytest.approx(0.04)
    assert spots.discount_factor(0) == 1
    assert spots.frame().height == 62


def test_nonflat_bootstrap_reprices_par_bonds():
    par = c.par_curve_from_dict({0.5: 0.02, 1: 0.03, 1.5: 0.04, 10: 0.04, 30: 0.04}, AS_OF)
    spots = c.bootstrap_spots(par)
    # DF1=100/101; DF2=(100-1.5*DF1)/101.5; DF3=(100-2*(DF1+DF2))/102.
    assert [spots.spot(t) for t in (0.5, 1, 1.5)] == pytest.approx(
        [0.02, 0.0300758, 0.040270], abs=2e-6
    )
    for k in (1, 2, 3, 10, 60):
        coupon = 100 * par.par_yield(k / 2) / 2
        pv = coupon * sum(spots.discount_factor(j / 2) for j in range(1, k + 1))
        pv += 100 * spots.discount_factor(k / 2)
        assert pv == pytest.approx(100, abs=1e-9)


@pytest.mark.parametrize(
    "ratings,expected",
    [
        (("Baa2", "BBB"), "BBB"),
        (("A3", "BBB+"), "BBB"),
        (("A2", "BBB", "A"), "A"),
        (("Caa1",), "CCC"),
        (("", "", ""), None),
        (("Aaa", "AA-", "AAA"), "AAA"),
        (("", "CC", "B+"), "CCC"),
    ],
)
def test_rating_mapping_and_composite(ratings, expected):
    assert c.rating_bucket(*ratings) == expected


def test_treasury_fetch_is_fixture_only(monkeypatch):
    def fetch(ids):
        assert ids == list(c.TREASURY_SERIES)
        return observations()

    monkeypatch.setattr(fred, "get_fred_series", fetch)
    assert c.fetch_treasury_curve(AS_OF).source == "fred"
    monkeypatch.setattr(
        fred, "get_fred_series", lambda ids: pl.DataFrame(schema=fred.FRED_SERIES_SCHEMA)
    )
    assert c.fetch_treasury_curve(AS_OF) is None

    def fail(ids):
        raise OSError("offline")

    monkeypatch.setattr(fred, "get_fred_series", fail)
    assert c.fetch_treasury_curve(AS_OF) is None
    result = c.fetch_oas_history("BBB")
    assert result.is_empty() and result.schema == c.OAS_SCHEMA


def test_oas_percent_conversion_and_restricted_source(monkeypatch):
    def fetch(ids):
        assert ids == [c.OAS_SERIES["BBB"]]
        return pl.DataFrame(
            {"date": [AS_OF], "series": ids, "value": [1.16]}, schema=fred.FRED_SERIES_SCHEMA
        )

    monkeypatch.setattr(fred, "get_fred_series", fetch)
    result = c.fetch_oas_history("BBB")
    assert result["oas_bp"].to_list() == pytest.approx([116])  # 1.16 percent = 116 bp.
    assert result.schema == c.OAS_SCHEMA
    with pytest.raises(ValueError):
        provenance.assert_publishable(result)


def test_oas_trailing_window_and_latest_only_override():
    rows = [
        {
            "date": AS_OF - timedelta(days=399 - i),
            "bucket": "BBB",
            "oas_bp": 76.1 + i / 10,
            "source": c.SOURCE_OAS,
        }
        for i in range(400)
    ]
    history = pl.DataFrame(rows, schema=c.OAS_SCHEMA)
    stats = c.oas_statistics(history, AS_OF)
    assert stats.latest_bp == pytest.approx(116)
    assert stats.low_12m_bp == pytest.approx(79.6)  # Exclude day -365, keep 365 rows.
    assert stats.high_12m_bp == pytest.approx(116)
    assert stats.median_12m_bp == pytest.approx((79.6 + 116) / 2)
    assert stats.percentile_12m == pytest.approx(364 / 365 * 100)
    overridden = c.oas_statistics(history, AS_OF, latest_override_bp=130)
    assert overridden.latest_bp == 130
    assert overridden.percentile_12m == stats.percentile_12m
    assert overridden.median_12m_bp == stats.median_12m_bp
    missing = c.oas_statistics(pl.DataFrame(schema=c.OAS_SCHEMA), AS_OF)
    assert missing.latest_bp is missing.high_12m_bp is missing.percentile_12m is None
    assert missing.source == "fred_restricted"
    assert c.oas_statistics(history, AS_OF - timedelta(days=500)).latest_bp is None


def test_bad_curves_and_ratings():
    for nodes in (
        {1: 0.04},
        {1: 0.04, 2: 0.04, 3: 0.04, 4: 0.04},
        {0: 0.04, 1: 0.04, 10: 0.04, 30: 0.04},
    ):
        with pytest.raises(ValueError):
            c.par_curve_from_dict(nodes, AS_OF)
    with pytest.raises(ValueError):
        c.rating_bucket("unknown")
    with pytest.raises(ValueError):
        c.SpotCurve(AS_OF, (1, 0.5), (0.03, 0.04), "user")
    with pytest.raises(ValueError):
        c.bootstrap_spots(flat()).discount_factor(1, spread=-3)
