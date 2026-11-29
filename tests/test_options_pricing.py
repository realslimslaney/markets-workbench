"""Black-Scholes-Merton prices, greeks and implied volatility against textbook values."""

from __future__ import annotations

import math
import warnings
from datetime import UTC, date, datetime

import numpy as np
import pytest

from markets_workbench.options import pricing

# Textbook case: S = K = 100, r = 5%, q = 0, sigma = 20%, T = 1.
ATM = dict(s=100.0, k=100.0, t=1.0, r=0.05, q=0.0, sigma=0.20)


def test_textbook_prices():
    call, put = pricing.bsm_price(**ATM, is_call=[True, False])
    assert call == pytest.approx(10.4506, abs=1e-4)
    assert put == pytest.approx(5.5735, abs=1e-4)


def test_hull_example():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5.
    call, put = pricing.bsm_price(42, 40, 0.5, 0.10, 0.0, 0.20, [True, False])
    assert call == pytest.approx(4.76, abs=0.005)
    assert put == pytest.approx(0.81, abs=0.005)


def test_put_call_parity_with_dividend_yield():
    s, k, t, r, q, sigma = 120.0, 100.0, 0.75, 0.03, 0.02, 0.35
    call, put = pricing.bsm_price(s, k, t, r, q, sigma, [True, False])
    assert call - put == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-10)


def test_textbook_greeks_and_units():
    g = pricing.greeks(**ATM, is_call=[True, False])
    assert g["delta"][0] == pytest.approx(0.6368, abs=1e-4)
    assert g["delta"][1] == pytest.approx(-0.3632, abs=1e-4)
    assert g["gamma"] == pytest.approx([0.0188, 0.0188], abs=1e-4)
    # Vega per volatility point: 37.52 per unit of sigma.
    assert g["vega"][0] == pytest.approx(0.3752, abs=1e-4)
    # Theta per calendar day: -6.414 per year.
    assert g["theta"][0] * 365 == pytest.approx(-6.414, abs=1e-3)
    # Rho per rate point: 53.23 per unit of r.
    assert g["rho"][0] == pytest.approx(0.5323, abs=1e-4)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_greeks_match_finite_differences(is_call, q):
    s, k, t, r, sigma = 105.0, 100.0, 0.4, 0.045, 0.5
    g = pricing.greeks(s, k, t, r, q, sigma, is_call)

    def price(**kw):
        args = dict(s=s, k=k, t=t, r=r, q=q, sigma=sigma) | kw
        return float(pricing.bsm_price(**args, is_call=is_call))

    h = 1e-3
    assert g["delta"] == pytest.approx((price(s=s + h) - price(s=s - h)) / (2 * h), rel=1e-5)
    gamma = (price(s=s + h) - 2 * price() + price(s=s - h)) / h**2
    assert g["gamma"] == pytest.approx(gamma, rel=1e-3)
    vega = (price(sigma=sigma + h) - price(sigma=sigma - h)) / (2 * h) / 100
    assert g["vega"] == pytest.approx(vega, rel=1e-5)
    # Theta: value change as calendar time passes (T shrinks), per day.
    theta = -(price(t=t + h) - price(t=t - h)) / (2 * h) / 365
    assert g["theta"] == pytest.approx(theta, rel=1e-5)
    rho = (price(r=r + h) - price(r=r - h)) / (2 * h) / 100
    assert g["rho"] == pytest.approx(rho, rel=1e-5)


def _round_trip_case():
    k = np.repeat(np.linspace(40, 250, 15), 4)
    t = np.tile([0.02, 0.25, 1.0, 2.5], 15)
    sigma = 0.15 + 0.6 * np.abs(np.log(k / 100))
    is_call = k >= 100
    price = pricing.bsm_price(100, k, t, 0.04, 0.01, sigma, is_call)
    vega = pricing.greeks(100, k, t, 0.04, 0.01, sigma, is_call)["vega"]
    return k, t, sigma, is_call, price, vega


def test_implied_vol_round_trip_across_strikes_and_maturities():
    k, t, sigma, is_call, price, vega = _round_trip_case()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        solved = pricing.implied_vol(price, 100, k, t, 0.04, 0.01, is_call)
    # The solver stops on a price tolerance, so the volatility error scales with 1/vega:
    # tight where vega is meaningful, looser on the near-worthless far wings.
    error = np.abs(solved - sigma)
    assert (vega > 1e-3).sum() > 40
    assert np.nanmax(error[vega > 1e-3]) < 1e-8
    assert np.nanmax(error[vega > 1e-6]) < 1e-6


def test_bisection_alone_reaches_the_same_answer(monkeypatch):
    k, t, sigma, is_call, price, vega = _round_trip_case()
    newton = pricing.implied_vol(price, 100, k, t, 0.04, 0.01, is_call)
    monkeypatch.setattr(pricing, "NEWTON_STEPS", 0)
    bisected = pricing.implied_vol(price, 100, k, t, 0.04, 0.01, is_call)
    usable = vega > 1e-3
    assert np.nanmax(np.abs(bisected[usable] - newton[usable])) < 1e-8


def test_textbook_implied_vol():
    price = float(pricing.bsm_price(**ATM, is_call=True))
    solved = pricing.implied_vol(price, 100, 100, 1, 0.05, 0, True)
    assert float(solved) == pytest.approx(0.20, abs=1e-10)


def test_implied_vol_is_nan_outside_bounds_and_on_bad_inputs():
    # Below intrinsic on the forward, above the discounted spot, zero time, missing price,
    # negative strike.
    out = pricing.implied_vol(
        [1.0, 200.0, 5.0, np.nan, 5.0], 100, [100, 100, 100, 100, -5], [1, 1, 0, 1, 1], 0.05, 0, True
    )
    assert np.isnan(out).all()


def test_year_fraction_counts_to_four_pm_eastern():
    # 15:00 ET on 2026-11-18 to 16:00 ET on 2026-11-20: two days and an hour.
    as_of = datetime(2026, 11, 18, 20, 0, tzinfo=UTC)
    assert pricing.year_fraction(as_of, date(2026, 11, 20)) * 365 == pytest.approx(2 + 1 / 24)
    assert pricing.year_fraction(as_of, date(2026, 11, 17)) == 0.0
    # A naive time is read as UTC.
    naive = datetime(2026, 11, 18, 20, 0)
    assert pricing.year_fraction(naive, date(2026, 11, 20)) == pricing.year_fraction(
        as_of, date(2026, 11, 20)
    )


def test_continuous_rate_and_parity_yield():
    assert pricing.continuous_rate(0.04) == pytest.approx(2 * math.log(1.02))
    s, k, t, r, q = 100.0, 100.0, 0.5, 0.04, 0.025
    call, put = pricing.bsm_price(s, k, t, r, q, 0.3, [True, False])
    assert pricing.implied_q(call, put, s, k, t, r) == pytest.approx(q, abs=1e-12)
    # Missing quotes, and a put so dear that parity leaves no positive discounted spot.
    assert np.isnan(pricing.implied_q([np.nan, 1.0], [1.0, 500.0], s, k, t, r)).all()
