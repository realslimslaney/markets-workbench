"""Option chain loaders on faked yfinance and Schwab responses, no network."""

from __future__ import annotations

import builtins
import json
import os
import stat
import time
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import polars as pl
import pytest

from markets_workbench.options import schwab, sources, yahoo
from markets_workbench.options.snapshot import CHAIN_SCHEMA, ChainUnavailable


# ---------------------------------------------------------------------------- yfinance
class _FakeTicker:
    def __init__(self, symbol, expiries=("2026-12-18",)):
        self.options = expiries
        self.fast_info = {"last_price": 101.0}

    def option_chain(self, expiry):
        calls = pd.DataFrame(
            [
                {
                    "contractSymbol": "X261218C00100000",
                    "lastTradeDate": pd.Timestamp("2026-11-18 20:59", tz="UTC"),
                    "strike": 100.0,
                    "lastPrice": 6.1,
                    "bid": 6.0,
                    "ask": 6.4,
                    "volume": 12.0,
                    "openInterest": 300,
                    "impliedVolatility": 0.52,
                },
                {
                    # Never traded: yfinance gives NaT for the trade time.
                    "contractSymbol": "X261218C00105000",
                    "lastTradeDate": pd.NaT,
                    "strike": 105.0,
                    "lastPrice": 0.0,
                    "bid": 3.9,
                    "ask": 4.3,
                    "volume": float("nan"),
                    "openInterest": 0,
                    "impliedVolatility": 0.51,
                },
            ]
        )
        puts = pd.DataFrame(
            [
                {
                    "contractSymbol": "X261218P00100000",
                    "lastTradeDate": pd.Timestamp("2026-11-18 20:58", tz="UTC"),
                    "strike": 100.0,
                    "lastPrice": 4.9,
                    "bid": 4.8,
                    "ask": 5.2,
                    "volume": float("nan"),
                    "openInterest": 200,
                    "impliedVolatility": 0.50,
                }
            ]
        )
        return SimpleNamespace(calls=calls, puts=puts, underlying={"regularMarketPrice": 100.5})


@pytest.fixture
def fake_yahoo(monkeypatch):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", _FakeTicker)
    monkeypatch.setattr(yahoo, "_throttle", lambda: None)


def test_yfinance_chain_maps_columns(fake_yahoo):
    snap = yahoo.chain("x")
    assert snap.ticker == "X" and snap.underlying == 100.5 and snap.source == "yfinance"
    assert snap.frame.schema == pl.Schema(CHAIN_SCHEMA)
    call = snap.frame.filter(pl.col("right") == "call").row(0, named=True)
    assert (call["bid"], call["ask"], call["open_interest"], call["source_iv"]) == (
        6.0,
        6.4,
        300.0,
        0.52,
    )
    assert call["source_delta"] is None  # Yahoo gives no greeks
    assert snap.frame.filter(pl.col("right") == "put").item(0, "volume") is None
    assert snap.latest_quote == datetime(2026, 11, 18, 20, 59, tzinfo=UTC)
    untraded = snap.frame.filter(pl.col("strike") == 105.0).row(0, named=True)
    assert untraded["quote_time"] is None and untraded["bid"] == 3.9
    assert snap.load_seconds >= 0 and snap.label == "yfinance"


def test_yfinance_chain_with_no_expiries_is_unavailable(monkeypatch, fake_yahoo):
    import yfinance

    monkeypatch.setattr(yfinance, "Ticker", lambda s: _FakeTicker(s, expiries=()))
    with pytest.raises(ChainUnavailable, match="XYZ"):
        yahoo.chain("XYZ")


def test_get_chain_dispatches_and_rejects_an_unknown_source(fake_yahoo):
    assert sources.get_chain("x", "yfinance").source == "yfinance"
    with pytest.raises(ValueError, match="unknown options source"):
        sources.get_chain("X", "bloomberg")


# ---------------------------------------------------------------------------- Schwab
SCHWAB_PAYLOAD = {
    "symbol": "X",
    "status": "SUCCESS",
    "underlyingPrice": 100.4,
    "underlying": {"last": 100.5, "mark": 100.45},
    "callExpDateMap": {
        "2026-12-18:30": {
            "100.0": [
                {
                    "putCall": "CALL",
                    "symbol": "X     261218C00100000",
                    "bid": 6.0,
                    "ask": 6.4,
                    "last": 6.1,
                    "totalVolume": 12,
                    "openInterest": 300,
                    "volatility": 52.0,
                    "delta": 0.55,
                    "gamma": 0.02,
                    "theta": -0.08,
                    "vega": 0.12,
                    "rho": 0.04,
                    "quoteTimeInLong": 1795035540000,
                    "strikePrice": 100.0,
                }
            ]
        }
    },
    "putExpDateMap": {
        "2026-12-18:30": {
            "100.0": [
                {
                    "putCall": "PUT",
                    "symbol": "X     261218P00100000",
                    "bid": 4.8,
                    "ask": 5.2,
                    "last": 4.9,
                    "totalVolume": 3,
                    "openInterest": 200,
                    "volatility": -999.0,
                    "delta": -0.45,
                    "gamma": 0.02,
                    "theta": -0.07,
                    "vega": 0.12,
                    "rho": -999.0,
                    "quoteTimeInLong": 1795035480000,
                    "strikePrice": 100.0,
                }
            ]
        }
    },
}


def test_parse_schwab_chain_units_and_missing_markers():
    rows, underlying = schwab.parse_chain(SCHWAB_PAYLOAD, "X")
    frame = pl.DataFrame(rows, schema=CHAIN_SCHEMA)
    assert underlying == 100.5 and frame.height == 2
    call = frame.filter(pl.col("right") == "call").row(0, named=True)
    assert call["source_iv"] == pytest.approx(0.52)
    assert call["source_delta"] == 0.55 and call["expiry"] == date(2026, 12, 18)
    put = frame.filter(pl.col("right") == "put").row(0, named=True)
    assert put["source_iv"] is None and put["source_rho"] is None and put["source"] == "schwab"


def test_parse_schwab_failed_status_is_empty():
    assert schwab.parse_chain({"status": "FAILED"}, "X") == ([], None)


class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)

    def json(self):
        return self._payload


class _FakeClient:
    Options = SimpleNamespace(Type=SimpleNamespace(STANDARD="S"))

    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def get_option_chain(self, symbol, include_underlying_quote=None, option_type=None):
        assert include_underlying_quote is True
        assert option_type == "S"  # standard contracts only
        return _FakeResponse(self.payload, self.status)


def test_schwab_chain_with_a_client():
    snap = schwab.chain("x", schwab_client=_FakeClient(SCHWAB_PAYLOAD))
    assert snap.source == "schwab" and snap.frame.height == 2 and snap.underlying == 100.5
    assert snap.label == "Schwab"


def test_schwab_chain_empty_and_unauthorized():
    with pytest.raises(ChainUnavailable):
        schwab.chain("XYZ", schwab_client=_FakeClient({"status": "SUCCESS"}))
    with pytest.raises(schwab.SchwabAuthNeeded):
        schwab.chain("X", schwab_client=_FakeClient({}, status=401))


def test_schwab_client_needs_credentials_and_a_fresh_token(monkeypatch, tmp_path):
    token = tmp_path / "token.json"
    monkeypatch.setattr(schwab.utils, "get_env", lambda name: None)
    with pytest.raises(schwab.SchwabAuthNeeded, match="SCHWAB_APP_KEY"):
        schwab.client(token)

    monkeypatch.setattr(schwab.utils, "get_env", lambda name: "x")
    with pytest.raises(schwab.SchwabAuthNeeded, match="No Schwab token"):
        schwab.client(token)

    token.write_text(json.dumps({"creation_timestamp": time.time() - 8 * 86400, "token": {}}))
    with pytest.raises(schwab.SchwabAuthNeeded, match="days old"):
        schwab.client(token)
    assert schwab.token_age_seconds(token) > 7 * 86400


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_the_schwab_token_is_readable_by_its_owner_only(monkeypatch, tmp_path):
    token = tmp_path / "schwab" / "token.json"
    monkeypatch.setattr(schwab.utils, "get_env", lambda name: "x")

    class FakeAuth:
        @staticmethod
        def client_from_login_flow(key, secret, callback, path):
            Path(path).write_text(json.dumps({"creation_timestamp": time.time(), "token": {}}))

        @staticmethod
        def client_from_token_file(path, key, secret):
            return "client"

    monkeypatch.setattr(schwab, "_auth", lambda: FakeAuth)
    monkeypatch.setattr(schwab, "token_path", lambda: token)  # the default location
    schwab.login(token)
    assert stat.S_IMODE(token.stat().st_mode) == 0o600
    assert stat.S_IMODE(token.parent.stat().st_mode) == 0o700
    token.chmod(0o644)  # a token saved before the check existed
    assert schwab.client(token) == "client"
    assert stat.S_IMODE(token.stat().st_mode) == 0o600

    # A token kept in another folder is restricted, but that folder is left as it was.
    shared = tmp_path / "shared"
    shared.mkdir(mode=0o755)
    shared.chmod(0o755)
    schwab.login(shared / "token.json")
    assert stat.S_IMODE((shared / "token.json").stat().st_mode) == 0o600
    assert stat.S_IMODE(shared.stat().st_mode) == 0o755


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits")
def test_a_login_over_a_readable_token_never_leaves_it_readable(monkeypatch, tmp_path):
    """schwab-py writes into an existing token with its old mode, so a 0644 token must be
    restricted before the write, and again when the login fails after writing."""
    token = tmp_path / "schwab" / "token.json"
    token.parent.mkdir()
    token.write_text("{}")
    token.chmod(0o644)
    monkeypatch.setattr(schwab.utils, "get_env", lambda name: "x")
    modes_at_write: list[int] = []

    class FailingAuth:
        @staticmethod
        def client_from_login_flow(key, secret, callback, path):
            modes_at_write.append(stat.S_IMODE(Path(path).stat().st_mode))
            Path(path).write_text("{}")
            raise RuntimeError("login failed after writing")

    monkeypatch.setattr(schwab, "_auth", lambda: FailingAuth)
    monkeypatch.setattr(schwab, "token_path", lambda: token)
    with pytest.raises(RuntimeError, match="after writing"):
        schwab.login(token)
    assert modes_at_write == [0o600]
    assert stat.S_IMODE(token.stat().st_mode) == 0o600


def test_schwab_without_the_extra_installed_points_to_it(monkeypatch, tmp_path):
    token = tmp_path / "token.json"
    token.write_text(json.dumps({"creation_timestamp": time.time(), "token": {}}))
    monkeypatch.setattr(schwab.utils, "get_env", lambda name: "x")
    real_import = builtins.__import__

    def no_schwab(name, *args, **kwargs):
        if name == "schwab" or name.startswith("schwab."):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_schwab)
    with pytest.raises(schwab.SchwabAuthNeeded, match="--extra schwab"):
        schwab.client(token)


def test_parse_schwab_chain_drops_mini_and_non_standard_contracts():
    payload = json.loads(json.dumps(SCHWAB_PAYLOAD))
    contracts = payload["callExpDateMap"]["2026-12-18:30"]["100.0"]
    standard = contracts[0]
    contracts += [
        {**standard, "symbol": "X1    261218C00100000", "bid": 1.0, "nonStandard": True},
        {**standard, "symbol": "X     261218C00100000M", "bid": 0.6, "isMini": True},
    ]
    rows, _ = schwab.parse_chain(payload, "X")
    calls = [r for r in rows if r["right"] == "call"]
    assert len(calls) == 1 and calls[0]["bid"] == 6.0


def test_an_unusable_treasury_curve_falls_back_to_none(monkeypatch):
    from markets_workbench.fixed_income import curve

    par = curve.par_curve_from_dict({0.25: 0.04, 1: 0.041, 2: 0.042, 10: 0.045}, date(2026, 11, 17))
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda as_of=None: par)

    def broken(_par):
        raise ValueError("par curve implies a non-positive discount factor at 10.0 years")

    monkeypatch.setattr(curve, "bootstrap_spots", broken)
    assert sources.treasury_spots() is None


def test_each_curve_load_rereads_the_disk_cache_not_the_first_memo(monkeypatch):
    """The page's six-hour cache would otherwise refetch into FRED's never-expiring memo
    and keep the curve the process first loaded."""
    from markets_workbench import fred
    from markets_workbench.fixed_income import curve

    order: list[str] = []
    monkeypatch.setattr(fred, "forget_fred_series", lambda ids: order.append(f"forget {sorted(ids)}"))
    monkeypatch.setattr(
        curve, "fetch_treasury_curve", lambda as_of=None: order.append("fetch") or None
    )
    assert sources.treasury_spots() is None
    assert order == [f"forget {sorted(curve.TREASURY_SERIES)}", "fetch"]
