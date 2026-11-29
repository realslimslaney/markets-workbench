"""``just doctor``: key status rows, online checks that cost nothing, and no secrets shown."""

from __future__ import annotations

import time
from datetime import date

import polars as pl
import pytest

from markets_workbench import doctor
from markets_workbench.options import schwab


def _env(values):
    return lambda name: values.get(name)


def _row(checks, name):
    return next(c for c in checks if c.name == name)


def test_every_key_missing_is_reported_with_what_it_unlocks(monkeypatch):
    monkeypatch.setattr(schwab, "token_age_seconds", lambda path=None: None)
    checks = doctor.offline_checks(_env({}))
    assert _row(checks, "SEC_EDGAR_USER_AGENT").status == "missing"
    assert _row(checks, "FRED_API_KEY").status == "missing"
    assert _row(checks, "DATABENTO_API_KEY").status == "missing"
    assert "free credit" in _row(checks, "DATABENTO_API_KEY").detail
    assert _row(checks, "SCHWAB_APP_KEY / SECRET").status == "missing"
    assert _row(checks, "yfinance").status == "ok"
    assert all(c.unlocks for c in checks)


def test_user_agent_without_an_email_is_a_warning():
    checks = doctor.offline_checks(_env({"SEC_EDGAR_USER_AGENT": "my-app"}))
    assert _row(checks, "SEC_EDGAR_USER_AGENT").status == "warn"
    checks = doctor.offline_checks(_env({"SEC_EDGAR_USER_AGENT": "Jane jane@example.com"}))
    assert _row(checks, "SEC_EDGAR_USER_AGENT").status == "ok"


def test_a_set_key_shows_only_its_length(monkeypatch):
    monkeypatch.setattr(doctor.databento_prices, "_spent_today", lambda: 0.12)
    key = "db-" + "abc" + "x" * 10 + "nop"  # built at run time: no key-shaped literal
    checks = doctor.offline_checks(_env({"DATABENTO_API_KEY": key}))
    row = _row(checks, "DATABENTO_API_KEY")
    assert row.status == "ok"
    assert key not in row.detail and "abc" not in row.detail and "nop" not in row.detail
    assert f"{len(key)} characters" in row.detail and "spent today $0.12" in row.detail


@pytest.mark.parametrize(
    ("age", "status", "text"),
    [
        (None, "warn", "run `just schwab-login`"),
        (7 * 86400.0, "warn", "expired"),
        (86400.0, "ok", "1.0 days old"),
    ],
)
def test_schwab_token_age(monkeypatch, age, status, text):
    monkeypatch.setattr(schwab, "token_age_seconds", lambda path=None: age)
    env = _env({schwab.APP_KEY_ENV: "key", schwab.APP_SECRET_ENV: "secret"})
    row = _row(doctor.offline_checks(env), "SCHWAB_APP_KEY / SECRET")
    assert row.status == status and text in row.detail


def test_online_checks_use_only_free_calls(monkeypatch):
    from markets_workbench import fred, sec_edgar

    monkeypatch.setattr(sec_edgar, "get_cik_map", lambda: {"ACME": "0000000001"})
    frame = pl.DataFrame(
        {
            "date": [date(2026, 11, 17), date(2026, 11, 18), date(2026, 11, 19)],
            "series": "DGS10",
            "value": [4.1, 4.18, None],  # a holiday: the last non-null value is reported
        }
    )
    monkeypatch.setattr(fred, "get_fred_series", lambda ids: frame)

    class Metadata:
        def list_datasets(self):
            return ["EQUS.SUMMARY", "OPRA.PILLAR"]

        def get_cost(self, *args, **kwargs):  # would be a priced call; must not be used
            raise AssertionError("doctor must not price or buy data")

    class Client:
        metadata = Metadata()

        @property
        def timeseries(self):
            raise AssertionError("doctor must not request market data")

    monkeypatch.setattr(doctor.databento_prices, "_get_client", lambda: Client())
    keys = {"FRED_API_KEY": "k" * 32, "DATABENTO_API_KEY": "db-k"}
    monkeypatch.setattr(doctor.utils, "get_env", lambda name: keys.get(name))
    results = {c.name: c for c in doctor.online_checks()}
    assert results["SEC EDGAR"].status == "ok" and "1 tickers" in results["SEC EDGAR"].detail
    assert results["FRED"].status == "ok" and "4.18% on 2026-11-18" in results["FRED"].detail
    assert results["Databento"].status == "ok" and "2 datasets" in results["Databento"].detail


def test_online_failures_are_reported_not_raised(monkeypatch):
    from markets_workbench import sec_edgar

    def refuse():
        raise OSError("blocked")

    monkeypatch.setattr(sec_edgar, "get_cik_map", refuse)
    monkeypatch.setattr(doctor.utils, "get_env", lambda name: None)
    results = doctor.online_checks()
    assert [c.status for c in results] == ["fail"] and "blocked" in results[0].detail
    # the real fetcher returns an empty map instead of raising
    monkeypatch.setattr(sec_edgar, "get_cik_map", dict)
    results = doctor.online_checks()
    assert [c.status for c in results] == ["fail"] and "SEC_EDGAR_USER_AGENT" in results[0].detail


def test_fred_without_observations_fails_the_check(monkeypatch):
    from markets_workbench import fred, sec_edgar

    monkeypatch.setattr(sec_edgar, "get_cik_map", lambda: {"ACME": "0000000001"})
    monkeypatch.setattr(
        fred, "get_fred_series", lambda ids: pl.DataFrame(schema=fred.FRED_SERIES_SCHEMA)
    )
    monkeypatch.setattr(
        doctor.utils, "get_env", lambda name: "k" * 32 if name == "FRED_API_KEY" else None
    )
    results = {c.name: c for c in doctor.online_checks()}
    assert results["FRED"].status == "fail" and "check the key" in results["FRED"].detail


def test_report_exit_code_follows_online_failures(monkeypatch):
    monkeypatch.setattr(doctor, "offline_checks", lambda env=None: [])
    monkeypatch.setattr(
        doctor, "online_checks", lambda: [doctor.Check("SEC EDGAR", "fail", "down", "")]
    )
    lines, code = doctor.report(online=False)
    assert code == 0 and "Key setup: docs/how-to/get-api-keys.md" in lines
    lines, code = doctor.report(online=True)
    assert code == 1 and any("down" in line for line in lines)


def test_offline_report_makes_no_network_calls(monkeypatch):
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("offline doctor touched the network")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(schwab, "token_age_seconds", lambda path=None: time.time() * 0)
    lines, code = doctor.report()
    assert code == 0 and any("FRED_API_KEY" in line for line in lines)
