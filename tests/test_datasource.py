"""Tests for the shared datasource plumbing (coercion contract, retry redaction; no network).

The heavier paths (cached_fetch memo/disk/stale behavior, get_json degradation) are
exercised through the modules that use them, such as the FRED tests, which stub at the
module boundary.
"""

import logging
import traceback
from datetime import date, timedelta

import pytest
import requests

from markets_workbench import datasource

KEY = "k" * 31 + "z"  # the shape of a FRED key; built here, never a real one


class TestRetryNeverLeaksTheQueryString:
    """A requests error's text holds the full URL with its query string; an api_key param
    must not reach the raised error, its traceback or the warning cached_fetch logs."""

    @pytest.fixture
    def offline(self, monkeypatch):
        calls = []

        def refuse(url, params=None, headers=None, timeout=None):
            calls.append(params)
            query = "&".join(f"{k}={v}" for k, v in (params or {}).items())
            raise requests.ConnectionError(f"Max retries exceeded with url: /obs?{query}")

        monkeypatch.setattr(requests, "get", refuse)
        monkeypatch.setattr(datasource.time, "sleep", lambda seconds: None)
        return calls

    def test_the_last_connection_error_is_reraised_without_the_key(self, offline):
        with pytest.raises(RuntimeError) as raised:
            datasource._get_with_retry(
                "https://example.test/obs", params={"api_key": KEY}, label="FRED"
            )
        assert len(offline) == 4  # retried before giving up
        message = str(raised.value)
        assert "ConnectionError" in message and "https://example.test/obs" in message
        assert KEY not in message
        assert raised.value.__cause__ is None and raised.value.__suppress_context__
        assert KEY not in "".join(traceback.format_exception(raised.value))

    def test_the_warning_cached_fetch_logs_has_no_key(self, offline, tmp_path, caplog, monkeypatch):
        monkeypatch.setattr(datasource.utils, "get_project_root", lambda: tmp_path)

        def fetch():
            return datasource._get_with_retry(
                "https://example.test/obs", params={"api_key": KEY}, label="FRED"
            )

        with caplog.at_level(logging.WARNING):
            result = datasource.cached_fetch("fred", "obs", timedelta(hours=1), fetch, {})
        assert result is None
        assert "fred fetch failed for obs" in caplog.text and KEY not in caplog.text


class TestToFloat:
    def test_parses_numbers_including_thousands_separators(self):
        assert datasource.to_float("3.352") == 3.352
        assert datasource.to_float(7) == 7.0
        assert datasource.to_float("1,234,567.5") == 1234567.5

    def test_null_tokens_across_providers(self):
        # FiscalData "null", FRED ".", EIA withheld "W" / "--", Census "NA"/"N/A".
        for token in (None, "", "null", ".", "NA", "N/A", "--", "W"):
            assert datasource.to_float(token) is None

    def test_junk_is_none_not_an_exception(self):
        assert datasource.to_float("not-a-number") is None
        assert datasource.to_float(object()) is None


class TestToDate:
    def test_parses_iso_dates_with_whitespace(self):
        assert datasource.to_date("2026-05-31") == date(2026, 5, 31)
        assert datasource.to_date(" 2026-05-31 ") == date(2026, 5, 31)

    def test_junk_is_none_not_an_exception(self):
        assert datasource.to_date(None) is None
        assert datasource.to_date("not-a-date") is None
