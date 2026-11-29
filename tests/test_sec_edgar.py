"""Tests for sec_edgar.py parsing and quarterly XBRL math (synthetic fixtures, no network).

The pure helpers (_facts_to_long, _filings_from_submissions, _profile_from_submissions,
_filing_url) are exercised with hand-built JSON shaped like the EDGAR APIs. Network
functions are covered only for retry/caching behavior with stubbed responses.
"""

import json
import os
import sys
from datetime import date, datetime, timedelta
from types import SimpleNamespace

import polars as pl
import pytest

from markets_workbench import sec_edgar
from markets_workbench.sec_edgar import (
    FILINGS_SCHEMA,
    FRAME_SCHEMA,
    _facts_to_long,
    _filing_url,
    _filings_from_submissions,
    _profile_from_submissions,
    frames_to_long,
)
from markets_workbench.statements import RAW_SCHEMA, derive_statement_metrics


@pytest.fixture(autouse=True)
def _clear_memos():
    sec_edgar._CIK_MAP_MEMO.clear()
    sec_edgar._SUBMISSIONS_MEMO.clear()
    sec_edgar._FACTS_MEMO.clear()
    sec_edgar._FRAMES_MEMO.clear()
    sec_edgar._FILINGS_MEMO.clear()
    yield
    sec_edgar._FILINGS_MEMO.clear()
    sec_edgar._CIK_MAP_MEMO.clear()
    sec_edgar._SUBMISSIONS_MEMO.clear()
    sec_edgar._FACTS_MEMO.clear()
    sec_edgar._FRAMES_MEMO.clear()


def _fact(end, val, *, start=None, filed="2026-01-30", form="10-Q"):
    fact = {"end": end, "val": val, "filed": filed, "form": form}
    if start:
        fact["start"] = start
    return fact


def _company_facts(tags: dict[str, list[dict]], *, unit_overrides: dict[str, str] | None = None):
    units = unit_overrides or {}
    return {
        "facts": {
            "us-gaap": {tag: {"units": {units.get(tag, "USD"): facts}} for tag, facts in tags.items()}
        }
    }


# Calendar-year filer, fiscal 2025. Revenue via the secondary "Revenues" tag (alias
# fallback), discrete Q1-Q3 + FY only (Q4 must come from FY minus interim quarters).
# OCF/capex are YTD-only chains (the real 10-Q cash-flow shape). EPS is discrete-only.
def _fixture_facts():
    return _company_facts(
        {
            "Revenues": [
                _fact("2025-03-31", 100.0, start="2025-01-01"),
                _fact("2025-03-31", 101.0, start="2025-01-01", filed="2026-02-15", form="10-Q/A"),
                _fact("2025-06-30", 110.0, start="2025-04-01"),
                _fact("2025-09-30", 120.0, start="2025-07-01"),
                _fact("2025-12-31", 461.0, start="2025-01-01", form="10-K"),
                _fact("2025-03-31", 999.0, start="2025-01-01", form="8-K"),  # ignored form
            ],
            "NetIncomeLoss": [
                _fact("2025-03-31", 20.0, start="2025-01-01"),
                _fact("2025-06-30", 42.0, start="2025-01-01"),  # H1 YTD
                _fact("2025-09-30", 66.0, start="2025-01-01"),  # 9M YTD
                _fact("2025-12-31", 92.0, start="2025-01-01", form="10-K"),  # FY
                _fact("2025-06-30", 22.0, start="2025-04-01"),  # discrete Q2
            ],
            "EarningsPerShareDiluted": [
                _fact("2025-03-31", 0.50, start="2025-01-01"),
                _fact("2025-06-30", 0.55, start="2025-04-01"),
                _fact("2025-09-30", 0.60, start="2025-07-01"),
                _fact("2025-12-31", 2.30, start="2025-01-01", form="10-K"),
            ],
            "NetCashProvidedByUsedInOperatingActivities": [
                _fact("2025-03-31", 50.0, start="2025-01-01"),
                _fact("2025-06-30", 105.0, start="2025-01-01"),
                _fact("2025-09-30", 165.0, start="2025-01-01"),
                _fact("2025-12-31", 230.0, start="2025-01-01", form="10-K"),
            ],
            "PaymentsToAcquirePropertyPlantAndEquipment": [
                _fact("2025-03-31", 10.0, start="2025-01-01"),
                _fact("2025-06-30", 21.0, start="2025-01-01"),
                _fact("2025-09-30", 33.0, start="2025-01-01"),
                _fact("2025-12-31", 46.0, start="2025-01-01", form="10-K"),
            ],
            "CashAndCashEquivalentsAtCarryingValue": [
                _fact("2024-12-31", 70.0, form="10-K"),  # prior year; outside anchors
                _fact("2025-03-31", 80.0),
                _fact("2025-06-30", 85.0),
                _fact("2025-09-30", 90.0),
                _fact("2025-12-31", 95.0, form="10-K"),
            ],
            "LongTermDebtNoncurrent": [_fact("2025-03-31", 100.0)],
            "LongTermDebtCurrent": [_fact("2025-03-31", 20.0)],
            "ShortTermBorrowings": [_fact("2025-03-31", 5.0)],
            "LongTermDebt": [_fact("2025-09-30", 150.0)],
        },
        unit_overrides={"EarningsPerShareDiluted": "USD/shares"},
    )


def _values(long_frame: pl.DataFrame, item: str) -> dict:
    sub = long_frame.filter(pl.col("item") == item)
    return dict(zip(sub.get_column("period_end").to_list(), sub.get_column("value").to_list()))


def test_quarterly_extraction_covers_the_hard_cases():
    long = _facts_to_long("TEST", _fixture_facts(), freq="quarterly", periods=5)

    assert long.columns == list(RAW_SCHEMA)

    revenue = _values(long, "revenue")
    # Alias fallback used "Revenues"; amendment (filed later) replaced Q1; the 8-K fact
    # was ignored; Q4 derived as FY - (Q1+Q2+Q3) = 461 - 331.
    assert revenue[date(2025, 3, 31)] == 101.0
    assert revenue[date(2025, 12, 31)] == 130.0

    net_income = _values(long, "net_income")
    # Discrete Q1/Q2 direct; Q3 and Q4 from YTD chain diffs (66-42, 92-66).
    assert net_income[date(2025, 6, 30)] == 22.0
    assert net_income[date(2025, 9, 30)] == 24.0
    assert net_income[date(2025, 12, 31)] == 26.0

    ocf = _values(long, "operating_cash_flow")
    assert ocf == {
        date(2025, 3, 31): 50.0,
        date(2025, 6, 30): 55.0,
        date(2025, 9, 30): 60.0,
        date(2025, 12, 31): 65.0,
    }

    capex = _values(long, "capex")
    # YTD-differenced AND negated to match the RAW contract (outflow negative).
    assert capex[date(2025, 12, 31)] == -13.0

    eps = _values(long, "eps_diluted")
    # Not derivable: Q4 EPS is absent, never fabricated by subtraction.
    assert date(2025, 12, 31) not in eps
    assert eps[date(2025, 9, 30)] == 0.60

    cash = _values(long, "cash")
    assert date(2024, 12, 31) not in cash  # instants restricted to duration anchors

    debt = _values(long, "total_debt")
    assert debt[date(2025, 3, 31)] == 125.0  # noncurrent + current + short-term
    assert debt[date(2025, 9, 30)] == 150.0  # combined LongTermDebt tag preferred
    assert date(2025, 6, 30) not in debt  # lone component -> no fabricated total


def test_quarterly_flows_through_derive_statement_metrics():
    long = _facts_to_long("TEST", _fixture_facts(), freq="quarterly", periods=5)
    metrics = derive_statement_metrics(long)
    q4 = metrics.filter(pl.col("period_end") == date(2025, 12, 31)).row(0, named=True)

    assert q4["free_cash_flow"] == 65.0 - 13.0  # capex sign convention preserved
    assert q4["eps_diluted"] is None
    assert abs(q4["net_margin"] - 26.0 / 130.0) < 1e-12


def test_annual_extraction_uses_full_year_durations_only():
    long = _facts_to_long("TEST", _fixture_facts(), freq="annual", periods=4)

    assert _values(long, "revenue") == {date(2025, 12, 31): 461.0}
    assert _values(long, "eps_diluted") == {date(2025, 12, 31): 2.30}
    assert _values(long, "operating_cash_flow") == {date(2025, 12, 31): 230.0}
    # Quarterly balance dates don't leak into the annual frame.
    assert set(_values(long, "cash")) == {date(2025, 12, 31)}


def test_freshest_alias_wins_over_declaration_order():
    # GE case: the preferred contract-revenue tag stopped being filed after 2024,
    # while the generic Revenues tag carries current data. Freshness must win.
    facts = _company_facts(
        {
            "RevenueFromContractWithCustomerExcludingAssessedTax": [
                _fact("2024-03-31", 900.0, start="2024-01-01", filed="2024-04-20"),
            ],
            "Revenues": [
                _fact("2025-03-31", 100.0, start="2025-01-01"),
                _fact("2025-06-30", 110.0, start="2025-04-01"),
            ],
        }
    )
    revenue = _values(_facts_to_long("GE", facts, freq="quarterly", periods=5), "revenue")

    assert revenue[date(2025, 6, 30)] == 110.0
    assert revenue[date(2024, 3, 31)] == 900.0  # the stale alias fills periods the fresh one lacks


def test_ttm_chain_survives_a_tag_change():
    # A managed-care filer's shape: net income to common under the available-to-common tag through Q3
    # 2025 (discrete quarters plus year-to-date), then plain NetIncomeLoss from the
    # FY2025 10-K onward. Q4 2025 must come from FY (new tag) minus nine months (old).
    old, new = "NetIncomeLossAvailableToCommonStockholdersBasic", "NetIncomeLoss"
    facts = _company_facts(
        {
            old: [
                _fact("2025-03-31", 10.0, start="2025-01-01", filed="2025-05-01"),
                _fact("2025-06-30", 11.0, start="2025-04-01", filed="2025-08-01"),
                _fact("2025-06-30", 21.0, start="2025-01-01", filed="2025-08-01"),
                _fact("2025-09-30", 12.0, start="2025-07-01", filed="2025-10-30"),
                _fact("2025-09-30", 33.0, start="2025-01-01", filed="2025-10-30"),
            ],
            new: [
                _fact("2025-12-31", 50.0, start="2025-01-01", filed="2026-02-20", form="10-K"),
                _fact("2026-03-31", 14.0, start="2026-01-01", filed="2026-05-01"),
                _fact("2026-06-30", 15.0, start="2026-04-01", filed="2026-07-30"),
                _fact("2026-06-30", 29.0, start="2026-01-01", filed="2026-07-30"),
            ],
        }
    )
    spec = {"tags": [old, new], "kind": "duration", "unit": "USD", "derivable": True, "negate": False}
    items = {"net_income_common": spec}
    long = _facts_to_long("ABC", facts, freq="quarterly", periods=8, items=items, total_debt=False)
    values = _values(long, "net_income_common")
    assert values == {
        date(2025, 3, 31): 10.0,
        date(2025, 6, 30): 11.0,
        date(2025, 9, 30): 12.0,
        date(2025, 12, 31): 17.0,  # 50 - 33 across the two tags
        date(2026, 3, 31): 14.0,
        date(2026, 6, 30): 15.0,
    }
    coverage = sec_edgar.item_tag_coverage("ABC", facts, items, freq="quarterly")
    assert coverage.item(0, "tag") == f"{new}+{old}"  # freshest first


@pytest.mark.parametrize("freq", ["quarterly", "annual"])
def test_profit_loss_fills_missing_parent_income_for_the_exception(freq):
    start = "2025-10-01" if freq == "quarterly" else "2025-01-01"
    facts = _company_facts(
        {
            "Revenues": [_fact("2025-12-31", 100.0, start=start, form="10-K")],
            "ProfitLoss": [_fact("2025-12-31", 25.0, start=start, form="10-K")],
            # Parent income exists only in stale history, as in one issuer's feed.
            "NetIncomeLoss": [_fact("2019-09-30", 1.0, start="2019-07-01")],
        }
    )
    facts["cik"] = 1730168
    metrics = derive_statement_metrics(_facts_to_long("ABCD", facts, freq=freq, periods=1))
    assert metrics.item(0, "net_income") == 25.0
    assert metrics.item(0, "net_margin") == 0.25


def test_consolidated_income_requires_nci_and_preserves_reported_parent_income():
    facts = _company_facts(
        {
            "ProfitLoss": [
                _fact("2025-03-31", 30.0, start="2025-01-01"),
                _fact("2025-06-30", 65.0, start="2025-01-01"),
                _fact("2025-09-30", 40.0, start="2025-07-01"),
            ],
            "NetIncomeLossAttributableToNoncontrollingInterest": [
                _fact("2025-03-31", 5.0, start="2025-01-01"),
                _fact("2025-06-30", 12.0, start="2025-01-01"),
            ],
            "NetIncomeLoss": [_fact("2025-03-31", 24.0, start="2025-01-01")],
        }
    )
    income = _values(_facts_to_long("TEST", facts, freq="quarterly", periods=5), "net_income")
    assert income == {date(2025, 3, 31): 24.0, date(2025, 6, 30): 28.0}
    # Q3 stays absent: missing minority income is not automatically zero.
    facts["cik"] = 1730168
    income = _values(_facts_to_long("ABCD", facts, freq="quarterly", periods=5), "net_income")
    assert income[date(2025, 6, 30)] == 28.0  # NCI still subtracted for the exception
    assert income[date(2025, 9, 30)] == 40.0


def test_total_debt_combined_tag_and_debtcurrent_no_double_count():
    facts = _company_facts(
        {
            "Revenues": [_fact("2025-03-31", 100.0, start="2025-01-01")],  # duration anchor
            # Combined tag preferred outright.
            "DebtLongtermAndShorttermCombinedAmount": [_fact("2025-03-31", 500.0)],
            "LongTermDebtNoncurrent": [
                _fact("2025-03-31", 999.0),  # ignored: combined tag wins at this end
                _fact("2025-06-30", 300.0),
            ],
            # DebtCurrent already includes short-term borrowings: they must NOT be
            # added again on top of it.
            "DebtCurrent": [_fact("2025-06-30", 40.0)],
            "ShortTermBorrowings": [_fact("2025-06-30", 25.0)],
        }
    )
    # Need a Q2 duration anchor so 2025-06-30 survives the anchor filter.
    facts["facts"]["us-gaap"]["Revenues"]["units"]["USD"].append(
        _fact("2025-06-30", 110.0, start="2025-04-01")
    )
    debt = _values(_facts_to_long("TEST", facts, freq="quarterly", periods=5), "total_debt")

    assert debt[date(2025, 3, 31)] == 500.0
    assert debt[date(2025, 6, 30)] == 340.0  # noncurrent + DebtCurrent, shorts excluded


def test_missing_gross_profit_is_absent_not_zero():
    long = _facts_to_long("BANK", _fixture_facts(), freq="quarterly", periods=5)
    assert long.filter(pl.col("item") == "gross_profit").is_empty()


def test_empty_facts_return_typed_empty_frame():
    out = _facts_to_long("TEST", {}, freq="quarterly", periods=5)
    assert out.is_empty()
    assert out.columns == list(RAW_SCHEMA)

    with pytest.raises(ValueError):
        _facts_to_long("TEST", {}, freq="monthly", periods=5)


def test_statement_items_by_cik_bypass_the_ticker_map(monkeypatch):
    """A filer the ticker map lacks (one that lists only preferred series) is read by its CIK."""
    monkeypatch.setattr(sec_edgar, "get_cik_map", lambda: {"TEST": "0000000042"})
    monkeypatch.setattr(
        sec_edgar, "fetch_company_facts", lambda cik: _fixture_facts() if cik == "0000000042" else {}
    )
    by_cik = sec_edgar.fetch_statement_items_by_cik("PRFD", "0000000042", freq="annual", periods=4)
    assert not by_cik.is_empty() and set(by_cik["ticker"].to_list()) == {"PRFD"}
    assert sec_edgar.fetch_statement_items("PRFD", freq="annual", periods=4).is_empty()
    # the ticker path is the CIK path after the map lookup
    by_ticker = sec_edgar.fetch_statement_items("TEST", freq="annual", periods=4)
    assert by_ticker.drop("ticker").equals(by_cik.drop("ticker"))


def test_filing_url_uses_unpadded_cik_and_dashless_accession():
    url = _filing_url("0009999999", "0009999999-26-000008", "doc-8k.htm")
    assert url == ("https://www.sec.gov/Archives/edgar/data/9999999/000999999926000008/doc-8k.htm")
    # No primary document -> filing index page.
    assert _filing_url("0009999999", "0009999999-26-000008", None).endswith("-index.htm")


def _submissions_fixture():
    return {
        "name": "TEST COMPANY INC",
        "sic": "3674",
        "sicDescription": "Semiconductors & Related Devices",
        "exchanges": ["Nasdaq"],
        "fiscalYearEnd": "1031",
        "stateOfIncorporation": "DE",
        "filings": {
            "recent": {
                "form": ["8-K", "4", "S-8", "10-K/A", "10-Q"],
                "filingDate": ["2026-06-20", "2026-06-15", "2026-06-10", "2026-06-01", "2026-05-20"],
                "accessionNumber": [
                    "0000000001-26-000005",
                    "0000000001-26-000004",
                    "0000000001-26-000003",
                    "0000000001-26-000002",
                    "0000000001-26-000001",
                ],
                "primaryDocument": ["report.htm", "form4.xml", "s8.htm", "tenk.htm", ""],
            }
        },
    }


def test_filings_filter_label_and_limit():
    filings = _filings_from_submissions(
        "TEST", "0000000001", _submissions_fixture(), forms=("8-K", "10-Q", "10-K", "4"), limit=8
    )

    assert filings.columns == list(FILINGS_SCHEMA)
    assert filings.get_column("form").to_list() == ["8-K", "4", "10-K/A", "10-Q"]  # S-8 excluded
    labels = dict(zip(filings.get_column("form").to_list(), filings.get_column("label").to_list()))
    assert labels["4"] == "Insider transaction"
    assert labels["10-K/A"] == "Annual report (amended)"
    assert filings.filter(pl.col("form") == "10-Q").item(0, "url").endswith("-index.htm")

    limited = _filings_from_submissions(
        "TEST", "0000000001", _submissions_fixture(), forms=("8-K", "10-Q", "10-K", "4"), limit=2
    )
    assert limited.height == 2  # newest first

    empty = _filings_from_submissions("TEST", "0000000001", {}, forms=("8-K",), limit=5)
    assert empty.is_empty() and empty.columns == list(FILINGS_SCHEMA)


def test_profile_extraction():
    profile = _profile_from_submissions("TEST", "0000000001", _submissions_fixture())

    assert profile["registrant_name"] == "TEST COMPANY INC"
    assert profile["sic_description"] == "Semiconductors & Related Devices"
    assert profile["exchange"] == "Nasdaq"
    assert profile["fiscal_year_end"] == "1031"

    sparse = _profile_from_submissions("X", "0000000002", {})
    assert sparse["registrant_name"] is None and sparse["ticker"] == "X"


def test_cik_map_parses_zero_padded_and_caches_to_disk(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        sec_edgar,
        "_get_json",
        lambda url, **kw: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}},
    )

    assert sec_edgar.resolve_cik("aapl") == "0000320193"  # padded + case-insensitive
    assert sec_edgar.resolve_cik("^SPX") is None  # non-companies stay unmapped
    assert (tmp_path / ".data" / "edgar" / "company_tickers.json").exists()


class _FakeResponse(SimpleNamespace):
    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self.payload


def test_get_json_retries_transient_errors_without_real_waiting(monkeypatch):
    sleeps: list[float] = []
    monkeypatch.setattr(sec_edgar.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(sec_edgar.time, "monotonic", lambda: 0.0)

    responses = [_FakeResponse(status_code=429), _FakeResponse(status_code=200, payload={"ok": 1})]
    fake_requests = SimpleNamespace(get=lambda url, headers, timeout: responses.pop(0))
    monkeypatch.setitem(sys.modules, "requests", fake_requests)

    assert sec_edgar._get_json("https://example.test/x") == {"ok": 1}
    assert sleeps  # backed off at least once

    always_down = SimpleNamespace(get=lambda url, headers, timeout: _FakeResponse(status_code=503))
    monkeypatch.setitem(sys.modules, "requests", always_down)
    with pytest.raises(RuntimeError, match="failed after"):
        sec_edgar._get_json("https://example.test/y", max_attempts=2)


def test_fetch_functions_memoize_and_degrade(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    calls = {"n": 0}

    def _fake_get_json(url, **kwargs):
        calls["n"] += 1
        return {"name": "MEMO"}

    monkeypatch.setattr(sec_edgar, "_get_json", _fake_get_json)
    assert sec_edgar.fetch_submissions("0000000001")["name"] == "MEMO"
    assert sec_edgar.fetch_submissions("0000000001")["name"] == "MEMO"
    assert calls["n"] == 1  # memoized per build

    broken_calls = {"n": 0}

    def _broken(url, **kwargs):
        broken_calls["n"] += 1
        raise RuntimeError("down")

    monkeypatch.setattr(sec_edgar, "_get_json", _broken)
    assert sec_edgar.fetch_company_facts("0000000002") == {}  # degrades, never raises
    assert sec_edgar.fetch_company_facts("0000000002") == {}
    assert broken_calls["n"] == 1  # a downed endpoint is hit once per build, not per call


def test_facts_disk_cache_survives_process_restart(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(sec_edgar, "_get_json", lambda url, **kw: {"facts": {"cached": 1}})

    assert sec_edgar.fetch_company_facts("0000000001") == {"facts": {"cached": 1}}
    assert (tmp_path / ".data" / "edgar" / "facts_CIK0000000001.json").exists()

    # "next build": memo cleared, a fresh disk copy must be served without a fetch
    sec_edgar._FACTS_MEMO.clear()

    def _boom(url, **kw):
        raise AssertionError("fresh disk cache must not trigger a network fetch")

    monkeypatch.setattr(sec_edgar, "_get_json", _boom)
    assert sec_edgar.fetch_company_facts("0000000001") == {"facts": {"cached": 1}}


def test_expired_disk_cache_refetches_and_stale_serves_on_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    cache_path = tmp_path / ".data" / "edgar" / "submissions_CIK0000000001.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text('{"name": "OLD"}', encoding="utf-8")
    expired = (datetime.now() - timedelta(days=2)).timestamp()
    os.utime(cache_path, (expired, expired))

    monkeypatch.setattr(sec_edgar, "_get_json", lambda url, **kw: {"name": "FRESH"})
    assert sec_edgar.fetch_submissions("0000000001")["name"] == "FRESH"
    assert json.loads(cache_path.read_text(encoding="utf-8"))["name"] == "FRESH"

    # expired copy + failing fetch: serving stale beats serving nothing
    sec_edgar._SUBMISSIONS_MEMO.clear()
    os.utime(cache_path, (expired, expired))

    def _down(url, **kw):
        raise RuntimeError("down")

    monkeypatch.setattr(sec_edgar, "_get_json", _down)
    assert sec_edgar.fetch_submissions("0000000001")["name"] == "FRESH"


# ---------------------------------------------------------------- shares outstanding


def test_shares_outstanding_sums_multiclass_and_prefers_latest(monkeypatch):
    facts = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            # Two classes on the latest cover page: summed.
                            {"end": "2026-03-31", "val": 100, "filed": "2026-04-20", "form": "10-Q"},
                            {"end": "2026-03-31", "val": 50, "filed": "2026-04-20", "form": "10-Q"},
                            # Older period: ignored.
                            {"end": "2025-12-31", "val": 90, "filed": "2026-01-20", "form": "10-K"},
                            # Same end, earlier filing (restated later): ignored.
                            {"end": "2026-03-31", "val": 99, "filed": "2026-04-10", "form": "10-Q"},
                            # Non-report form: ignored.
                            {"end": "2026-06-30", "val": 1, "filed": "2026-07-01", "form": "8-K"},
                        ]
                    }
                }
            }
        }
    }
    monkeypatch.setattr(sec_edgar, "resolve_cik", lambda t: "0000000001")
    monkeypatch.setattr(sec_edgar, "fetch_company_facts", lambda cik: facts)

    assert sec_edgar.get_shares_outstanding("GOOG") == 150.0


def test_shares_outstanding_falls_back_to_gaap_tag(monkeypatch):
    facts = {
        "facts": {
            "us-gaap": {
                "CommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            {"end": "2026-03-31", "val": 500, "filed": "2026-04-20", "form": "10-Q"}
                        ]
                    }
                }
            }
        }
    }
    monkeypatch.setattr(sec_edgar, "resolve_cik", lambda t: "0000000001")
    monkeypatch.setattr(sec_edgar, "fetch_company_facts", lambda cik: facts)

    assert sec_edgar.get_shares_outstanding("AAA") == 500.0


def test_shares_outstanding_none_when_unresolvable(monkeypatch):
    monkeypatch.setattr(sec_edgar, "resolve_cik", lambda t: None)
    assert sec_edgar.get_shares_outstanding("^SPX") is None

    monkeypatch.setattr(sec_edgar, "resolve_cik", lambda t: "0000000001")
    monkeypatch.setattr(sec_edgar, "fetch_company_facts", lambda cik: {})
    assert sec_edgar.get_shares_outstanding("AAA") is None


# ------------------------------------------------------------ extended XBRL items


def _extended_facts():
    """Calendar-year filer with the growth-quality tags layered on the base fixture."""
    facts = _fixture_facts()
    facts["facts"]["us-gaap"].update(
        {
            # Cash-flow YTD chain (the real 10-Q shape): Q2..Q4 must be differenced.
            "ShareBasedCompensation": {
                "units": {
                    "USD": [
                        _fact("2025-03-31", 8.0, start="2025-01-01"),
                        _fact("2025-06-30", 17.0, start="2025-01-01"),
                        _fact("2025-09-30", 27.0, start="2025-01-01"),
                        _fact("2025-12-31", 38.0, start="2025-01-01", form="10-K"),
                        # A lone fact for a period no anchor item reports yet.
                        _fact("2026-03-31", 12.0, start="2026-01-01", filed="2026-04-30"),
                    ]
                }
            },
            # Weighted-average shares: discrete quarters plus FY; Q4 must stay absent.
            "WeightedAverageNumberOfDilutedSharesOutstanding": {
                "units": {
                    "shares": [
                        _fact("2025-03-31", 1000.0, start="2025-01-01"),
                        _fact("2025-06-30", 1010.0, start="2025-04-01"),
                        _fact("2025-09-30", 1020.0, start="2025-07-01"),
                        _fact("2025-12-31", 1015.0, start="2025-01-01", form="10-K"),
                    ]
                }
            },
            "StockholdersEquity": {
                "units": {
                    "USD": [
                        _fact("2024-12-31", 180.0, form="10-K"),  # outside anchors
                        _fact("2025-03-31", 200.0),
                        _fact("2025-12-31", 230.0, form="10-K"),
                    ]
                }
            },
        }
    )
    return facts


def test_extended_items_emitted_without_anchoring():
    long = _facts_to_long("TEST", _extended_facts(), freq="quarterly", periods=5)

    sbc = _values(long, "share_based_compensation")
    assert sbc[date(2025, 6, 30)] == 9.0 and sbc[date(2025, 12, 31)] == 11.0
    # The lone 2026-03-31 SBC fact is not an anchor: it never creates a period.
    assert date(2026, 3, 31) not in sbc
    assert long.get_column("period_end").max() == date(2025, 12, 31)

    shares = _values(long, "diluted_shares")
    assert shares[date(2025, 9, 30)] == 1020.0
    assert date(2025, 12, 31) not in shares  # never derived by subtraction

    equity = _values(long, "stockholders_equity")
    assert equity == {date(2025, 3, 31): 200.0, date(2025, 12, 31): 230.0}

    annual = _facts_to_long("TEST", _extended_facts(), freq="annual", periods=3)
    assert _values(annual, "share_based_compensation") == {date(2025, 12, 31): 38.0}
    assert _values(annual, "diluted_shares") == {date(2025, 12, 31): 1015.0}


def test_utilities_revenue_alias():
    facts = _company_facts(
        {
            "RegulatedAndUnregulatedOperatingRevenue": [
                _fact("2025-03-31", 500.0, start="2025-01-01"),
                _fact("2025-06-30", 520.0, start="2025-04-01"),
            ]
        }
    )
    revenue = _values(_facts_to_long("DEF", facts, freq="quarterly", periods=5), "revenue")
    assert revenue == {date(2025, 3, 31): 500.0, date(2025, 6, 30): 520.0}


# -------------------------------------------------------------------- XBRL frames


def _frame_doc(tag, period, data, *, unit="USD", taxonomy="us-gaap"):
    return {"taxonomy": taxonomy, "tag": tag, "uom": unit, "ccp": period, "data": data}


def test_frames_to_long_normalizes_and_dedupes():
    docs = [
        _frame_doc(
            "Revenues",
            "CY2025",
            [
                {
                    "accn": "a1",
                    "cik": 320193,
                    "entityName": "APPLE",
                    "start": "2024-09-29",
                    "end": "2025-09-27",
                    "val": 400.0,
                },
                {
                    "accn": "a2",
                    "cik": 1652044,
                    "entityName": "ALPHABET",
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                    "val": 350.0,
                },
                {
                    "accn": "a3",
                    "cik": 1,
                    "entityName": "NOVAL",
                    "start": "2025-01-01",
                    "end": "2025-12-31",
                },  # no val: skipped
            ],
        ),
        # Same Apple fiscal year served again under the next calendar frame.
        _frame_doc(
            "Revenues",
            "CY2026",
            [
                {
                    "accn": "a1",
                    "cik": 320193,
                    "entityName": "APPLE",
                    "start": "2024-09-29",
                    "end": "2025-09-27",
                    "val": 400.0,
                },
            ],
        ),
        _frame_doc(
            "Assets",
            "CY2025Q4I",
            [{"accn": "b1", "cik": 320193, "entityName": "APPLE", "end": "2025-12-27", "val": 9.0}],
        ),
        {},  # a failed fetch contributes nothing
    ]
    long = frames_to_long(docs)

    assert long.columns == list(FRAME_SCHEMA)
    assert long.height == 3
    apple_rev = long.filter((pl.col("tag") == "Revenues") & (pl.col("cik") == "0000320193"))
    assert apple_rev.height == 1 and apple_rev.item(0, "frame") == "CY2026"
    assert long.filter(pl.col("tag") == "Assets").item(0, "start") is None
    assert "0001652044" in long.get_column("cik").to_list()  # zero-padded

    empty = frames_to_long([])
    assert empty.is_empty() and empty.columns == list(FRAME_SCHEMA)


def test_fetch_frame_memo_disk_cache_and_stale_serve(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    calls = {"n": 0}

    def _fake(url, **kw):
        calls["n"] += 1
        assert url.endswith("/us-gaap/Revenues/USD/CY2025Q3.json")
        return _frame_doc("Revenues", "CY2025Q3", [])

    monkeypatch.setattr(sec_edgar, "_get_json", _fake)
    doc = sec_edgar.fetch_frame("us-gaap", "Revenues", "USD", "CY2025Q3")
    assert doc["ccp"] == "CY2025Q3"
    assert sec_edgar.fetch_frame("us-gaap", "Revenues", "USD", "CY2025Q3") is doc
    assert calls["n"] == 1
    cache_path = tmp_path / ".data" / "edgar" / "frames" / "us-gaap_Revenues_USD_CY2025Q3.json"
    assert cache_path.exists()

    # Next process: fresh disk copy served without a fetch.
    sec_edgar._FRAMES_MEMO.clear()

    def _boom(url, **kw):
        raise AssertionError("fresh disk cache must not trigger a network fetch")

    monkeypatch.setattr(sec_edgar, "_get_json", _boom)
    assert sec_edgar.fetch_frame("us-gaap", "Revenues", "USD", "CY2025Q3")["ccp"] == "CY2025Q3"

    # Expired copy + failing fetch: stale beats nothing; total failure -> {}.
    sec_edgar._FRAMES_MEMO.clear()
    expired = (datetime.now() - timedelta(days=40)).timestamp()
    os.utime(cache_path, (expired, expired))

    def _down(url, **kw):
        raise RuntimeError("down")

    monkeypatch.setattr(sec_edgar, "_get_json", _down)
    assert sec_edgar.fetch_frame("us-gaap", "Revenues", "USD", "CY2025Q3")["ccp"] == "CY2025Q3"
    assert sec_edgar.fetch_frame("us-gaap", "GrossProfit", "USD", "CY2025Q3") == {}


def test_fetch_frame_treats_404_as_empty_document(monkeypatch, tmp_path):
    import requests

    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)

    def _missing(url, **kw):
        raise requests.HTTPError(response=SimpleNamespace(status_code=404))

    monkeypatch.setattr(sec_edgar, "_get_json", _missing)
    doc = sec_edgar.fetch_frame("us-gaap", "Revenues", "USD", "CY2099Q1")
    assert doc == {"data": []}
    assert (tmp_path / ".data" / "edgar" / "frames" / "us-gaap_Revenues_USD_CY2099Q1.json").exists()


def test_fetch_frames_stacks_documents_and_reports_failures(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    ttls: list[tuple[str, timedelta]] = []

    def _fake(url, **kw):
        if "GrossProfit" in url:
            raise RuntimeError("down")
        period = url.rsplit("/", 1)[-1].removesuffix(".json")
        return _frame_doc(
            "Revenues",
            period,
            [{"accn": "x", "cik": 7, "end": "2025-09-30", "val": 1.0, "start": "2025-07-01"}],
        )

    monkeypatch.setattr(sec_edgar, "_get_json", _fake)
    requests_ = [
        ("us-gaap", "Revenues", "USD", "CY2025Q3"),
        ("us-gaap", "GrossProfit", "USD", "CY2025Q3"),
        ("us-gaap", "Revenues", "USD", "CY2025Q2"),
    ]

    def _ttl_for(period):
        ttls.append(period)
        return timedelta(days=30)

    frame, failed = sec_edgar.fetch_frames(requests_, ttl_for=_ttl_for)

    assert failed == [("us-gaap", "GrossProfit", "USD", "CY2025Q3")]
    assert frame.height == 1  # identical fact under two periods deduped
    assert frame.item(0, "cik") == "0000000007"
    assert ttls == ["CY2025Q3", "CY2025Q3", "CY2025Q2"]


# ------------------------------------------------- custom item specs and extension tags

_CUSTOM_ITEMS = {
    "benefits": {
        "tags": ["PolicyholderBenefitsAndClaimsIncurredNet", "moh:MedicalCareCosts"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "equity": {
        "tags": ["StockholdersEquity"],
        "kind": "instant",
        "unit": "USD",
        "derivable": False,
        "negate": False,
        "anchor": False,
    },
}


def _extension_facts():
    facts = _company_facts(
        {
            # Stale us-gaap history: the fresher extension concept has precedence and
            # the us-gaap value fills the earlier period it alone reports.
            "PolicyholderBenefitsAndClaimsIncurredNet": [
                _fact("2023-12-31", 80.0, start="2023-01-01", form="10-K"),
            ],
            "StockholdersEquity": [
                _fact("2024-12-31", 500.0, form="10-K"),
                _fact("2025-12-31", 550.0, form="10-K"),
            ],
        }
    )
    facts["facts"]["moh"] = {
        "MedicalCareCosts": {
            "units": {
                "USD": [
                    _fact("2024-12-31", 90.0, start="2024-01-01", form="10-K"),
                    _fact("2025-12-31", 95.0, start="2025-01-01", form="10-K"),
                ]
            }
        }
    }
    return facts


def test_custom_items_read_extension_namespaces_and_skip_total_debt():
    long = _facts_to_long(
        "MOH", _extension_facts(), freq="annual", periods=3, items=_CUSTOM_ITEMS, total_debt=False
    )
    assert set(long.get_column("item").to_list()) == {"benefits", "equity"}
    assert _values(long, "benefits") == {
        date(2023, 12, 31): 80.0,
        date(2024, 12, 31): 90.0,
        date(2025, 12, 31): 95.0,
    }
    assert _values(long, "equity") == {date(2024, 12, 31): 500.0, date(2025, 12, 31): 550.0}


def test_item_tag_coverage_reports_winning_alias():
    coverage = sec_edgar.item_tag_coverage(
        "MOH",
        _extension_facts(),
        {**_CUSTOM_ITEMS, "missing": {**_CUSTOM_ITEMS["equity"], "tags": ["Nope"]}},
    )
    assert coverage.columns == list(sec_edgar.ITEM_COVERAGE_SCHEMA)
    rows = {r["item"]: r for r in coverage.iter_rows(named=True)}
    assert rows["benefits"]["tag"] == "moh:MedicalCareCosts+PolicyholderBenefitsAndClaimsIncurredNet"
    assert rows["benefits"]["latest_end"] == date(2025, 12, 31) and rows["benefits"]["n_periods"] == 3
    assert rows["equity"]["tag"] == "StockholdersEquity"
    assert rows["missing"]["tag"] is None and rows["missing"]["n_periods"] == 0


# ------------------------------------------------------------ filing documents


_FILING_DIR = "https://www.sec.gov/Archives/edgar/data/9999999/000999999926000001"
_FILING_ARGS = ("0009999999", "0009999999-26-000001", "example-s1a.htm")
_FILING_CACHE = ("edgar_filings", "0009999999-26-000001_example-s1a.htm")
_PROSPECTUS = b"<html><body>prospectus</body></html>"


def _filing_index(**sizes):
    """An ``index.json`` shaped like EDGAR's: sizes are strings, some left blank."""
    items = [{"name": "0009999999-26-000001-index.html", "type": "text.gif", "size": ""}]
    items += [{"name": name, "type": "text.gif", "size": str(size)} for name, size in sizes.items()]
    return {"directory": {"item": items, "name": "/Archives/edgar/data/9999999/000999999926000001"}}


def _stub_filing_fetches(monkeypatch, tmp_path, index, body):
    """Stub the index and the document download; return the URLs requested, in order."""
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    calls: list[str] = []

    def fake_get_json(url):
        calls.append(url)
        return index

    def fake_get_bytes(url, *, headers, throttle, label):
        calls.append(url)
        assert headers["User-Agent"] and label == "EDGAR filing"
        return body

    monkeypatch.setattr(sec_edgar, "_get_json", fake_get_json)
    monkeypatch.setattr(sec_edgar.datasource, "get_bytes", fake_get_bytes)
    return calls


def test_fetch_filing_document_caches_and_never_refetches(monkeypatch, tmp_path):
    index = _filing_index(**{"example-s1a.htm": len(_PROSPECTUS)})
    calls = _stub_filing_fetches(monkeypatch, tmp_path, index, _PROSPECTUS)

    assert sec_edgar.fetch_filing_document(*_FILING_ARGS) == _PROSPECTUS
    # the index is read before the document, through the module's JSON getter
    assert calls == [f"{_FILING_DIR}/index.json", f"{_FILING_DIR}/example-s1a.htm"]
    cached = tmp_path / ".data" / _FILING_CACHE[0] / _FILING_CACHE[1]
    assert cached.read_bytes() == _PROSPECTUS

    # a new process (empty memo) reads the disk copy; an old file is never refetched and
    # a cache hit reads neither the index nor the document
    sec_edgar._FILINGS_MEMO.clear()
    old = (datetime.now() - timedelta(days=900)).timestamp()
    os.utime(cached, (old, old))
    assert sec_edgar.fetch_filing_document(*_FILING_ARGS) == _PROSPECTUS
    assert len(calls) == 2


def test_fetch_filing_document_rejects_a_body_of_the_wrong_size(monkeypatch, tmp_path):
    error_page = b"<html><body>Your request has been throttled.</body></html>"
    index = _filing_index(**{"example-s1a.htm": 12_345_678})
    calls = _stub_filing_fetches(monkeypatch, tmp_path, index, error_page)
    with pytest.raises(sec_edgar.EdgarUnavailable, match="lists 12,345,678"):
        sec_edgar.fetch_filing_document(*_FILING_ARGS)
    # nothing is written or remembered, so the next call downloads again
    assert not (tmp_path / ".data" / _FILING_CACHE[0] / _FILING_CACHE[1]).exists()
    assert sec_edgar._FILINGS_MEMO == {}
    with pytest.raises(sec_edgar.EdgarUnavailable):
        sec_edgar.fetch_filing_document(*_FILING_ARGS)
    assert len(calls) == 4


def test_fetch_filing_document_takes_out_the_script_tag_sec_gov_adds(monkeypatch, tmp_path):
    """A body that matches the listed size once the added script tag is out is the filing."""
    injected = b'<script type="text/javascript"  src="/ddCx/J8/g4sj/cOSO"></script>'
    body = _PROSPECTUS.replace(b"</body>", injected + b"</body>")
    index = _filing_index(**{"example-s1a.htm": len(_PROSPECTUS)})
    _stub_filing_fetches(monkeypatch, tmp_path, index, body)
    assert sec_edgar.fetch_filing_document(*_FILING_ARGS) == _PROSPECTUS
    cached = tmp_path / ".data" / _FILING_CACHE[0] / _FILING_CACHE[1]
    assert cached.read_bytes() == _PROSPECTUS
    # the tag is taken out only when that makes the sizes agree
    assert sec_edgar._as_filed(body, len(_PROSPECTUS) + 1) is None
    assert sec_edgar._as_filed(body, len(body)) is body


def test_fetch_filing_document_raises_for_a_document_missing_from_the_index(monkeypatch, tmp_path):
    index = _filing_index(**{"other-exhibit.htm": len(_PROSPECTUS)})
    calls = _stub_filing_fetches(monkeypatch, tmp_path, index, _PROSPECTUS)
    with pytest.raises(sec_edgar.EdgarUnavailable, match="lists no size for example-s1a"):
        sec_edgar.fetch_filing_document(*_FILING_ARGS)
    # the document itself is never downloaded and nothing is cached
    assert calls == [f"{_FILING_DIR}/index.json"]
    assert not (tmp_path / ".data" / _FILING_CACHE[0]).exists()


@pytest.mark.parametrize(
    ("accession", "document"),
    [
        ("000999999926000002", "doc.htm"),
        ("0009999999-26-000001", "../secrets.htm"),
        ("0009999999-26-000001", "folder/doc.htm"),
        ("0009999999-26-000001", ""),
    ],
)
def test_fetch_filing_document_rejects_bad_names(monkeypatch, tmp_path, accession, document):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(
        sec_edgar.datasource, "get_bytes", lambda *a, **k: pytest.fail("must not fetch")
    )
    monkeypatch.setattr(sec_edgar, "_get_json", lambda *a, **k: pytest.fail("must not fetch"))
    with pytest.raises(ValueError):
        sec_edgar.fetch_filing_document("0009999999", accession, document)


def test_fetch_filing_document_raises_when_nothing_is_obtainable(monkeypatch, tmp_path):
    monkeypatch.setattr(sec_edgar.utils, "get_project_root", lambda: tmp_path)

    def down(*args, **kwargs):
        raise RuntimeError("EDGAR filing failed with HTTP 503")

    # the document download fails after the index is read
    monkeypatch.setattr(sec_edgar, "_get_json", lambda url: _filing_index(**{"doc.htm": 10}))
    monkeypatch.setattr(sec_edgar.datasource, "get_bytes", down)
    with pytest.raises(sec_edgar.EdgarUnavailable, match="doc.htm of filing 0009999999-26-000001"):
        sec_edgar.fetch_filing_document("0009999999", "0009999999-26-000001", "doc.htm")
    # the index itself cannot be fetched
    monkeypatch.setattr(sec_edgar, "_get_json", down)
    with pytest.raises(sec_edgar.EdgarUnavailable, match="HTTP 503"):
        sec_edgar.fetch_filing_document("0009999999", "0009999999-26-000001", "doc.htm")
    assert not (tmp_path / ".data" / "edgar_filings").exists()


def test_facts_for_accession_filters_one_filing_across_taxonomies():
    facts = {
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2026-07-01",
                                "end": "2026-09-30",
                                "val": 1250e6,
                                "accn": "0009999999-26-000001",
                                "form": "S-1/A",
                            },
                            {
                                "start": "2026-04-01",
                                "end": "2026-06-30",
                                "val": 980e6,
                                "accn": "0009999999-26-000002",
                                "form": "S-1",
                            },
                        ]
                    }
                },
                "Cash": {
                    "units": {
                        "USD": [
                            {
                                "end": "2026-09-30",
                                "val": 5e9,
                                "accn": "0009999999-26-000001",
                                "form": "S-1/A",
                            },
                            {"end": "2026-09-30", "val": None, "accn": "0009999999-26-000001"},
                        ]
                    }
                },
            },
            "ffd": {
                "TtlOfferingAmt": {
                    "units": {
                        "USD": [
                            {
                                "end": "2026-10-15",
                                "val": 2500000000,
                                "accn": "0009999999-26-000001",
                                "form": "S-1/A",
                            }
                        ]
                    }
                }
            },
        }
    }
    frame = sec_edgar.facts_for_accession(facts, "0009999999-26-000001")
    assert frame.schema == sec_edgar.ACCESSION_FACTS_SCHEMA
    assert frame.select("taxonomy", "tag", "value").rows() == [
        ("ffd", "TtlOfferingAmt", 2500000000.0),
        ("us-gaap", "Cash", 5e9),
        ("us-gaap", "Revenues", 1250e6),
    ]
    revenue = frame.filter(pl.col("tag") == "Revenues").row(0, named=True)
    assert revenue["start"] == date(2026, 7, 1) and revenue["end"] == date(2026, 9, 30)
    assert frame.filter(pl.col("tag") == "Cash").row(0, named=True)["start"] is None
    empty = sec_edgar.facts_for_accession(facts, "0000000000-00-000000")
    assert empty.is_empty() and empty.schema == sec_edgar.ACCESSION_FACTS_SCHEMA
    assert sec_edgar.facts_for_accession({}, "0009999999-26-000001").is_empty()
