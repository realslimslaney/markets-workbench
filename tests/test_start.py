"""Tests for the Start page: company rows (markets_workbench.equity.start) and the page itself.

Everything runs offline. The fictional companies of markets_workbench.demo.equity stand in
for SEC EDGAR, the price backend and FRED, and small synthetic documents cover the edge
cases. The page test drives the whole app in demo mode with Streamlit's AppTest.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from markets_workbench import fred, sec_edgar
from markets_workbench.demo import equity as demo_equity
from markets_workbench.equity import start
from markets_workbench.equity import valuation_config as vc

APP = Path(__file__).resolve().parents[1] / "apps" / "workbench" / "app.py"
DEMO = start.demo_sources()
AS_OF_TEXT = demo_equity.AS_OF.isoformat()
#: Row fields the scaffold reads as labels rather than numbers.
LABELS = ("ticker", "company_name", "sector", "theme", "as_of", "source")


@pytest.fixture(scope="module")
def rows() -> dict[str, dict]:
    return {ticker: start.company_row(ticker, sources=DEMO) for ticker in demo_equity.TICKERS}


class _Recorder(dict):
    """A row that remembers every key read from it."""

    def __init__(self, data: dict) -> None:
        super().__init__(data)
        self.read: set[str] = set()

    def get(self, key, default=None):
        self.read.add(key)
        return super().get(key, default)

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)


def _sources(**changes) -> start.Sources:
    return dataclasses.replace(DEMO, **changes)


def _share_fact(end: str, val: float, filed: str, form: str = "10-Q") -> dict:
    return {"end": end, "val": val, "accn": "0009990009-26-000001", "form": form, "filed": filed}


# ------------------------------------------------------------------ the row


def test_demo_rows_carry_every_valuation_input(rows):
    for ticker, row in rows.items():
        company = demo_equity.COMPANIES[ticker]
        assert row["ticker"] == ticker
        assert row["company_name"] == company.name
        assert row["sector"] == company.sic_description
        assert (row["theme"], row["passes_filters"], row["composite"]) == ("corporate", True, 0.0)
        assert (row["as_of"], row["source"]) == (AS_OF_TEXT, "demo")
        assert row["close"] == company.last_close
        assert row["market_cap"] == pytest.approx(row["close"] * row["shares"])
        assert row["risk_free"] == pytest.approx(0.0418)
        assert row["risk_free_date"] == AS_OF_TEXT
        assert row["equity_risk_premium"] == start.DEFAULT_EQUITY_RISK_PREMIUM
        assert row["beta_weeks"] >= start.MIN_BETA_WEEKS
        assert 0.5 < row["beta"] < 2.0
        assert row["ttm_reason"] is None
        assert start.missing_inputs(row) == []
        # Dates are text, so the row goes to CSV and TOML as it is.
        assert row["fiscal_year_end"] == "2025-12-31"
        assert row["latest_period_end"] == "2026-09-30"
    assert list(rows["ACME"])[: len(start.LEAD_COLUMNS)] == list(start.LEAD_COLUMNS)
    # ACME and BLTZ share a sector, so each is the other's peer; CORA has no debt.
    assert rows["ACME"]["sector"] == rows["BLTZ"]["sector"] != rows["CORA"]["sector"]
    assert rows["ACME"]["debt_source"] == "components"
    assert rows["BLTZ"]["debt_source"] == "combined"
    assert (rows["CORA"]["total_debt"], rows["CORA"]["debt_source"]) == (0.0, "none_reported")


def test_trailing_revenue_adds_the_stub_quarters(rows):
    # FY2025 plus 2026's first three quarters less 2025's (weights 0.235, 0.245, 0.255).
    revenue = demo_equity.COMPANIES["ACME"].revenue
    stub = sum(demo_equity.QUARTER_WEIGHTS)
    expected = revenue[2025] + stub * (revenue[2026] - revenue[2025])
    assert rows["ACME"]["revenue_ttm"] == pytest.approx(expected, rel=1e-6)
    assert rows["ACME"]["revenue_cagr_2y"] == pytest.approx(
        math.sqrt(revenue[2025] / revenue[2023]) - 1, rel=1e-6
    )


def test_row_has_every_column_the_scaffold_reads(rows):
    read: set[str] = set()
    for row in rows.values():
        # Real values, then nulls in every number so each fallback column is read as well.
        blank = {k: (v if k in LABELS else None) for k, v in row.items()}
        for variant in (row, blank):
            recorder = _Recorder(variant)
            vc.scaffold(recorder, risk_free=0.0418, equity_risk_premium=0.045)
            read |= recorder.read
            assert recorder.read <= set(row), sorted(recorder.read - set(row))
    assert {"close", "shares", "beta", "revenue_ttm", "ebit_margin_fy", "preferred_used_q"} <= read


def test_peer_multiples_are_derived(rows):
    acme = rows["ACME"]
    assert acme["pb"] == pytest.approx(acme["market_cap"] / acme["equity_fye"])
    assert acme["ev_sales_ttm"] == pytest.approx(
        (acme["market_cap"] - acme["net_cash"]) / acme["revenue_ttm"]
    )
    for column in ("ev_ebitda_fy", "pe_ttm"):
        assert acme[column] > 0


def test_scaffold_writes_a_file_that_loads_and_runs(rows, tmp_path):
    screen = tmp_path / "screen.csv"
    for row in rows.values():
        scores = start.upsert_row(screen, row)
    for ticker in demo_equity.TICKERS:
        saved = scores.filter(pl.col("ticker") == ticker).row(0, named=True)
        path, notes = start.write_valuation_file(saved, tmp_path / "valuation")
        assert path == tmp_path / "valuation" / f"{ticker}.toml"
        config = vc.load_config(path)
        assert config.company.ticker == ticker
        assert config.company.price_source == "demo"
        assert config.market.price == rows[ticker]["close"]
        assert config.wacc.risk_free == pytest.approx(0.0418)
        assert config.wacc.equity_risk_premium == start.DEFAULT_EQUITY_RISK_PREMIUM
        result = vc.run(config, vc.peers_for(scores, ticker))
        assert result.fcff.per_share_gordon > 0
        assert result.target is not None
        assert isinstance(notes, list)
    text = (tmp_path / "valuation" / "ACME.toml").read_text(encoding="utf-8")
    assert f"FRED DGS10 10-year Treasury yield on {AS_OF_TEXT}" in text
    # ACME's only peer is BLTZ, the other machinery maker.
    peers = vc.peers_for(scores, "ACME")
    assert peers["ticker"].to_list() == ["BLTZ"]
    summary = vc.run(vc.load_config(tmp_path / "valuation" / "ACME.toml"), peers).summary()
    assert "peer_ev_ebitda" in summary["model"].to_list()


def test_scaffold_from_the_row_in_memory_runs(rows, tmp_path):
    path, _ = start.write_valuation_file(rows["CORA"], tmp_path)
    config = vc.load_config(path)
    assert config.market.net_debt == pytest.approx(-rows["CORA"]["net_cash"])
    assert vc.run(config).fcff.per_share_gordon > 0


def test_write_valuation_file_refuses_to_overwrite(rows, tmp_path):
    path, _ = start.write_valuation_file(rows["ACME"], tmp_path)
    edited = path.read_text(encoding="utf-8") + "# my own notes\n"
    path.write_text(edited, encoding="utf-8")
    with pytest.raises(FileExistsError):
        start.write_valuation_file(rows["ACME"], tmp_path)
    assert path.read_text(encoding="utf-8") == edited
    start.write_valuation_file(rows["ACME"], tmp_path, overwrite=True)
    assert "# my own notes" not in path.read_text(encoding="utf-8")


# ------------------------------------------------------------------ screen.csv


def test_upsert_keeps_other_rows_and_replaces_the_ticker(rows, tmp_path):
    screen = tmp_path / "screen.csv"
    screen.write_text(
        'ticker,company_name,note\nOLD,Old Example Co.,"kept, as written"\nacme,Stale,old row\n',
        encoding="utf-8",
    )
    start.upsert_row(screen, rows["ACME"])
    start.upsert_row(screen, rows["BLTZ"])
    moved = {**rows["ACME"], "close": 50.0, "as_of": "2026-11-20"}
    frame = start.upsert_row(screen, moved)

    assert frame["ticker"].to_list() == ["OLD", "ACME", "BLTZ"]
    old = frame.row(0, named=True)
    assert (old["company_name"], old["note"]) == ("Old Example Co.", "kept, as written")
    assert old["close"] is None
    acme = frame.row(1, named=True)
    assert (acme["close"], acme["as_of"], acme["note"]) == (50.0, "2026-11-20", None)
    bltz = frame.row(2, named=True)
    assert bltz["close"] == rows["BLTZ"]["close"]
    assert bltz["market_cap"] == pytest.approx(rows["BLTZ"]["market_cap"])
    assert frame["passes_filters"].dtype == pl.Boolean
    # The file's own columns stay first; the row's new ones follow.
    assert frame.columns[:3] == ["ticker", "company_name", "note"]
    assert not (tmp_path / "screen.csv.tmp").exists()


def test_upsert_starts_a_file_and_rejects_a_row_without_ticker(rows, tmp_path):
    screen = tmp_path / "new" / "screen.csv"
    frame = start.upsert_row(screen, rows["CORA"])
    assert frame.height == 1 and frame.columns == list(rows["CORA"])
    with pytest.raises(ValueError, match="no ticker"):
        start.upsert_row(screen, {"ticker": " ", "close": 1.0})


def test_add_company_saves_to_the_workspace(monkeypatch, tmp_path):
    monkeypatch.setenv("MW_DEMO", "1")
    monkeypatch.setenv("MW_WORKSPACE", str(tmp_path))
    row = start.add_company(" acme ")
    saved = pl.read_csv(tmp_path / "screen.csv", infer_schema_length=None)
    assert saved["ticker"].to_list() == ["ACME"]
    assert (row["source"], saved["source"][0]) == ("demo", "demo")
    assert start.screen_path() == tmp_path / "screen.csv"
    assert start.valuation_dir() == tmp_path / "valuation"


# ------------------------------------------------------------------ market inputs


def test_no_fred_data_falls_back_to_the_default_rate():
    empty = pl.DataFrame(schema=fred.FRED_SERIES_SCHEMA)
    row = start.company_row("ACME", sources=_sources(fred_series=lambda ids: empty))
    assert (row["risk_free"], row["risk_free_date"]) == (0.042, None)

    def broken(ids):
        raise RuntimeError("no network")

    assert start.risk_free_rate(broken) == (start.DEFAULT_RISK_FREE, None)


def test_risk_free_rate_is_the_latest_yield_in_decimal():
    frame = pl.DataFrame(
        {
            "date": [date(2026, 11, 2), date(2026, 11, 3), date(2026, 11, 4), date(2026, 11, 5)],
            "series": ["DGS10"] * 4,
            "value": [4.10, 4.25, None, 4.40],
        },
        schema=fred.FRED_SERIES_SCHEMA,
    )
    assert start.risk_free_rate(lambda ids: frame) == (0.044, date(2026, 11, 5))
    # On a date before the last print, and skipping the missing value.
    assert start.risk_free_rate(lambda ids: frame, as_of=date(2026, 11, 4)) == (
        0.0425,
        date(2026, 11, 3),
    )


def _weekly_prices(market: np.ndarray, stock: np.ndarray) -> pl.DataFrame:
    """Daily closes (weekdays) whose Friday closes follow the given weekly log prices."""
    rows = []
    monday = date(2024, 1, 1)
    for week, (m, s) in enumerate(zip(market, stock)):
        for day in range(5):
            when = monday + timedelta(weeks=week, days=day)
            # Mid-week closes drift; only Friday's counts for the week.
            jitter = 0.0 if day == 4 else 0.01 * (day + 1)
            rows.append({"date": when, "ticker": "SPY", "close": 100 * math.exp(m + jitter)})
            rows.append({"date": when, "ticker": "TEST", "close": 50 * math.exp(s - jitter)})
    return pl.DataFrame(rows)


def test_weekly_beta_recovers_a_known_slope():
    rng = np.random.default_rng(3)
    market = np.cumsum(rng.normal(0.0, 0.02, 80))
    prices = _weekly_prices(market, 1.5 * market)
    beta, weeks = start.weekly_beta(prices, "TEST")
    assert weeks == 79
    assert beta == pytest.approx(1.5, abs=1e-9)
    short = _weekly_prices(market[:30], market[:30])
    assert start.weekly_beta(short, "TEST") == (None, 29)
    assert start.weekly_beta(pl.DataFrame(), "TEST") == (None, 0)


def test_missing_prices_leave_the_market_inputs_null():
    def no_prices(*args, **kwargs):
        raise RuntimeError("rate limited")

    row = start.company_row(
        "BLTZ", sources=_sources(prices=no_prices, latest_closes=lambda symbols: {})
    )
    assert (row["close"], row["market_cap"], row["beta"], row["beta_weeks"]) == (None, None, None, 0)
    assert start.missing_inputs(row) == ["price", "beta"]
    assert row["revenue_ttm"] > 0  # the filings still count


def test_close_falls_back_to_the_price_history():
    row = start.company_row("CORA", sources=_sources(latest_closes=lambda symbols: {}))
    assert row["close"] == demo_equity.COMPANIES["CORA"].last_close


# ------------------------------------------------------------------ filings


def test_share_counts_sum_classes_of_the_latest_filing():
    facts = {
        "facts": {
            "dei": {
                "EntityCommonStockSharesOutstanding": {
                    "units": {
                        "shares": [
                            _share_fact("2026-04-20", 900.0, "2026-05-01"),
                            # Two classes on one cover page; a later filing restates the date.
                            _share_fact("2026-07-20", 600.0, "2026-08-01"),
                            _share_fact("2026-07-20", 400.0, "2026-08-01"),
                            _share_fact("2026-07-20", 650.0, "2026-08-02"),
                            _share_fact("2026-07-20", 450.0, "2026-08-02"),
                            _share_fact("2026-10-20", 5.0, "2026-11-01", form="8-K"),
                        ]
                    }
                }
            }
        }
    }
    assert start.latest_share_count(facts) == (date(2026, 7, 20), 1100.0)
    obs = start.facts_to_observations(facts, "0009990009")
    assert obs.columns == list(sec_edgar.FRAME_SCHEMA)
    assert obs.sort("end")["val"].to_list() == [900.0, 1100.0]
    assert start.latest_share_count({}) is None


def test_observations_keep_only_the_periods_the_screen_reads():
    def fact(start_day: str, end: str, val: float) -> dict:
        return {"start": start_day, "end": end, "val": val, "form": "10-Q", "filed": "2026-08-05"}

    facts = {
        "entityName": "Example Filer Inc.",
        "facts": {
            "us-gaap": {
                "Revenues": {
                    "units": {
                        "USD": [
                            fact("2026-04-01", "2026-06-30", 10.0),  # a quarter
                            fact("2026-01-01", "2026-06-30", 19.0),  # six months: dropped
                            fact("2025-01-01", "2025-12-31", 40.0),  # a fiscal year
                        ]
                    }
                },
                # A cash-flow tag counts only for fiscal years, as the screen requests it.
                "NetCashProvidedByUsedInOperatingActivities": {
                    "units": {"USD": [fact("2026-04-01", "2026-06-30", 3.0)]}
                },
            }
        },
    }
    obs = start.facts_to_observations(facts, "0009990009")
    assert obs["tag"].to_list() == ["Revenues", "Revenues"]
    assert obs["val"].to_list() == [40.0, 10.0]
    assert set(obs["entity_name"]) == {"Example Filer Inc."}
    assert start.facts_to_observations({}, "0009990009").is_empty()


def test_rejected_tickers_and_outages():
    with pytest.raises(start.StartError, match="Type a ticker"):
        start.company_row("  ", sources=DEMO)
    with pytest.raises(start.StartError, match="not a ticker"):
        start.company_row("$ACME", sources=DEMO)
    with pytest.raises(start.StartError, match="lists no company"):
        start.company_row("ZZZZ", sources=DEMO)
    with pytest.raises(sec_edgar.EdgarUnavailable):
        start.company_row("ACME", sources=_sources(company_facts=lambda cik: {}))
    ifrs = {"entityName": "Example Plc", "facts": {"ifrs-full": {"Revenue": {"units": {}}}}}
    with pytest.raises(start.StartError, match="IFRS"):
        start.company_row("ACME", sources=_sources(company_facts=lambda cik: ifrs))


def test_dotted_class_tickers_resolve_with_a_dash():
    seen: list[str] = []

    def resolve(ticker: str) -> str | None:
        seen.append(ticker)
        return "0009990001" if ticker == "ACME-B" else None

    row = start.company_row("acme.b", sources=_sources(resolve_cik=resolve))
    assert seen == ["ACME.B", "ACME-B"]
    # The row keeps the ticker as SEC lists it, which is also how yfinance writes it.
    assert row["ticker"] == "ACME-B"


def test_default_sources_follow_demo_mode(monkeypatch):
    monkeypatch.setenv("MW_DEMO", "1")
    assert start.default_sources().label == "demo"
    assert start.demo_tickers() == ("ACME", "BLTZ", "CORA")
    monkeypatch.delenv("MW_DEMO")
    assert start.default_sources() == start.Sources()
    assert start.demo_tickers() == ()
    monkeypatch.setenv("MW_PRICE_SOURCE", "databento")
    assert start.Sources().source_label() == "databento"


def test_key_numbers_and_listing(rows):
    numbers = start.key_numbers(rows["ACME"])
    assert numbers["price"] == 48.2
    assert numbers["ebit_margin"] == pytest.approx(rows["ACME"]["ebit_margin_fy"])
    trailing = start.key_numbers({"ebit_margin_fy": None, "operating_margin_ttm": 0.12})
    assert trailing["ebit_margin"] == 0.12 and trailing["price"] is None
    frame = pl.DataFrame([rows["CORA"], rows["ACME"]])
    assert start.listing(frame).columns == list(start.LISTING_COLUMNS)
    assert start.listing(frame)["ticker"].to_list() == ["ACME", "CORA"]
    assert start.listing(pl.DataFrame()).is_empty()


# ------------------------------------------------------------------ the page


@pytest.fixture
def app_workspace(monkeypatch, tmp_path):
    """A blank workspace for the whole app, with the app's ``common`` module read afresh."""
    import streamlit as st

    monkeypatch.setenv("MW_WORKSPACE", str(tmp_path))
    # app.py puts its folders on sys.path; give it a copy to change.
    monkeypatch.setattr(sys, "path", list(sys.path))
    # `common` fixes the workspace folder when imported, so import it again for this one.
    monkeypatch.delitem(sys.modules, "common", raising=False)
    st.cache_data.clear()
    yield tmp_path
    sys.modules.pop("common", None)
    st.cache_data.clear()


def test_start_page_without_demo_mode_asks_for_a_sec_contact(app_workspace, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("MW_DEMO", raising=False)
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "")  # set but empty, so .env is not read
    # Loading the page reads only the workspace: nothing is fetched until a company is added.
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert any("SEC asks for a contact string" in w.value for w in at.warning)
    assert not [b for b in at.button if (b.key or "").startswith("start_demo_")]
    assert not at.metric
    assert any(c.value.startswith("None yet") for c in at.caption)


def test_start_page_in_demo_mode(app_workspace, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MW_DEMO", "1")
    workspace = app_workspace
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value == "Start"
    demo_buttons = [b.label for b in at.button if (b.key or "").startswith("start_demo_")]
    assert demo_buttons == ["ACME", "BLTZ", "CORA"]
    assert not at.metric
    assert not any("SEC_EDGAR_USER_AGENT" in w.value for w in at.warning)

    at.button(key="start_demo_ACME").click().run()
    assert not at.exception
    assert "Added Acme Industrial Corp. (ACME)" in at.success[0].value
    assert [m.label for m in at.metric] == [
        "Price",
        "Market cap",
        "Revenue TTM",
        "EBIT margin",
        "Beta",
        "Risk-free rate",
    ]
    assert [m.value for m in at.metric][:4] == ["$48.20", "$19.4B", "$9.8B", "13.0%"]
    assert at.metric[5].value == "4.18%"
    assert (workspace / "screen.csv").is_file()

    at.text_input(key="start_ticker_text").input("bltz")
    at.button(key="start_add").click().run()
    assert not at.exception
    assert at.selectbox(key="start_company").value == "BLTZ"
    saved = pl.read_csv(workspace / "screen.csv", infer_schema_length=None)
    assert saved["ticker"].to_list() == ["ACME", "BLTZ"]

    at.button(key="start_scaffold").click().run()
    assert not at.exception
    path = workspace / "valuation" / "BLTZ.toml"
    assert vc.load_config(path).company.name == "Bolt Motion Systems Inc."
    assert any("Wrote `workspace/valuation/BLTZ.toml`" in s.value for s in at.success)

    at.button(key="start_scaffold").click().run()
    assert any("already exists" in e.value for e in at.error)

    at.text_input(key="start_ticker_text").input("ZZZZ")
    at.button(key="start_add").click().run()
    assert any("lists no company with ticker ZZZZ" in e.value for e in at.error)
    assert pl.read_csv(workspace / "screen.csv")["ticker"].to_list() == ["ACME", "BLTZ"]


FRED_NOTICE = (
    "This product uses the FRED® API but is not endorsed or certified by the Federal Reserve "
    "Bank of St. Louis."
)


@pytest.mark.parametrize("demo", ["1", "0"])
def test_every_page_shows_the_fred_notice(app_workspace, monkeypatch, demo):
    """FRED's API terms ask for this notice; it shows even on a page that stops early."""
    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv("MW_DEMO", demo)
    monkeypatch.setenv("SEC_EDGAR_USER_AGENT", "")  # set but empty, so .env is not read
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception
    assert FRED_NOTICE in [c.value for c in at.caption]
    # The bond page stops at once in an empty workspace: the notice is already drawn.
    bond = AppTest.from_file(str(APP), default_timeout=60)
    bond.switch_page("app_pages/bond.py")
    bond.run()
    assert not bond.exception
    assert bond.title[0].value == "Bond analysis"
    assert any(i.value.startswith("No bond files yet") for i in bond.info)
    assert FRED_NOTICE in [c.value for c in bond.caption]
