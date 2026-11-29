"""The workbench's Options page in demo mode (AppTest, no network).

``MW_DEMO=1`` makes every chain the synthetic one of :mod:`markets_workbench.demo` and the
Treasury curve the demo curve. ``sources.get_chain`` is wrapped to count fetches, to stamp
each fetch a minute after the last (two fetches are two snapshots), and to fail on demand:
an unlisted ticker, a Schwab login that is missing, a network that is down. The page runs on
a copy of the example workspace, whose ``options.toml`` names ACME as the default.
"""

from __future__ import annotations

import importlib
import json
import shutil
from dataclasses import replace
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import polars as pl
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from markets_workbench import demo, settings
from markets_workbench.options import charts, history, pricing, schwab, sources
from markets_workbench.options.snapshot import SOURCES, ChainUnavailable

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps" / "workbench"
PAGE = APP_DIR / "app_pages" / "options.py"
GROUP = "Demo companies"
#: Session key of the ticker picker of the default group.
TICKER = f"opt_ticker_{GROUP}"


@pytest.fixture
def chains(tmp_path, monkeypatch):
    """Demo chains through a wrapped ``sources.get_chain``; yields its state.

    ``calls`` lists every fetch. Tickers in ``unlisted`` have no options, ``XYZ`` always
    fails, ``down`` fails every fetch, ``no_schwab`` refuses the Schwab source, and
    ``overnight`` returns the chain as Yahoo does after midnight: no quotes, last trades
    near the close.
    """
    workspace = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), workspace)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(workspace))
    monkeypatch.setenv(settings.DEMO_ENV, "1")
    monkeypatch.setenv(history.ROOT_ENV, str(tmp_path / "snapshots"))
    # demo chains have their own history folder; keep it in the test's folder too
    monkeypatch.setattr(demo, "snapshot_dir", lambda: tmp_path / "snapshots")
    monkeypatch.syspath_prepend(str(APP_DIR))
    common = importlib.import_module("common")
    monkeypatch.setattr(common, "CONTENT_DIR", workspace)
    monkeypatch.setattr(common, "VALUATION_DIR", workspace / "valuation")
    monkeypatch.setattr(common, "BOND_DIR", workspace / "bonds")
    monkeypatch.setattr(common, "SCREEN_CSV", workspace / "screen.csv")
    state = {
        "calls": [],
        "unlisted": set(),
        "down": False,
        "no_schwab": False,
        "overnight": False,
        "workspace": workspace,
        "snapshots": tmp_path / "snapshots",
    }
    demo_chain = sources.get_chain

    def get_chain(ticker: str, source: str = "yfinance"):
        state["calls"].append((ticker, source))
        if source == "schwab" and state["no_schwab"]:
            raise schwab.SchwabAuthNeeded(f"No Schwab token. {schwab.LOGIN_HINT}")
        if ticker in state["unlisted"]:
            raise ChainUnavailable(f"No listed options for {ticker} on Yahoo.")
        if ticker == "XYZ" or state["down"]:
            raise ConnectionError("Yahoo timed out")
        snap = demo_chain(ticker, source)
        assert snap.source == demo.SOURCE  # demo mode, whatever the source asked for
        if state["overnight"]:  # Yahoo after midnight: no quotes, last trades near the close
            day = snap.fetched_at.astimezone(pricing.EASTERN).date()
            close = datetime.combine(day, time(16), tzinfo=pricing.EASTERN)
            return replace(
                snap,
                fetched_at=close + timedelta(hours=8, minutes=30),
                frame=snap.frame.with_columns(
                    pl.lit(0.0).alias("bid"),
                    pl.lit(0.0).alias("ask"),
                    pl.lit((close - timedelta(minutes=10)).astimezone(UTC)).alias("quote_time"),
                ),
            )
        return replace(snap, fetched_at=snap.fetched_at + timedelta(minutes=len(state["calls"])))

    monkeypatch.setattr(sources, "get_chain", get_chain)
    st.cache_data.clear()
    yield state
    st.cache_data.clear()


def _page(**session) -> AppTest:
    at = AppTest.from_file(str(PAGE), default_timeout=60)
    for key, value in session.items():
        at.session_state[key] = value
    at.run()
    assert not at.exception, at.exception
    return at


def _titles(at: AppTest) -> list[str]:
    return [json.loads(c.proto.spec)["layout"]["title"]["text"] for c in at.get("plotly_chart")]


def _badge(at: AppTest) -> str:
    return next(m.value for m in at.markdown if "-badge[" in m.value)


def test_every_view_renders(chains):
    at = _page()
    labels = [m.label for m in at.metric]
    assert labels[:4] == [
        "Underlying",
        "30-day ATM IV",
        "Front expected move",
        "25-delta risk reversal",
    ]
    assert at.metric[0].value == "$100.00"
    assert at.metric[3].value.endswith("vol pts")
    status = at.markdown[0].value
    assert "loaded in 1.2 s" in status and "age" in status and "Source Demo" in status
    assert _titles(at)[0].startswith("Volatility smile")
    # The demo Treasury curve prices the chain; there is no FRED fallback note.
    assert not any("No Treasury curve" in c.value for c in at.caption)

    for view, title in (("Greeks", "Greeks by strike"), ("Surface and chain", "Implied volatility")):
        at.segmented_control(key="opt_view").set_value(view).run()
        assert not at.exception, at.exception
        assert _titles(at)[0].startswith(title)
    assert at.dataframe[0].value.shape[0] > 0

    at.segmented_control(key="opt_view").set_value("History").run()
    assert not at.exception, at.exception
    assert any("History builds as fetches are saved" in i.value for i in at.info)
    assert chains["calls"] == [("ACME", "yfinance")]  # one fetch, then the cache


def test_refresh_now_fetches_again_and_records_both(chains):
    at = _page()
    at.button(key="opt_refresh").click().run()
    assert not at.exception, at.exception
    assert len(chains["calls"]) == 2
    assert at.session_state["opt_nonce"] > 10**18  # a time in nanoseconds, not a counter
    assert history.load_rows("ACME").height == 2
    assert (chains["snapshots"] / "ACME" / history.SUMMARY_FILE).is_file()
    assert at.metric[1].delta is not None  # the 30-day IV now has a previous fetch
    at.segmented_control(key="opt_view").set_value("History").run()
    assert not at.exception, at.exception
    assert len(at.get("plotly_chart")) == len(charts.HISTORY_METRICS)


def test_a_failed_refresh_keeps_the_last_chain(chains):
    at = _page()
    chains["down"] = True
    at.button(key="opt_refresh").click().run()
    assert not at.exception, at.exception
    assert "Refresh failed (Yahoo timed out)" in at.warning[0].value
    assert at.metric[0].value == "$100.00"
    assert at.button(key="opt_refresh")  # the status bar, and so auto refresh, survive


def test_nothing_loaded_still_offers_a_refresh(chains):
    at = _page(**{TICKER: "XYZ"})
    assert "Could not load the XYZ chain" in at.error[0].value
    assert "No XYZ chain loaded." in at.markdown[0].value
    assert at.button(key="opt_refresh")


def test_unlisted_ticker_shows_its_note(chains):
    chains["unlisted"] = {"ACME", "NEWCO"}
    at = _page()
    assert "No listed options for ACME" in at.info[0].value
    # The note from options.toml; a ticker without one gets the note on new listings.
    assert "Fictional industrial company of the bundled examples." in at.info[0].value
    at = _page(**{TICKER: "NEWCO"})  # typed in, with no note in options.toml
    assert "No listed options for NEWCO" in at.info[0].value
    assert "2 to 3 business days after the IPO" in at.info[0].value


def test_every_source_is_offered_and_opra_renders_the_smile(chains):
    at = _page(opt_source="opra")
    assert at.segmented_control(key="opt_source").options == [s.label for s in SOURCES.values()]
    assert chains["calls"] == [("ACME", "opra")]
    assert _titles(at)[0].startswith("Volatility smile")


def test_schwab_without_a_token_points_to_the_login(chains):
    chains["no_schwab"] = True
    at = _page(opt_source="schwab")
    assert "just schwab-login" in at.warning[0].value
    assert "Switch the source to yfinance meanwhile." in at.warning[0].value


def test_the_companies_added_on_the_start_page_form_the_second_group(chains):
    (chains["workspace"] / "screen.csv").write_text("ticker\nABC\nTEST\n", encoding="utf-8")
    at = _page()
    groups = at.selectbox(key="opt_group").options
    assert groups == [GROUP, "Your companies"]
    assert at.selectbox(key="opt_group").value == GROUP  # the default's group
    at.selectbox(key="opt_group").set_value("Your companies").run()
    assert not at.exception, at.exception
    assert at.selectbox(key="opt_ticker_Your companies").options == ["ABC", "TEST"]
    assert chains["calls"][-1] == ("ABC", "yfinance")


def test_each_group_keeps_its_ticker(chains):
    (chains["workspace"] / "screen.csv").write_text("ticker\nABC\nTEST\n", encoding="utf-8")
    at = _page()
    at.selectbox(key=TICKER).set_value("BLTZ").run()
    at.selectbox(key="opt_group").set_value("Your companies").run()
    assert at.selectbox(key="opt_ticker_Your companies").value == "ABC"
    at.selectbox(key="opt_group").set_value(GROUP).run()
    assert not at.exception, at.exception
    assert at.selectbox(key=TICKER).value == "BLTZ"


def test_an_unreadable_company_list_only_drops_its_group(chains):
    # A row with more fields than the header, as a file still being written can have.
    (chains["workspace"] / "screen.csv").write_text(
        "ticker,sector\nABC,Industrials,extra,fields\n", encoding="utf-8"
    )
    at = _page()
    assert at.selectbox(key="opt_group").options == [GROUP]
    assert any(c.value.startswith("No Your companies group:") for c in at.caption)
    assert at.metric[0].value == "$100.00"


def test_a_ticker_without_a_yield_shows_the_parity_hint(chains):
    # ACME, the default, has a yield in options.toml, so its page gives no hint.
    at = _page()
    assert at.selectbox(key=TICKER).value == "ACME"
    assert not any("Put-call parity implies" in c.value for c in at.caption)
    # CORA has none: the page suggests the parity yield.
    at.selectbox(key=TICKER).set_value("CORA").run()
    assert not at.exception, at.exception
    assert any("Put-call parity implies" in c.value for c in at.caption)


def test_a_malformed_watch_list_stops_with_its_message(chains):
    path = chains["workspace"] / "options.toml"
    path.write_text(path.read_text() + '\nCORA = "high"\n', encoding="utf-8")
    at = _page()
    assert "dividend_yield for CORA must be a number" in at.error[0].value
    assert "Fix workspace/options.toml." in at.error[0].value
    assert not chains["calls"]


def test_quality_badge_and_liquidity_view(chains):
    at = _page()
    assert ":green-badge[" in _badge(at) and "reliable" in _badge(at)
    at.segmented_control(key="opt_view").set_value("Liquidity").run()
    assert not at.exception, at.exception
    assert at.dataframe[0].value.shape[0] == 3  # one row per expiry
    assert _titles(at)[0].startswith("Bid-ask spread by strike")


def test_unusable_quotes_warn(chains):
    chains["overnight"] = True
    at = _page(opt_price_mode="quotes")
    assert ":red-badge[" in _badge(at)
    assert any("not reliable" in w.value for w in at.warning)


def test_closing_trades_view(chains):
    chains["overnight"] = True
    at = _page(opt_price_mode="closing trades")
    assert ":orange-badge[" in _badge(at)
    assert "Priced from the trades of the last 30 minutes" in at.info[0].value
    assert at.metric[1].value != "n/a"  # a 30-day IV from the closing trades
