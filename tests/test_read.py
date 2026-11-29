"""Tests for read.get_prices source dispatch and the yfinance frame reshaping.

The backends hit live APIs (yfinance and Databento) and are never called here: each test
stubs the backend it routes to, and ``yf.download`` and ``yf.Tickers`` where the reshaping
is under test.
"""

from datetime import date

import pandas as pd
import polars as pl
import pytest

from markets_workbench import read

START, END = date(2026, 1, 30), date(2026, 2, 27)
COLUMNS = ["date", "ticker", "open", "high", "low", "close", "volume"]


def _frame(tickers: list[str]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "date": [START] * len(tickers),
            "ticker": tickers,
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": 1.0,
            "volume": 1.0,
        }
    )


@pytest.fixture
def backends(monkeypatch):
    """Both backends stubbed; returns the calls each received, by backend name."""
    calls: dict[str, list] = {"yfinance": [], "databento": []}

    def _spy(name):
        def fake(symbols, start, end):
            calls[name].append((symbols, start, end))
            return _frame(list(symbols))

        return fake

    monkeypatch.setattr(read, "clean_yf_tickers", _spy("yfinance"))
    monkeypatch.setattr(read.databento_prices, "get_prices", _spy("databento"))
    return calls


def test_get_prices_defaults_to_yfinance(monkeypatch, backends):
    # get_env would fall through to the real .env; keep the test hermetic.
    monkeypatch.setattr(read.utils, "get_env", lambda name: None)
    out = read.get_prices("AAPL", START, END)
    assert backends == {"yfinance": [(["AAPL"], START, END)], "databento": []}
    assert out.get_column("ticker").to_list() == ["AAPL"]


def test_the_env_var_selects_databento(monkeypatch, backends):
    monkeypatch.setenv(read.PRICE_SOURCE_ENV, "databento")
    out = read.get_prices(["AAPL", "MSFT"], START, END)
    assert backends["databento"] == [(["AAPL", "MSFT"], START, END)]
    assert not backends["yfinance"]
    assert out.columns == COLUMNS


def test_the_source_can_come_from_dotenv(monkeypatch, backends):
    # utils.get_env reads .env when the variable is not set in the environment.
    monkeypatch.delenv(read.PRICE_SOURCE_ENV, raising=False)
    seen = []

    def get_env(name):
        seen.append(name)
        return "databento"

    monkeypatch.setattr(read.utils, "get_env", get_env)
    read.get_prices("SPY", START, END)
    assert seen == [read.PRICE_SOURCE_ENV]
    assert backends["databento"] == [(["SPY"], START, END)]


def test_get_prices_explicit_source_beats_env(monkeypatch, backends):
    monkeypatch.setenv(read.PRICE_SOURCE_ENV, "databento")
    out = read.get_prices("AAPL", START, END, source="yfinance")
    assert out.height == 1
    assert backends["yfinance"] and not backends["databento"]


def test_get_prices_unknown_source_raises():
    with pytest.raises(ValueError, match=r"Unknown price source 'bloomberg'.*yfinance.*databento"):
        read.get_prices("AAPL", START, END, source="bloomberg")


def test_a_backend_failure_propagates(monkeypatch):
    def _boom(symbols, start, end):
        raise RuntimeError("databento down")

    monkeypatch.setattr(read.databento_prices, "get_prices", _boom)
    with pytest.raises(RuntimeError, match="databento down"):
        read.get_prices(["AAPL", "MSFT"], START, END, source="databento")


def test_clean_yf_tickers_uses_unadjusted_closes(monkeypatch):
    # Callers add dividends to the close, so an adjusted close would count them twice.
    captured = {}
    columns = pd.MultiIndex.from_product(
        [["AAPL"], ["Adj Close", "Close", "High", "Low", "Open", "Volume"]],
        names=["Ticker", "Price"],
    )
    raw = pd.DataFrame(
        [[9.0, 10.0, 11.0, 8.0, 9.5, 100.0]],
        index=pd.DatetimeIndex([pd.Timestamp(START)], name="Date"),
        columns=columns,
    )

    def fake_download(tickers, **kwargs):
        captured.update(kwargs)
        return raw

    monkeypatch.setattr(read.yf, "download", fake_download)
    out = read.clean_yf_tickers(["AAPL"], START, END)

    assert captured["auto_adjust"] is False
    assert captured["end"] == date(2026, 2, 28)  # yfinance's end is exclusive
    assert out.columns == COLUMNS
    assert out.get_column("date").to_list() == [START]
    assert out.get_column("close").to_list() == [10.0]  # the unadjusted print


def test_clean_yf_tickers_stacks_one_row_per_ticker_and_day(monkeypatch):
    days = pd.DatetimeIndex([pd.Timestamp(START), pd.Timestamp(END)], name="Date")
    columns = pd.MultiIndex.from_product(
        [["AAPL", "MSFT"], ["Close", "High", "Low", "Open", "Volume"]], names=["Ticker", "Price"]
    )
    raw = pd.DataFrame(
        [[10.0, 11.0, 9.0, 9.5, 100.0, 20.0, 21.0, 19.0, 19.5, 200.0]] * 2,
        index=days,
        columns=columns,
    )
    monkeypatch.setattr(read.yf, "download", lambda tickers, **kwargs: raw)
    out = read.clean_yf_tickers(["AAPL", "MSFT"], START, END).sort("ticker", "date")
    assert out.columns == COLUMNS
    assert out.get_column("ticker").to_list() == ["AAPL", "AAPL", "MSFT", "MSFT"]
    assert out.get_column("date").to_list() == [START, END, START, END]
    assert out.get_column("close").to_list() == [10.0, 10.0, 20.0, 20.0]


def test_get_dividends_keeps_payments_inside_the_range(monkeypatch):
    class _Ticker:
        dividends = pd.Series(
            [0.25, 0.26, 0.27],
            index=pd.DatetimeIndex(
                ["2026-01-15", "2026-02-12", "2026-03-12"], name="Date"
            ).tz_localize("America/New_York"),
        )

    class _Tickers:
        def __init__(self, stocks):
            self.tickers = {"AAPL": _Ticker()}

    monkeypatch.setattr(read.yf, "Tickers", _Tickers)
    out = read.get_dividends("AAPL", START, END)
    assert out.columns == ["date", "ticker", "dividend"]
    assert out.rows() == [(date(2026, 2, 12), "AAPL", 0.26)]


def test_get_dividends_gives_one_row_per_payment(monkeypatch):
    def _ticker(day: str, amount: float):
        index = pd.DatetimeIndex([day], name="Date").tz_localize("America/New_York")
        return type("Ticker", (), {"dividends": pd.Series([amount], index=index)})()

    class _Tickers:
        def __init__(self, stocks):
            self.tickers = {"AAPL": _ticker("2026-02-12", 0.26), "MSFT": _ticker("2026-02-19", 0.83)}

    monkeypatch.setattr(read.yf, "Tickers", _Tickers)
    pauses: list[float] = []
    monkeypatch.setattr(read.time, "sleep", pauses.append)
    out = read.get_dividends(["AAPL", "MSFT"], START, END)
    assert out.sort("ticker").rows() == [
        (date(2026, 2, 12), "AAPL", 0.26),
        (date(2026, 2, 19), "MSFT", 0.83),
    ]
    assert pauses == [read.YF_PAUSE_SECONDS]  # between the two requests, not before the first


def test_get_latest_closes_picks_last_non_null_close_per_ticker(monkeypatch):
    frame = pl.DataFrame(
        {
            "date": [date(2026, 7, 8), date(2026, 7, 9), date(2026, 7, 8), date(2026, 7, 9)],
            "ticker": ["AAPL", "AAPL", "MSFT", "MSFT"],
            "open": 1.0,
            "high": 1.0,
            "low": 1.0,
            "close": [10.0, 11.0, 20.0, None],
            "volume": 1.0,
        }
    )
    asked = []

    def fake(symbols, start, end, source=None):
        asked.append((symbols, (end - start).days, source))
        return frame

    monkeypatch.setattr(read, "get_prices", fake)

    out = read.get_latest_closes(["AAPL", "MSFT"], source="databento")

    assert out == {"AAPL": 11.0, "MSFT": 20.0}  # null tail falls back to the last real print
    assert asked == [(["AAPL", "MSFT"], 10, "databento")]  # one batched fetch


def test_get_latest_closes_takes_a_single_ticker(monkeypatch):
    monkeypatch.setattr(read, "get_prices", lambda s, a, b, source=None: _frame(s))
    assert read.get_latest_closes("SPY") == {"SPY": 1.0}


def test_get_latest_closes_degrades_to_empty(monkeypatch):
    def _boom(symbols, start, end, source=None):
        raise RuntimeError("databento down")

    monkeypatch.setattr(read, "get_prices", _boom)
    assert read.get_latest_closes(["AAPL"], source="databento") == {}

    # empty input never fetches at all
    assert read.get_latest_closes([], source="databento") == {}
