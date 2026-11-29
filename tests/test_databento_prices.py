"""Tests for databento_prices pure logic.

The fetch path hits the live Databento API and is not run here; these tests
cover aggregation, session filtering, and the spend guard.
"""

import json
from datetime import date, datetime, timezone

import polars as pl
import pytest
import requests

from markets_workbench import databento_prices as dbp


def _utc(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=timezone.utc)


def _minute_bars() -> pl.DataFrame:
    # 2026-03-02, in ET: 09:15 (pre-market), 09:30, 15:59, 16:00 (auction), 17:00 (after hours)
    times = [(14, 15), (14, 30), (20, 59), (21, 0), (22, 0)]
    return pl.DataFrame(
        {
            "ts_event": [_utc(2026, 3, 2, hh, mm) for hh, mm in times],
            "ticker": ["AAPL"] * 5,
            "open": [1.0, 2.0, 3.0, 4.0, 5.0],
            "high": [1.5, 2.5, 3.5, 4.5, 5.5],
            "low": [0.5, 1.5, 2.5, 3.5, 4.5],
            "close": [1.1, 2.1, 3.1, 4.1, 5.1],
            "volume": [10.0, 20.0, 30.0, 40.0, 50.0],
        }
    ).with_columns(pl.col("ts_event").dt.cast_time_unit("ns").dt.convert_time_zone("UTC"))


def test_regular_hours_only_drops_extended_session():
    rth = dbp._regular_hours_only(_minute_bars())
    # Pre-market (09:15 ET) and after-hours (17:00 ET) go; the 16:00 auction minute stays.
    assert rth.height == 3
    assert rth.get_column("close").to_list() == [2.1, 3.1, 4.1]


def test_aggregate_intraday_to_daily_ohlcv():
    daily = dbp.aggregate_intraday_to_daily(dbp._regular_hours_only(_minute_bars()))
    assert daily.height == 1
    row = daily.row(0, named=True)
    assert row["date"] == date(2026, 3, 2)
    assert row["open"] == 2.0  # first RTH bar
    assert row["high"] == 4.5
    assert row["low"] == 1.5
    assert row["close"] == 4.1  # last RTH bar (the auction minute)
    assert row["volume"] == 90.0
    assert daily.columns == ["date", "ticker", "open", "high", "low", "close", "volume"]


def test_aggregate_empty_frame():
    out = dbp.aggregate_intraday_to_daily(pl.DataFrame())
    assert out.is_empty()
    assert out.columns == ["date", "ticker", "open", "high", "low", "close", "volume"]


def test_budget_guard_blocks_over_cap(tmp_path, monkeypatch):
    ledger = tmp_path / "databento_spend.json"
    monkeypatch.setattr(dbp, "_ledger_path", lambda: ledger)
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0.10")

    dbp._record_spend(0.08)
    assert dbp._spent_today() == pytest.approx(0.08)
    dbp._enforce_budget(0.01)  # under cap: fine
    with pytest.raises(RuntimeError, match="daily budget exceeded"):
        dbp._enforce_budget(0.05)


def test_the_budget_comes_from_env_or_dotenv_and_refuses_junk(monkeypatch):
    """The cap is read through utils.get_env, so a value in .env counts even when the API
    key is exported in the shell (no other lookup loads .env first); junk never lifts it."""
    values: dict[str, str] = {}
    monkeypatch.setattr(dbp.utils, "get_env", lambda name: values.get(name))
    assert dbp.daily_budget() == dbp.DEFAULT_DAILY_BUDGET_USD
    values[dbp.DAILY_BUDGET_ENV] = " 0.05 "
    assert dbp.daily_budget() == pytest.approx(0.05)
    values[dbp.DAILY_BUDGET_ENV] = "five dollars"
    with pytest.raises(ValueError, match="is not a dollar amount"):
        dbp.daily_budget()
    with pytest.raises(ValueError, match="is not a dollar amount"):
        dbp._enforce_budget(0.0)


def test_spend_ledger_resets_daily(tmp_path, monkeypatch):
    ledger = tmp_path / "databento_spend.json"
    monkeypatch.setattr(dbp, "_ledger_path", lambda: ledger)
    ledger.write_text(json.dumps({"date": "2020-01-01", "usd": 99.0}))
    assert dbp._spent_today() == 0.0


def test_parse_ts_handles_z_suffix():
    ts = dbp._parse_ts("2026-07-04T00:00:00.000000000Z")
    assert ts == datetime(2026, 7, 4, tzinfo=timezone.utc)


def test_end_from_range_prefers_schema_end_over_dataset_end():
    # Monday morning: the dataset end has advanced but ohlcv-1d still stops at
    # Friday close; requesting past the schema end 422s, so it must win.
    rng = {
        "start": "2024-07-01T00:00:00.000000000Z",
        "end": "2026-07-07T00:00:00.000000000Z",
        "schema": {
            "ohlcv-1d": {
                "start": "2024-07-01T00:00:00.000000000Z",
                "end": "2026-07-04T00:00:00.000000000Z",
            }
        },
    }
    assert dbp._end_from_range(rng, "ohlcv-1d") == datetime(2026, 7, 4, tzinfo=timezone.utc)
    # Schemas missing from the payload fall back to the dataset end.
    assert dbp._end_from_range(rng, "ohlcv-1m") == datetime(2026, 7, 7, tzinfo=timezone.utc)


def _server_error(status: int = 504) -> Exception:
    from databento.common.error import BentoServerError

    return BentoServerError(http_status=status, message=f"{status} The remote gateway timed out.")


def test_with_retry_recovers_from_transient_5xx(monkeypatch):
    naps: list[float] = []
    monkeypatch.setattr(dbp, "sleep", naps.append)
    calls = iter([_server_error(), _server_error(), "ok"])

    def flaky():
        result = next(calls)
        if isinstance(result, Exception):
            raise result
        return result

    assert dbp._with_retry(flaky, attempts=3, backoff_s=2.0) == "ok"
    assert naps == [2.0, 4.0]


def test_with_retry_reraises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr(dbp, "sleep", lambda _: None)
    count = 0

    def always_down():
        nonlocal count
        count += 1
        raise _server_error()

    with pytest.raises(dbp.BentoServerError):
        dbp._with_retry(always_down, attempts=3)
    assert count == 3


def test_with_retry_does_not_retry_client_errors(monkeypatch):
    from databento.common.error import BentoClientError

    monkeypatch.setattr(dbp, "sleep", lambda _: pytest.fail("should not sleep on client errors"))
    count = 0

    def bad_auth():
        nonlocal count
        count += 1
        raise BentoClientError(http_status=401, message="401 Unauthorized")

    with pytest.raises(BentoClientError):
        dbp._with_retry(bad_auth)
    assert count == 1


class _StubMetadata:
    def __init__(self, cost_per_symbol: float, end: str):
        self.cost_per_symbol = cost_per_symbol
        self.end = end
        self.calls: list[dict] = []

    def get_dataset_range(self, dataset):
        return {"start": "2024-07-01T00:00:00.000000000Z", "end": self.end}

    def get_cost(self, **kwargs):
        self.calls.append(kwargs)
        return self.cost_per_symbol * len(kwargs["symbols"])


def test_get_cost_chunks_symbols_and_caps_window():
    from types import SimpleNamespace

    meta = _StubMetadata(0.01, "2026-08-22T00:00:00.000000000Z")
    client = SimpleNamespace(metadata=meta)

    quote = dbp.get_cost(
        ["A", "B", "C"], date(2026, 8, 1), date(2026, 8, 31), chunk_size=2, client=client
    )

    assert quote == pytest.approx(0.03)
    assert [c["symbols"] for c in meta.calls] == [["A", "B"], ["C"]]
    assert all(c["dataset"] == dbp.DATASET_DAILY and c["schema"] == "ohlcv-1d" for c in meta.calls)
    # Requested end (Sep 1 exclusive) is capped at the dataset's available end.
    assert meta.calls[0]["end"] == datetime(2026, 8, 22, tzinfo=timezone.utc)

    # Nothing to quote: no symbols, or a window entirely past the available data.
    assert dbp.get_cost([], date(2026, 8, 1), date(2026, 8, 31), client=client) == 0.0
    assert dbp.get_cost(["A"], date(2026, 8, 25), date(2026, 8, 31), client=client) == 0.0
    assert len(meta.calls) == 2  # neither degenerate case hit the API


class _GuardedClient:
    """``metadata.get_cost`` and ``timeseries.get_range`` faked; ``bought`` lists purchases."""

    def __init__(self, cost: float):
        from types import SimpleNamespace

        import pandas as pd

        self.cost = cost
        self.bought: list[dict] = []
        self.metadata = SimpleNamespace(get_cost=lambda **q: self.cost)
        frame = pd.DataFrame({"x": [1]})
        self.timeseries = SimpleNamespace(
            get_range=lambda **q: self.bought.append(q) or SimpleNamespace(to_df=lambda: frame)
        )


def test_guarded_get_range_records_the_spend(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    client = _GuardedClient(0.004)
    out = dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m", symbols=["X"])
    assert out["x"].tolist() == [1]
    assert client.bought == [{"dataset": "OPRA.PILLAR", "schema": "cbbo-1m", "symbols": ["X"]}]
    assert dbp._spent_today() == pytest.approx(0.004)


def test_guarded_get_range_refuses_over_budget_before_buying(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0.01")
    client = _GuardedClient(0.02)
    with pytest.raises(RuntimeError, match="daily budget"):
        dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="statistics")
    assert client.bought == []


@pytest.mark.parametrize("quote", [float("nan"), float("inf"), -0.01, "0.01", None, True])
def test_guarded_get_range_refuses_a_quote_that_is_not_a_valid_cost(tmp_path, monkeypatch, quote):
    """A NaN quote compares False against the cap, so without this check it would be bought
    even with a zero budget; the ledger stays untouched and nothing is bought."""
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0")
    client = _GuardedClient(quote)
    with pytest.raises(RuntimeError, match="nothing bought"):
        dbp.guarded_get_range(client, max_cost=1.0, dataset="OPRA.PILLAR", schema="statistics")
    assert client.bought == []
    assert not (tmp_path / "spend.json").exists()


def test_guarded_get_range_skips_a_query_over_max_cost(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    client = _GuardedClient(0.05)
    assert dbp.guarded_get_range(client, max_cost=0.02, schema="statistics") is None
    assert client.bought == [] and dbp._spent_today() == 0.0


def test_concurrent_purchases_cannot_both_fit_under_the_cap(tmp_path, monkeypatch):
    """Two $0.20 queries quoted at the same moment against a $0.25 cap: the reservation is
    taken under the ledger lock before buying, so exactly one is bought."""
    import threading

    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0.25")
    client = _GuardedClient(0.20)
    quoted = threading.Barrier(2)

    def quote(**query):
        quoted.wait(timeout=5)  # both threads hold a quote before either checks the budget
        return 0.20

    client.metadata.get_cost = quote
    outcomes: list[str] = []

    def buy() -> None:
        try:
            dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m")
            outcomes.append("bought")
        except RuntimeError as exc:
            outcomes.append("refused" if "daily budget" in str(exc) else str(exc))

    threads = [threading.Thread(target=buy) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
    assert sorted(outcomes) == ["bought", "refused"]
    assert len(client.bought) == 1 and dbp._spent_today() == pytest.approx(0.20)


def test_a_failed_purchase_still_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    (tmp_path / "spend.lock").write_text("")  # a file left by an earlier run holds no lock
    client = _GuardedClient(0.01)

    def broken(**query):
        raise RuntimeError("connection reset")

    client.timeseries.get_range = broken
    with pytest.raises(RuntimeError, match="connection reset"):
        dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m")
    assert dbp._spent_today() == pytest.approx(0.01)  # erring toward spending less


def test_a_retried_purchase_counts_each_attempt(tmp_path, monkeypatch):
    """A gateway error may still have been billed, so a retry is checked and counted again."""
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    naps: list[float] = []
    monkeypatch.setattr(dbp, "sleep", naps.append)
    client = _GuardedClient(0.01)
    buy = client.timeseries.get_range
    attempts: list[dict] = []

    def flaky(**query):
        attempts.append(query)
        if len(attempts) == 1:
            raise _server_error()
        return buy(**query)

    client.timeseries.get_range = flaky
    out = dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m")
    assert out["x"].tolist() == [1] and len(attempts) == 2 and naps == [2.0]
    assert dbp._spent_today() == pytest.approx(0.02)


def test_a_retry_that_would_pass_the_cap_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0.015")
    monkeypatch.setattr(dbp, "sleep", lambda seconds: None)
    client = _GuardedClient(0.01)

    def down(**query):
        raise _server_error()

    client.timeseries.get_range = down
    with pytest.raises(RuntimeError, match="daily budget"):
        dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m")
    assert dbp._spent_today() == pytest.approx(0.01)


@pytest.mark.parametrize(
    "text",
    [
        "{not json",
        "[]",
        '"text"',
        '{"usd": 0.1}',
        '{"date": 5, "usd": 0.1}',
        '{"date": "TODAY"}',
        '{"date": "TODAY", "usd": "nan"}',
        '{"date": "TODAY", "usd": -1}',
    ],
)
def test_a_damaged_ledger_stops_purchases(tmp_path, monkeypatch, text):
    """A ledger that cannot be read must not count as nothing spent."""
    ledger = tmp_path / "spend.json"
    ledger.write_text(text.replace("TODAY", date.today().isoformat()))
    monkeypatch.setattr(dbp, "_ledger_path", lambda: ledger)
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    client = _GuardedClient(0.001)
    with pytest.raises(ValueError, match="spend ledger"):
        dbp.guarded_get_range(client, dataset="OPRA.PILLAR", schema="cbbo-1m")
    assert client.bought == []


def test_a_ledger_from_an_earlier_day_counts_as_nothing_spent_today(tmp_path, monkeypatch):
    ledger = tmp_path / "spend.json"
    ledger.write_text('{"date": "2000-01-01", "usd": 3.0}')
    monkeypatch.setattr(dbp, "_ledger_path", lambda: ledger)
    assert dbp._spent_today() == 0.0


def test_the_ledger_is_replaced_whole(tmp_path, monkeypatch):
    ledger = tmp_path / "spend.json"
    monkeypatch.setattr(dbp, "_ledger_path", lambda: ledger)
    dbp._record_spend(0.03)
    dbp._record_spend(0.02)
    assert dbp._spent_today() == pytest.approx(0.05)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["spend.json"]


def test_the_ledger_lock_excludes_another_process_and_frees_when_it_exits(tmp_path, monkeypatch):
    """The lock is the operating system's, held by an open file: another process holding
    it blocks a purchase, and its exit releases it with no takeover logic to race on."""
    import subprocess
    import sys
    import textwrap

    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    lock = tmp_path / "spend.lock"
    holder = textwrap.dedent(
        f"""
        import os, sys
        handle = open({str(lock)!r}, "a+b")
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        print("held", flush=True)
        sys.stdin.readline()
        """
    )
    process = subprocess.Popen(
        [sys.executable, "-c", holder], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    try:
        assert process.stdout.readline().strip() == "held"
        with pytest.raises(RuntimeError, match="stayed locked"):
            with dbp._ledger_lock(timeout=0.3):
                pass
    finally:
        process.stdin.close()  # the holder exits and the system releases its lock
        process.wait(timeout=10)
    with dbp._ledger_lock(timeout=5):
        pass


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "-0.01"])
def test_a_budget_that_is_not_a_finite_amount_is_refused(monkeypatch, value):
    """nan fails every comparison and inf has no cap, so either would silently lift it."""
    monkeypatch.setattr(dbp.utils, "get_env", lambda name: value)
    with pytest.raises(ValueError, match="is not a dollar amount of zero or more"):
        dbp.daily_budget()


def _holiday_error() -> Exception:
    from databento.common.error import BentoClientError

    return BentoClientError(
        http_status=422,
        message="422 symbology_invalid_request\nNone of the symbols could be resolved",
    )


class _PricesClient:
    """A Databento client for ``get_prices`` on Thanksgiving 2026 (Thursday 11-26).

    EQUS.SUMMARY ends at Wednesday's close and EQUS.MINI has moved past midnight UTC, so
    the intraday tail is asked for the holiday. ``fail`` maps ``(dataset, call)`` to the
    error that call raises, where ``call`` is ``"range"`` (availability), ``"cost"`` (the
    quote) or ``"download"`` (``get_range``).
    """

    def __init__(self, fail: dict[tuple[str, str], Exception] | None = None):
        from types import SimpleNamespace

        import pandas as pd

        self.fail = fail or {}
        self.ends = {
            dbp.DATASET_DAILY: "2026-11-26T00:00:00.000000000Z",
            dbp.DATASET_INTRADAY: "2026-11-26T05:00:00.000000000Z",
        }
        days = pd.to_datetime(["2026-11-24", "2026-11-25"], utc=True)
        self.daily = pd.DataFrame(
            {
                "symbol": ["SPY", "SPY"],
                "open": [600.0, 601.0],
                "high": [602.0, 603.0],
                "low": [599.0, 600.0],
                "close": [601.0, 602.0],
                "volume": [1e6, 1e6],
            },
            index=pd.Index(days, name="ts_event"),
        )
        self.metadata = SimpleNamespace(get_dataset_range=self._dataset_range, get_cost=self._cost)
        self.timeseries = SimpleNamespace(get_range=self._get_range)

    def _raise_if_failing(self, dataset: str, call: str) -> None:
        if (dataset, call) in self.fail:
            raise self.fail[(dataset, call)]

    def _dataset_range(self, dataset):
        self._raise_if_failing(dataset, "range")
        return {"end": self.ends[dataset]}

    def _cost(self, **query):
        self._raise_if_failing(query["dataset"], "cost")
        return 0.0001

    def _get_range(self, **query):
        from types import SimpleNamespace

        self._raise_if_failing(query["dataset"], "download")
        return SimpleNamespace(to_df=lambda: self.daily)


@pytest.fixture
def _offline_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr(dbp, "_ledger_path", lambda: tmp_path / "spend.json")
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    monkeypatch.setattr(dbp, "sleep", lambda _: None)


def _streaming_error() -> Exception:
    from databento.common.error import BentoError

    return BentoError("Error streaming response: connection reset")


@pytest.mark.parametrize(
    ("call", "error"),
    [
        ("cost", _holiday_error()),
        ("cost", _server_error(504)),
        ("range", requests.exceptions.ConnectTimeout("connect timed out")),
        ("download", _streaming_error()),
    ],
    ids=["holiday-422", "gateway-504", "connect-timeout", "interrupted-download"],
)
def test_get_prices_falls_back_to_last_close_when_intraday_tail_fails(
    _offline_ledger, monkeypatch, call, error
):
    client = _PricesClient(fail={(dbp.DATASET_INTRADAY, call): error})
    monkeypatch.setattr(dbp, "_get_client", lambda: client)

    with pytest.warns(UserWarning, match="Skipped today's intraday bar"):
        out = dbp.get_prices(["SPY"], date(2026, 11, 20), date(2026, 11, 26))

    assert out.get_column("date").to_list() == [date(2026, 11, 24), date(2026, 11, 25)]
    assert out.get_column("close").to_list() == [601.0, 602.0]


class _RecordingPricesClient(_PricesClient):
    """``_PricesClient`` that records every quoted query and can return no daily bars."""

    def __init__(self, *, daily_rows: bool = True):
        super().__init__()
        self.quoted: list[dict] = []
        if not daily_rows:
            self.daily = self.daily.iloc[0:0]

    def _cost(self, **query):
        self.quoted.append(query)
        return super()._cost(**query)


@pytest.mark.parametrize("daily_rows", [False, True], ids=["no-daily-bars", "daily-bars"])
def test_the_intraday_tail_never_starts_before_the_daily_dataset_ends(
    _offline_ledger, monkeypatch, daily_rows
):
    """A ticker with no official bars in a three-year window must not turn the tail into
    three years of one-minute bars: the tail starts where EQUS.SUMMARY's data ends."""
    import warnings

    import pandas as pd

    client = _RecordingPricesClient(daily_rows=daily_rows)
    monkeypatch.setattr(dbp, "_get_client", lambda: client)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the fake's tail has no minute bars to build from
        dbp.get_prices(["SPY"], date(2023, 11, 26), date(2026, 11, 26))
    intraday = [q for q in client.quoted if q["dataset"] == dbp.DATASET_INTRADAY]
    assert intraday, "the partial session is still asked for"
    daily_end = pd.Timestamp(client.ends[dbp.DATASET_DAILY])
    assert all(pd.Timestamp(q["start"]) >= daily_end for q in intraday)


def test_get_prices_still_raises_when_the_daily_leg_fails(_offline_ledger, monkeypatch):
    from databento.common.error import BentoClientError

    client = _PricesClient(fail={(dbp.DATASET_DAILY, "cost"): _holiday_error()})
    monkeypatch.setattr(dbp, "_get_client", lambda: client)

    with pytest.raises(BentoClientError, match="symbology_invalid_request"):
        dbp.get_prices(["SPY"], date(2026, 11, 20), date(2026, 11, 26))
