"""OPRA option chains through Databento, on a faked client: no network, no spend."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import polars as pl
import pytest
from databento.common.error import BentoClientError

from markets_workbench import databento_prices as dbp
from markets_workbench import provenance
from markets_workbench.options import chains, opra, sources
from markets_workbench.options.snapshot import CHAIN_SCHEMA, ChainUnavailable

FRI = date(2026, 11, 20)
MON = date(2026, 11, 23)


def _utc(text: str) -> datetime:
    return datetime.fromisoformat(text).astimezone(UTC)


def _close(day: date) -> pd.Timestamp:
    return pd.Timestamp(f"{day}T21:00:00Z")  # 16:00 ET in November


# ------------------------------------------------------------------ session dates
@pytest.mark.parametrize(
    ("available_end", "expected"),
    [
        ("2026-11-23T14:30:00+00:00", "2026-11-20T21:00:00+00:00"),  # Monday 09:30 ET: Friday
        ("2026-11-24T14:30:00+00:00", "2026-11-23T21:00:00+00:00"),  # Tuesday open: Monday
        ("2026-11-21T05:00:00+00:00", "2026-11-20T21:00:00+00:00"),  # Saturday: Friday
        ("2026-11-22T23:00:00+00:00", "2026-11-20T21:00:00+00:00"),  # Sunday: Friday
        ("2026-11-23T17:40:00+00:00", "2026-11-23T17:40:00+00:00"),  # intraday (live license)
        ("2026-11-23T22:00:00+00:00", "2026-11-23T21:00:00+00:00"),  # after the close
    ],
)
def test_session_as_of(available_end, expected):
    assert opra.session_as_of(_utc(available_end)) == _utc(expected)


def test_previous_session_skips_the_weekend():
    assert opra.previous_session(_utc("2026-11-23T21:00:00+00:00")) == _utc(
        "2026-11-20T21:00:00+00:00"
    )


# ------------------------------------------------------------------ fake records
def _defs(day: date, ticker: str = "XYZ") -> pd.DataFrame:
    stamp = pd.Timestamp(f"{day}T11:30:00Z")
    rows = [
        # instrument_id, raw_symbol, class, strike, underlying
        (1, f"{ticker:<6}261218C00090000", "C", 85.0, ticker),  # stale strike, fixed below
        (2, f"{ticker:<6}261218P00090000", "P", 90.0, ticker),
        (3, f"{ticker:<6}270115C00100000", "C", 100.0, ticker),
        (4, f"{ticker + '1':<6}261218C00090000", "C", 90.0, ticker),  # adjusted root
        (5, "OTHER 261218C00090000", "C", 90.0, "OTHER"),
    ]
    frame = pd.DataFrame(
        {
            "ts_recv": [stamp] * len(rows),
            "instrument_id": pd.array([r[0] for r in rows], dtype="uint32"),
            "raw_symbol": [r[1] for r in rows],
            "instrument_class": [r[2] for r in rows],
            "strike_price": [r[3] for r in rows],
            "underlying": [r[4] for r in rows],
            "expiration": [
                pd.Timestamp("2027-01-15T00:00:00Z")
                if r[1][6:12] == "270115"
                else pd.Timestamp("2026-12-18T00:00:00Z")
                for r in rows
            ],
        }
    )
    # A later definition of contract 1 with a corrected strike: the latest one wins.
    fix = frame.iloc[[0]].copy()
    fix["ts_recv"] = stamp + pd.Timedelta(minutes=1)
    fix["strike_price"] = 90.0
    return pd.concat([frame, fix]).set_index("ts_recv")


def _quotes(day: date) -> pd.DataFrame:
    close = _close(day)
    rows = [
        # minute, instrument_id, bid, ask, last trade price, trade time
        (close - pd.Timedelta(minutes=2), 1, 7.5, 8.5, 8.0, close - pd.Timedelta(hours=1)),
        (close - pd.Timedelta(minutes=1), 1, 7.8, 8.2, 8.1, close - pd.Timedelta(minutes=30)),
        (close - pd.Timedelta(minutes=1), 2, 0.0, 9.0, float("nan"), pd.NaT),  # no bid, no trade
    ]
    return pd.DataFrame(
        {
            "ts_recv": [r[0] for r in rows],
            "instrument_id": pd.array([r[1] for r in rows], dtype="uint32"),
            "bid_px_00": [r[2] for r in rows],
            "ask_px_00": [r[3] for r in rows],
            "price": [r[4] for r in rows],
            "ts_event": pd.to_datetime([r[5] for r in rows], utc=True),
        }
    ).set_index("ts_recv")


def _stats(day: date) -> pd.DataFrame:
    stamp = pd.Timestamp(f"{day}T11:40:00Z")
    return pd.DataFrame(
        {
            "ts_recv": [stamp, stamp, stamp],
            "instrument_id": pd.array([1, 1, 2], dtype="uint32"),
            "stat_type": [9, 4, 9],  # open interest, a price stat, open interest
            "quantity": [1200, 7, 300],
        }
    ).set_index("ts_recv")


def _bars(day: date, ticker: str = "XYZ") -> pd.DataFrame:
    close = _close(day)
    return pd.DataFrame(
        {
            "ts_event": [close - pd.Timedelta(minutes=2), close - pd.Timedelta(minutes=1)],
            "symbol": [ticker, ticker],
            "open": [88.0, 88.5],
            "high": [89.0, 89.2],
            "low": [87.9, 88.4],
            "close": [88.6, 89.1],
            "volume": [1000, 2000],
        }
    ).set_index("ts_event")


class _Range:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def to_df(self) -> pd.DataFrame:
        return self.frame


class FakeDatabento:
    """``db.Historical`` faked: records per schema, filtered to the requested window.

    ``unresolved`` lists session days on which the parent symbol does not resolve yet.
    Every ``get_range`` is kept in ``bought``.
    """

    def __init__(self, sessions, *, end="2026-11-24T14:30:00Z", costs=None, unresolved=()):
        self.end = end
        self.costs = {"definition": 0.001, "cbbo-1m": 0.002, "statistics": 0.003, **(costs or {})}
        self.unresolved = set(unresolved)
        self.bought: list[dict] = []
        self.tables: dict[str, list[pd.DataFrame]] = {}
        for day in sessions:
            for schema, frame in (
                ("definition", _defs(day)),
                ("cbbo-1m", _quotes(day)),
                ("statistics", _stats(day)),
                ("ohlcv-1m", _bars(day)),
            ):
                self.tables.setdefault(schema, []).append(frame)
        self.metadata = self
        self.timeseries = self

    def get_dataset_range(self, dataset):
        return {"end": self.end, "schema": {"cbbo-1m": {"end": self.end}}}

    def _check(self, kwargs):
        start = pd.Timestamp(kwargs["start"])
        if kwargs.get("stype_in") == "parent" and start.tz_convert("America/New_York").date() in (
            self.unresolved
        ):
            raise BentoClientError(
                http_status=422, message="422 symbology_invalid_request\nNone resolved"
            )

    def get_cost(self, **kwargs):
        self._check(kwargs)
        return self.costs.get(kwargs["schema"], 0.0001)

    def get_range(self, **kwargs):
        self._check(kwargs)
        self.bought.append(kwargs)
        start, end = pd.Timestamp(kwargs["start"]), pd.Timestamp(kwargs["end"])
        frames = self.tables.get(kwargs["schema"], [])
        if not frames:
            return _Range(pd.DataFrame())
        frame = pd.concat(frames)
        return _Range(frame[(frame.index >= start) & (frame.index < end)])


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = tmp_path / "databento_spend.json"
    monkeypatch.setattr(dbp, "_ledger_path", lambda: path)
    monkeypatch.delenv(dbp.DAILY_BUDGET_ENV, raising=False)
    return path


@pytest.mark.parametrize("ticker", ["../X", "..", "\\\\host\\share\\X", "C:X", "A/B"])
def test_a_ticker_that_names_another_folder_is_refused_before_any_call(
    tmp_path, ledger, monkeypatch, ticker
):
    """The ticker names a cache folder, so one that could reach any other folder is refused
    before a file or Databento is touched (on Windows a UNC path would connect out)."""
    client = FakeDatabento([MON])

    def no_metadata(*args, **kwargs):
        pytest.fail("Databento was asked for metadata before the ticker was checked")

    monkeypatch.setattr(dbp, "get_available_end", no_metadata)
    with pytest.raises(ValueError, match="not a ticker"):
        opra.chain(ticker, client=client, cache_dir=tmp_path / "cache")
    assert client.bought == []
    assert not (tmp_path / "cache").exists()


# ------------------------------------------------------------------ build_frame
def test_build_frame_keeps_standard_contracts_and_the_last_quote():
    frame = opra.build_frame(
        pl.from_pandas(_defs(MON).reset_index()),
        pl.from_pandas(_quotes(MON).reset_index()),
        pl.from_pandas(_stats(MON).reset_index()),
        "XYZ",
    )
    assert frame.schema == pl.Schema(CHAIN_SCHEMA)
    assert frame.height == 3  # adjusted root and another underlying dropped
    assert set(frame["source"]) == {"opra"}
    call = frame.filter(pl.col("contract") == "XYZ261218C00090000").row(0, named=True)
    assert call["strike"] == 90.0  # the later definition wins
    assert (call["bid"], call["ask"], call["last"], call["open_interest"]) == (7.8, 8.2, 8.1, 1200)
    put = frame.filter(pl.col("right") == "put").row(0, named=True)
    assert put["bid"] is None and put["ask"] == 9.0  # a zero bid is no bid
    assert put["last"] is None and put["open_interest"] == 300
    later = frame.filter(pl.col("expiry") == date(2027, 1, 15)).row(0, named=True)
    assert later["bid"] is None and later["quote_time"] is None  # never quoted in the window


def test_build_frame_without_statistics_leaves_open_interest_empty():
    frame = opra.build_frame(
        pl.from_pandas(_defs(MON).reset_index()),
        pl.from_pandas(_quotes(MON).reset_index()),
        None,
        "XYZ",
    )
    assert frame["open_interest"].null_count() == frame.height


# ------------------------------------------------------------------ chain
def test_chain_prices_the_last_released_session_and_caches_it(tmp_path, ledger):
    fake = FakeDatabento([MON])
    snap = opra.chain("xyz", client=fake, cache_dir=tmp_path)
    assert snap.ticker == "XYZ" and snap.source == "opra"
    assert snap.fetched_at == _utc("2026-11-23T21:00:00+00:00")
    assert snap.underlying == 89.1
    assert snap.frame.height == 3
    assert {b["schema"] for b in fake.bought} == {"definition", "cbbo-1m", "statistics", "ohlcv-1m"}
    assert (tmp_path / "XYZ" / "20261123_2100.parquet").exists()
    assert dbp._spent_today() == pytest.approx(0.001 + 0.002 + 0.003 + 0.0001)

    again = FakeDatabento([])  # anything bought now would come back empty
    cached = opra.chain("XYZ", client=again, cache_dir=tmp_path)
    assert again.bought == []
    assert cached.frame.equals(snap.frame) and cached.underlying == 89.1

    priced = chains.enrich(cached, rate=0.04)
    assert priced.frame.filter(pl.col("iv").is_not_null()).height >= 1


def test_open_interest_is_skipped_when_it_costs_too_much(tmp_path, ledger):
    fake = FakeDatabento([MON], costs={"statistics": opra.OPEN_INTEREST_MAX_USD + 0.01})
    snap = opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert "statistics" not in {b["schema"] for b in fake.bought}
    assert snap.frame["open_interest"].null_count() == snap.frame.height


def test_a_session_without_quotes_steps_back_a_weekday(tmp_path, ledger):
    fake = FakeDatabento([FRI])  # Monday (the released session) has nothing
    snap = opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert snap.fetched_at == _utc("2026-11-20T21:00:00+00:00")


def test_before_a_listing_the_chain_is_unavailable(tmp_path, ledger):
    listed_later = {FRI, date(2026, 11, 19), date(2026, 11, 18)}
    fake = FakeDatabento([], end="2026-11-23T14:30:00Z", unresolved=listed_later)
    with pytest.raises(ChainUnavailable, match=r"2026-11-20, 2026-11-19, 2026-11-18"):
        opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert fake.bought == []
    assert not (tmp_path / "XYZ").exists()


def test_other_client_errors_propagate(tmp_path, ledger, monkeypatch):
    fake = FakeDatabento([MON])

    def refuse(**kwargs):
        raise BentoClientError(http_status=401, message="401 auth_invalid")

    monkeypatch.setattr(fake, "get_cost", refuse)
    with pytest.raises(BentoClientError, match="auth_invalid"):
        opra.chain("XYZ", client=fake, cache_dir=tmp_path)


def test_the_daily_budget_stops_a_pull_before_anything_is_bought(tmp_path, ledger, monkeypatch):
    monkeypatch.setenv(dbp.DAILY_BUDGET_ENV, "0.0005")
    fake = FakeDatabento([MON])
    with pytest.raises(RuntimeError, match="daily budget"):
        opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert fake.bought == []


def test_opra_rows_never_reach_the_site(tmp_path, ledger):
    snap = opra.chain("XYZ", client=FakeDatabento([MON]), cache_dir=tmp_path)
    with pytest.raises(provenance.ProvenanceError, match="OPRA"):
        provenance.assert_publishable(snap.frame)


def test_sources_dispatches_opra(monkeypatch):
    seen = []
    monkeypatch.setattr(opra, "chain", lambda ticker: seen.append(ticker) or "snap")
    assert sources.get_chain("XYZ", "opra") == "snap"
    assert seen == ["XYZ"]


def test_quote_window_ends_at_the_close(tmp_path, ledger):
    fake = FakeDatabento([MON])
    opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    quotes = next(b for b in fake.bought if b["schema"] == "cbbo-1m")
    assert quotes["end"] == _utc("2026-11-23T21:00:00+00:00")
    assert quotes["end"] - quotes["start"] == opra.QUOTE_WINDOW
    assert quotes["symbols"] == ["XYZ.OPT"] and quotes["stype_in"] == "parent"


# ------------------------------------------------------------------ review fixes
@pytest.mark.parametrize(
    ("day", "half"),
    [
        (date(2026, 11, 27), True),  # day after Thanksgiving
        (date(2027, 11, 26), True),
        (date(2026, 11, 26), False),  # Thanksgiving itself is a holiday
        (date(2026, 11, 20), False),
        (date(2026, 12, 24), True),  # Thursday
        (date(2027, 12, 24), False),  # Friday: the observed Christmas holiday
        (date(2025, 7, 3), True),  # Thursday
        (date(2026, 7, 3), False),  # Friday: the observed Independence Day holiday
    ],
)
def test_is_half_day(day, half):
    assert opra.is_half_day(day) is half


def test_a_half_day_closes_at_one():
    # Monday 2026-11-30 at the open: the released session is Friday's half day.
    assert opra.session_as_of(_utc("2026-11-30T14:30:00+00:00")) == _utc("2026-11-27T18:00:00+00:00")


def test_contracts_are_cached_when_the_underlying_price_fails(tmp_path, ledger):
    fake = FakeDatabento([MON])
    fake.tables.pop("ohlcv-1m")
    with pytest.raises(RuntimeError, match="no XYZ price"):
        opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert (tmp_path / "XYZ" / "20261123_2100.parquet").exists()

    again = FakeDatabento([MON])
    snap = opra.chain("XYZ", client=again, cache_dir=tmp_path)
    assert [b["schema"] for b in again.bought] == ["ohlcv-1m"]
    assert snap.underlying == 89.1 and snap.frame.height == 3

    third = FakeDatabento([])
    assert opra.chain("XYZ", client=third, cache_dir=tmp_path).underlying == 89.1
    assert third.bought == []


def test_a_session_bought_without_quotes_is_not_bought_again(tmp_path, ledger):
    fake = FakeDatabento([MON, FRI])
    fake.tables["cbbo-1m"] = [_quotes(FRI)]  # Monday lists contracts but has no quotes
    snap = opra.chain("XYZ", client=fake, cache_dir=tmp_path)
    assert snap.fetched_at == _utc("2026-11-20T21:00:00+00:00")
    assert (tmp_path / "XYZ" / "20261123_2100.parquet").exists()

    again = FakeDatabento([])
    assert opra.chain("XYZ", client=again, cache_dir=tmp_path).frame.equals(snap.frame)
    assert again.bought == []


def test_a_damaged_cache_file_is_bought_again(tmp_path, ledger):
    folder = tmp_path / "XYZ"
    folder.mkdir()
    (folder / "20261123_2100.parquet").write_bytes(b"cut off")
    snap = opra.chain("XYZ", client=FakeDatabento([MON]), cache_dir=tmp_path)
    assert snap.frame.height == 3
    assert opra._read_cache(folder / "20261123_2100.parquet") is not None
    assert not list(folder.glob("*.tmp"))
