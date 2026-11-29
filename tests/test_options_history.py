"""The options snapshot history and the live helpers."""

from __future__ import annotations

import dataclasses
import threading
from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from markets_workbench import utils
from markets_workbench.options import chains, history, live, pricing
from markets_workbench.options import synthetic as fx

BASIS = history.Basis(rate=fx.RATE, rate_label="flat", dividend_yield=0.0)


# ---------------------------------------------------------------------------- record
@pytest.mark.parametrize(
    "ticker", ["", "  ", ".", "..", "../..", "a/b", "a\\b", "D:/BACKUPS", "C:", "../TEST"]
)
def test_record_refuses_a_ticker_that_could_name_another_folder(tmp_path, ticker):
    """A typed ticker becomes a folder that record() prunes, so a path never gets that far."""
    base = tmp_path / "snapshots"
    snapshot = dataclasses.replace(fx.snapshot(), ticker=ticker)
    with pytest.raises(ValueError, match="not a ticker the snapshot history can store"):
        history.record(snapshot, BASIS, base=base)
    assert not base.exists() or not any(base.rglob("*"))  # refused before any write


@pytest.mark.parametrize("ticker", ["^SPX", "$SPX", "BRK.B", "BRK-B"])
def test_index_and_share_class_symbols_still_record(tmp_path, ticker):
    history.record(dataclasses.replace(fx.snapshot(), ticker=ticker), BASIS, base=tmp_path)
    assert (tmp_path / ticker / history.SUMMARY_FILE).is_file()


def test_record_saves_the_chain_and_one_row_per_fetch(tmp_path):
    first = history.record(fx.snapshot(), BASIS, base=tmp_path)
    assert first.previous is None and first.rows.height == 1
    chain_file = tmp_path / "TEST" / "2026-11-18" / "150000000000_yfinance.parquet"
    saved = pl.read_parquet(chain_file)
    assert saved.height == fx.snapshot().frame.height
    assert saved.get_column("underlying").unique().to_list() == [fx.SPOT]
    assert not list(tmp_path.rglob("*.tmp"))

    later = fx.snapshot(fetched=fx.FETCHED + timedelta(minutes=5), spot=101.0)
    second = history.record(later, BASIS, base=tmp_path)
    again = history.record(later, BASIS, base=tmp_path)  # the same fetch: no new row
    assert second.previous["fetched_at"] == fx.FETCHED
    assert again.rows.height == 2
    assert second.current["underlying"] == 101.0
    assert second.current["rate_basis"] == "flat" and second.current["dividend_yield"] == 0.0


def test_previous_comes_from_the_same_source_only(tmp_path):
    history.record(fx.snapshot(), BASIS, base=tmp_path)
    schwab_later = fx.snapshot(fetched=fx.FETCHED + timedelta(minutes=1), source="schwab")
    rec = history.record(schwab_later, BASIS, base=tmp_path)
    assert rec.previous is None
    assert rec.rows.get_column("source").to_list() == ["schwab"]
    assert history.load_rows("test", base=tmp_path).height == 2
    assert history.load_rows("TEST", source="yfinance", base=tmp_path).height == 1


def test_history_is_on_the_basis_whatever_the_page_prices_with(tmp_path):
    rec = history.record(fx.snapshot(), BASIS, base=tmp_path)
    other = chains.summary(chains.enrich(fx.snapshot(), rate=0.10, dividend_yield=0.03))
    assert rec.current["atm_iv_30d"] != pytest.approx(other["atm_iv_30d"], abs=1e-6)
    assert rec.current["atm_iv_30d"] == pytest.approx(
        chains.summary(chains.enrich(fx.snapshot(), rate=fx.RATE))["atm_iv_30d"]
    )


def test_price_does_not_touch_the_history(tmp_path, monkeypatch):
    monkeypatch.setenv(history.ROOT_ENV, str(tmp_path))
    rec = history.price(fx.snapshot(), BASIS)
    assert rec.previous is None and rec.rows.is_empty() and not any(tmp_path.iterdir())


def test_an_older_summary_file_gains_new_columns_as_nulls(tmp_path):
    folder = tmp_path / "TEST"
    folder.mkdir()
    old = pl.DataFrame(
        {
            "ticker": ["TEST"],
            "fetched_at": [fx.FETCHED - timedelta(days=1)],
            "source": ["yfinance"],
            "atm_iv_30d": [0.5],
            "retired_column": [1],
        }
    )
    old.write_parquet(folder / history.SUMMARY_FILE)
    rows = history.read_rows(folder / history.SUMMARY_FILE)
    assert rows.schema == pl.Schema(history.HISTORY_SCHEMA)
    assert rows.item(0, "atm_iv_30d") == 0.5 and rows.item(0, "front_one_sd_move_pct") is None
    rec = history.record(fx.snapshot(), BASIS, base=tmp_path)
    # The old row is kept but has no recorded basis, so it is never a "previous".
    assert rec.rows.height == 2 and rec.previous is None


def test_prune_keeps_recent_chain_folders(tmp_path):
    folder = tmp_path / "TEST"
    for day in ("2026-09-01", "2026-10-20", "2026-11-18"):
        (folder / day).mkdir(parents=True)
    (folder / "notes").mkdir()
    removed = history.prune(folder, today=date(2026, 11, 18), keep_days=30)
    assert [p.name for p in removed] == ["2026-09-01"]
    assert sorted(p.name for p in folder.iterdir()) == ["2026-10-20", "2026-11-18", "notes"]


def test_snapshot_root_override(monkeypatch, tmp_path):
    monkeypatch.setenv(history.ROOT_ENV, str(tmp_path))
    assert history.root() == tmp_path


def test_standard_basis():
    assert history.standard_basis(None).rate == pricing.DEFAULT_RATE
    assert history.standard_basis(None, 0.01).rate_label == "flat"


# ---------------------------------------------------------------------------- live
def test_market_hours_and_age():
    assert live.market_open(datetime(2026, 11, 18, 15, 0, tzinfo=UTC))  # 10:00 ET Wednesday
    assert not live.market_open(datetime(2026, 11, 18, 21, 30, tzinfo=UTC))  # 16:30 ET
    assert not live.market_open(datetime(2026, 11, 21, 16, 0, tzinfo=UTC))  # Saturday
    assert live.market_open(datetime(2026, 11, 18, 15, 0))  # naive reads as UTC
    assert live.age_text(42) == "42s"
    assert live.age_text(185) == "3m 05s"
    assert live.age_text(7440) == "2h 04m"


def test_status_line_names_time_load_and_age():
    snap = fx.snapshot()
    line = live.status_line(snap, fx.FETCHED + timedelta(seconds=70))
    assert "2026-11-18 15:00:00 ET" in line
    assert "loaded in 1.2 s" in line and "age 1m 10s" in line and "15:00:00 ET." in line
    assert "yfinance (Yahoo quotes, may be delayed)" in line


def test_watch_list(tmp_path):
    assert live.load_watch_list(tmp_path / "missing.toml").default == "SPY"
    path = tmp_path / "options.toml"
    path.write_text(
        'tickers = ["xyz"]\ndefault = "abc"\nemail = ["ABC"]\n'
        '[notes]\nabc = "IPO"\n[dividend_yield]\nko = 0.03\n'
    )
    watch = live.load_watch_list(path)
    assert watch.tickers == ("ABC", "XYZ") and watch.default == "ABC"
    assert watch.email == ("ABC",) and watch.notes == {"ABC": "IPO"}
    assert watch.yield_for("ko") == 0.03 and watch.yield_for("ABC") == 0.0


def test_watch_list_reads_dotted_tickers(tmp_path):
    path = tmp_path / "options.toml"
    path.write_text('[dividend_yield]\nBRK.B = 0.01\n"BF.B" = 0.02\n[notes]\nbrk.b = "Class B"\n')
    watch = live.load_watch_list(path)
    assert watch.yield_for("BRK.B") == 0.01 and watch.yield_for("bf.b") == 0.02
    assert watch.notes == {"BRK.B": "Class B"}


def test_two_fetches_in_one_second_keep_both_chain_files(tmp_path):
    history.record(fx.snapshot(), BASIS, base=tmp_path)
    history.record(
        fx.snapshot(fetched=fx.FETCHED + timedelta(milliseconds=200)), BASIS, base=tmp_path
    )
    files = sorted(p.name for p in (tmp_path / "TEST" / "2026-11-18").iterdir())
    assert files == ["150000000000_yfinance.parquet", "150000200000_yfinance.parquet"]


def test_previous_needs_the_same_basis(tmp_path):
    history.record(fx.snapshot(), BASIS, base=tmp_path)
    other = history.Basis(rate=fx.RATE, rate_label="flat", dividend_yield=0.01)
    second = history.record(
        fx.snapshot(fetched=fx.FETCHED + timedelta(minutes=1)), other, base=tmp_path
    )
    assert second.previous is None  # a yield edit is not a market move
    third = history.record(
        fx.snapshot(fetched=fx.FETCHED + timedelta(minutes=2)), BASIS, base=tmp_path
    )
    assert third.previous["fetched_at"] == fx.FETCHED
    assert third.rows.height == 3


def test_concurrent_saves_keep_every_row(tmp_path):
    fetches = [fx.snapshot(fetched=fx.FETCHED + timedelta(seconds=i)) for i in range(6)]
    errors = []

    def save(snap):
        try:
            history.record(snap, BASIS, base=tmp_path)
        except Exception as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(s,)) for s in fetches]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert history.load_rows("TEST", base=tmp_path).height == 6
    assert not list(tmp_path.rglob("*.tmp"))


def test_a_lock_file_left_by_a_crash_does_not_block(tmp_path):
    # The lock is the operating system's, on the open file: a leftover file holds nothing.
    folder = tmp_path / "TEST"
    folder.mkdir()
    (folder / history.LOCK_FILE).write_bytes(b"left over")
    assert history.record(fx.snapshot(), BASIS, base=tmp_path).rows.height == 1


def test_a_writer_waits_for_the_lock_holder(tmp_path):
    done = threading.Event()

    def save():
        history.record(fx.snapshot(), BASIS, base=tmp_path)
        done.set()

    with history._locked(tmp_path / "TEST"):
        writer = threading.Thread(target=save)
        writer.start()
        assert not done.wait(0.5)  # blocked while the lock is held
    writer.join(10)
    assert done.is_set()
    assert history.load_rows("TEST", base=tmp_path).height == 1


def test_a_relative_root_is_read_from_the_project_root(monkeypatch):
    monkeypatch.setenv(history.ROOT_ENV, "scratch/snapshots")
    assert history.root() == utils.get_project_root() / "scratch" / "snapshots"


def test_watch_list_groups(tmp_path):
    path = tmp_path / "options.toml"
    path.write_text(
        'default = "msft"\n[groups]\n"Watch names" = ["abc", "XYZ"]\n'
        '"Mega caps" = ["AAPL", "MSFT"]\n"Empty" = []\n[dividend_yield]\nMSFT = 0.007\n'
    )
    watch = live.load_watch_list(path)
    assert list(watch.groups) == ["Watch names", "Mega caps"]
    assert watch.tickers == ("ABC", "XYZ", "AAPL", "MSFT")
    assert watch.default == "MSFT" and watch.group_of("msft") == "Mega caps"
    assert watch.email == ("MSFT",)
    assert watch.has_yield("MSFT") and not watch.has_yield("AAPL")
    added = watch.with_group("Added names", ["test", "TEST", "demo"], position=1)
    assert list(added.groups) == ["Watch names", "Added names", "Mega caps"]
    assert added.groups["Added names"] == ("TEST", "DEMO")
    assert watch.with_group("Nothing", []) is watch


def test_an_empty_watch_list_falls_back_to_the_defaults(tmp_path):
    path = tmp_path / "options.toml"
    path.write_text("tickers = []\nemail = []\n")
    watch = live.load_watch_list(path)
    assert watch.tickers == ("SPY",) and watch.default == "SPY" and watch.email == ("SPY",)


@pytest.mark.parametrize(
    "text, message",
    [
        ('[dividend_yield]\nKO = "3%"\n', "dividend_yield for KO must be a number"),
        ('tickers = "SPY"\n', "tickers must be a list"),
        ('groups = ["SPY"]\n', "[groups] must be a table"),
        ("tickers = [\n", "not valid TOML"),
    ],
)
def test_a_malformed_watch_list_names_the_problem(tmp_path, text, message):
    path = tmp_path / "options.toml"
    path.write_text(text)
    with pytest.raises(live.WatchListError, match=message.replace("[", r"\[")):
        live.load_watch_list(path)
