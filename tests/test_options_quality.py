"""Quote quality, the liquidity table and the closing-trades view."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from markets_workbench.options import chains, history, quality
from markets_workbench.options import synthetic as fx

#: 16:00 ET on the fixture's day, and a time after hours that night.
CLOSE = datetime(2026, 11, 18, 21, 0, tzinfo=UTC)
NIGHT = datetime(2026, 11, 19, 5, 30, tzinfo=UTC)


def _priced(frame: pl.DataFrame | None = None):
    snap = fx.snapshot()
    if frame is not None:
        snap = replace(snap, frame=frame)
    return chains.enrich(snap, rate=fx.RATE)


def _overnight(frame: pl.DataFrame) -> pl.DataFrame:
    """Yahoo after midnight: no bids or asks, last trades from near the close."""
    return frame.with_columns(
        pl.lit(0.0).alias("bid"),
        pl.lit(0.0).alias("ask"),
        pl.lit(CLOSE - timedelta(minutes=10)).alias("quote_time"),
    )


def test_a_fully_quoted_chain_is_reliable():
    grade = quality.assess(_priced())
    assert grade.verdict == "reliable"
    assert grade.near_share > 0.9 and grade.call_share > 0.9 and grade.put_share > 0.9
    assert grade.reasons[0].endswith("have a usable quote")


def test_a_chain_without_quotes_is_not_reliable():
    grade = quality.assess(_priced(_overnight(fx.chain_frame())), market_open=False)
    assert grade.verdict == "not reliable"
    assert grade.near_usable == 0
    assert any(r.startswith("0 of") for r in grade.reasons)
    assert grade.reasons[-1] == "market closed: prices are from the last session"


def test_a_missing_side_is_not_reliable():
    frame = fx.chain_frame().with_columns(
        pl.when(pl.col("right") == "put").then(0.0).otherwise(pl.col("bid")).alias("bid")
    )
    grade = quality.assess(_priced(frame))
    assert grade.verdict == "not reliable"
    assert grade.put_share == 0.0
    assert any("usable put quotes" in r for r in grade.reasons)


@pytest.mark.parametrize("absent", ["put", "call"])
def test_a_side_with_no_contracts_at_all_is_not_reliable(absent):
    """Rows of one side removed entirely (not just unquoted): its share is None, which is
    missing coverage, so the verdict cannot be reliable."""
    frame = fx.chain_frame().filter(pl.col("right") != absent)
    grade = quality.assess(_priced(frame))
    assert grade.verdict == "not reliable"
    assert getattr(grade, f"{absent}_share") is None
    assert any(f"no {absent} contracts near the money" in r for r in grade.reasons)


def test_wide_spreads_call_for_care():
    frame = fx.chain_frame().with_columns(
        (pl.col("last") * 0.85).alias("bid"), (pl.col("last") * 1.15).alias("ask")
    )
    grade = quality.assess(_priced(frame))
    assert grade.verdict == "use with care"
    assert grade.median_spread == pytest.approx(0.30)
    assert any(r.startswith("median spread 30%") for r in grade.reasons)


def test_liquidity_by_expiry():
    month = fx.expiries()[1]
    frame = fx.chain_frame().with_columns(
        pl.when(pl.col("expiry") == month).then(0.0).otherwise(pl.col("bid")).alias("bid")
    )
    table = quality.by_expiry(_priced(frame))
    assert table.schema == pl.Schema(quality.LIQUIDITY_SCHEMA)
    assert table.get_column("expiry").to_list() == fx.expiries()
    assert table.get_column("status").to_list() == ["ok", "thin", "ok"]
    assert table.item(1, "near_usable_share") == 0.0
    assert table.item(0, "open_interest") == (100 + 120) * len(fx.STRIKES)


def test_session_close_and_closing_trades():
    snap = replace(fx.snapshot(), frame=_overnight(fx.chain_frame()))
    assert quality.session_close(snap) == CLOSE
    traded = quality.closing_trades(snap)
    assert traded.priced_from == "closing trades" and traded.fetched_at == CLOSE
    row = traded.frame.row(0, named=True)
    assert row["bid"] == row["ask"] == row["last"]
    grade = quality.assess(chains.enrich(traded, rate=fx.RATE))
    assert grade.verdict == "use with care"
    assert any("last 30 minutes" in r for r in grade.reasons)


def test_closing_trades_ignore_old_trades():
    frame = _overnight(fx.chain_frame()).with_columns(
        pl.when(pl.col("strike") == 100.0)
        .then(pl.col("quote_time"))
        .otherwise(pl.col("quote_time") - timedelta(hours=3))
        .alias("quote_time")
    )
    traded = quality.closing_trades(replace(fx.snapshot(), frame=frame))
    priced = traded.frame.filter(pl.col("bid").is_not_null())
    assert priced.get_column("strike").unique().to_list() == [100.0]
    stale = _overnight(fx.chain_frame()).with_columns(pl.lit(0.0).alias("last"))
    assert quality.closing_trades(replace(fx.snapshot(), frame=stale)) is None


def test_a_schwab_chain_is_never_priced_from_closing_trades():
    """Schwab's quote_time is the quote's update time and its last may be days old, so a
    fresh quote must not turn a stale trade into a closing price; the quotes stay the view."""
    overnight = _overnight(fx.chain_frame(source="schwab"))
    snap = replace(fx.snapshot(source="schwab"), frame=overnight)
    assert quality.closing_trades(snap) is None
    shown = quality.choose(snap, mode="closing trades", now=CLOSE + timedelta(hours=8))
    assert shown is snap and shown.priced_from != "closing trades"
    for source in sorted(quality.TRADE_TIMED_SOURCES):
        timed = replace(fx.snapshot(source=source), frame=_overnight(fx.chain_frame()))
        assert quality.closing_trades(timed) is not None, source


def test_choose_picks_the_closing_trades_only_when_quotes_fail_after_hours():
    quoted = fx.snapshot()
    unquoted = replace(quoted, frame=_overnight(fx.chain_frame()))
    open_hours = datetime(2026, 11, 18, 18, 0, tzinfo=UTC)  # 13:00 ET Wednesday
    assert quality.choose(unquoted, now=open_hours) is unquoted
    assert quality.choose(quoted, now=NIGHT) is quoted
    assert quality.choose(unquoted, now=NIGHT).priced_from == "closing trades"
    assert quality.choose(unquoted, mode="quotes", now=NIGHT) is unquoted
    near_close = replace(
        quoted,
        frame=quoted.frame.with_columns(pl.lit(CLOSE - timedelta(minutes=5)).alias("quote_time")),
    )
    assert quality.choose(near_close, mode="closing trades", now=open_hours).priced_from == (
        "closing trades"
    )
    # The fixture's own trades are at 15:00 ET, outside the window: nothing to price from.
    assert quality.choose(quoted, mode="closing trades", now=open_hours) is quoted
    with pytest.raises(ValueError, match="unknown prices mode"):
        quality.choose(quoted, mode="last", now=NIGHT)


def test_history_records_quality_and_skips_unreliable_previous(tmp_path):
    basis = history.Basis(rate=fx.RATE, rate_label="flat", dividend_yield=0.0)
    first = history.record(fx.snapshot(), basis, base=tmp_path)
    assert first.current["quality"] == "reliable" and first.current["near_usable_share"] > 0.9
    night = replace(fx.snapshot(fetched=NIGHT), frame=_overnight(fx.chain_frame()))
    second = history.record(night, basis, base=tmp_path)
    assert second.current["quality"] == "not reliable"
    later = fx.snapshot(fetched=NIGHT + timedelta(hours=10))
    third = history.record(later, basis, base=tmp_path)
    assert third.previous["fetched_at"] == fx.FETCHED  # the unreliable night row is skipped
