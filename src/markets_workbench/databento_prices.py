"""Databento-backed price fetching.

An optional, licensed alternative to the free yfinance price path, which stays the
default behind ``read.get_prices(source="yfinance")``.

Two datasets, split by job:
- ``EQUS.SUMMARY`` — official consolidated end-of-day OHLCV (auction closes,
  full consolidated volume) for completed sessions. EQUS.MINI's daily bars are
  NOT used here: they span extended hours on a subset of venues, so an earnings
  night lands in that day's close (observed 13.6% off the official close).
- ``EQUS.MINI`` — the bundle with explicit external-redistribution rights;
  supplies today's in-progress session as 1-minute bars, filtered to regular
  trading hours and aggregated to one partial daily bar (mirroring yfinance's
  intraday behavior). Its subset-venue volume understates the consolidated
  tape; the SUMMARY bar replaces it once the session's EOD data lands.

Cost hygiene (soft guards; the portal monthly limit is the backstop):
- Every query is priced with ``metadata.get_cost`` before it runs and refused if
  it would push today's accrued spend past ``MW_DATABENTO_DAILY_BUDGET`` (USD).
- Spend accrues in ``.data/databento_spend.json`` of the clone, so the cap counts every
  purchase made from it. CI runners start with a fresh ``.data/``, so there the guard
  only caps a single workflow run.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time as clock
import warnings
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import date, datetime, time, timedelta, timezone
from time import sleep

import databento as db
import polars as pl
import requests
from databento.common.error import BentoError, BentoServerError

from markets_workbench import utils

#: Official consolidated EOD prices — completed sessions.
DATASET_DAILY = "EQUS.SUMMARY"

#: US Equities Mini (explicit redistribution rights) — today's partial bar.
DATASET_INTRADAY = "EQUS.MINI"

DAILY_BUDGET_ENV = "MW_DATABENTO_DAILY_BUDGET"
DEFAULT_DAILY_BUDGET_USD = 0.25

_SCHEMA = {
    "date": pl.Date,
    "ticker": pl.String,
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}


def _get_client() -> db.Historical:
    key = utils.get_env("DATABENTO_API_KEY")
    if not key:
        raise RuntimeError(
            "DATABENTO_API_KEY is not set. Add it to .env locally (see .env.example) "
            "or to GitHub Actions secrets in CI."
        )
    return db.Historical(key=key)


def _with_retry(fn, *, attempts: int = 3, backoff_s: float = 2.0):
    """Run ``fn()``, retrying transient Databento server errors (5xx) with backoff.

    Weekly jobs die on one-off 504s from Databento's gateway (observed on both
    ``timeseries.get_range`` and ``metadata.get_dataset_range``). Client errors
    (auth, bad params) are not retried — those fail fast.
    """
    for attempt in range(attempts):
        try:
            return fn()
        except BentoServerError:
            if attempt == attempts - 1:
                raise
            sleep(backoff_s * 2**attempt)


def _parse_ts(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        ts = value
    else:
        ts = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def _end_from_range(rng: dict, schema: str) -> datetime:
    """Pull a schema's availability end from a get_dataset_range payload.

    Schemas lag the dataset's top-level end (e.g. Monday morning the dataset
    end has advanced while ohlcv-1d still stops at Friday's close), and
    get_range 422s beyond the schema end — so the per-schema value is the one
    that must cap requests.
    """
    schema_rng = (rng.get("schema") or {}).get(schema) or {}
    return _parse_ts(schema_rng.get("end") or rng.get("end") or rng.get("end_date"))


def get_available_end(dataset: str, schema: str, client: db.Historical | None = None) -> datetime:
    """Return the last timestamp available for ``schema`` in ``dataset`` (UTC).

    Databento's historical API lags real time; checking this before a pull
    tells us how fresh the data is and lets callers skip redundant requests.
    """
    client = client or _get_client()
    rng = _with_retry(lambda: client.metadata.get_dataset_range(dataset=dataset))
    return _end_from_range(rng, schema)


def _ledger_path():
    """The day's spend ledger, one per clone: ``.data/databento_spend.json``."""
    return utils.get_project_root() / ".data" / "databento_spend.json"


def _spent_today() -> float:
    """Today's recorded spend in US dollars; 0 with no ledger yet or one from an earlier day.

    A ledger that exists but cannot be read raises ValueError instead of counting as
    nothing spent, so a damaged file never lifts the cap.
    """
    path = _ledger_path()
    try:
        text = path.read_text()
    except FileNotFoundError:
        return 0.0
    except OSError as exc:
        raise ValueError(f"Cannot read the Databento spend ledger {path}: {exc}") from exc
    damaged = (
        f"The Databento spend ledger {path} is damaged. Fix it, or delete it, which resets "
        "today's recorded spend to $0"
    )
    try:
        record = json.loads(text)
        day = record["date"]
        if not isinstance(day, str):
            raise TypeError(f"date is {day!r}")
        if day != date.today().isoformat():
            return 0.0
        usd = float(record["usd"])
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise ValueError(f"{damaged} ({exc}).") from exc
    if not math.isfinite(usd) or usd < 0:
        raise ValueError(f"{damaged} (spend {usd}).")
    return usd


def _record_spend(cost_usd: float) -> None:
    path = _ledger_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"date": date.today().isoformat(), "usd": round(_spent_today() + cost_usd, 6)}
    # Write a new file beside the ledger and swap it in, so a crash mid-write cannot leave a
    # damaged ledger behind; mkstemp gives it a fresh name that no other file can occupy.
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(json.dumps(record))
        os.replace(temporary, path)
    except BaseException:
        with suppress(OSError):
            os.unlink(temporary)
        raise


def daily_budget() -> float:
    """The daily cap in US dollars: :data:`DAILY_BUDGET_ENV` from the environment or
    ``.env``, else :data:`DEFAULT_DAILY_BUDGET_USD`. A value that is not a finite amount of
    zero or more (text, ``nan``, ``inf``, a negative number) raises ValueError rather than
    falling back, so a typo never lifts the cap: ``nan`` would fail every comparison."""
    raw = (utils.get_env(DAILY_BUDGET_ENV) or "").strip()
    if not raw:
        return DEFAULT_DAILY_BUDGET_USD
    try:
        value = float(raw)
    except ValueError:
        value = float("nan")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{DAILY_BUDGET_ENV}={raw!r} is not a dollar amount of zero or more")
    return value


def _enforce_budget(cost_usd: float) -> None:
    budget = daily_budget()
    spent = _spent_today()
    if spent + cost_usd > budget:
        raise RuntimeError(
            f"Databento daily budget exceeded: ${spent:.4f} already spent today plus "
            f"${cost_usd:.4f} for this query is over the ${budget:.2f} cap "
            f"(raise {DAILY_BUDGET_ENV} to override)."
        )


def _empty_frame(with_ts: bool = False) -> pl.DataFrame:
    schema = {"ts_event": pl.Datetime("ns", "UTC"), **_SCHEMA} if with_ts else dict(_SCHEMA)
    if with_ts:
        schema.pop("date")
    return pl.DataFrame(schema=schema)


_SPEND_LOCK = threading.Lock()

if os.name == "nt":
    import msvcrt

    def _try_lock(handle) -> bool:
        handle.seek(0)
        try:
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def _unlock(handle) -> None:
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _try_lock(handle) -> bool:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True

    def _unlock(handle) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def _ledger_lock(timeout: float = 30.0) -> Iterator[None]:
    """Hold the spend ledger alone: a thread lock for this process and an operating system
    lock on a file beside the ledger for any other one (an app and a command line can both
    buy). The system lock (``msvcrt.locking`` on Windows, ``flock`` elsewhere) belongs to
    the open file, so the system releases it when the holder closes the file or dies: a
    crash never leaves it held and nobody has to take it over, as in the options history."""
    lock = _ledger_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    deadline = clock.monotonic() + timeout
    with _SPEND_LOCK, open(lock, "a+b") as handle:
        while not _try_lock(handle):
            if clock.monotonic() > deadline:
                raise RuntimeError(
                    f"The Databento spend ledger stayed locked ({lock}); another purchase "
                    "may be running. Try again in a minute."
                )
            sleep(0.05)
        try:
            yield
        finally:
            _unlock(handle)


def _valid_quote(cost: object) -> float:
    """A cost quote as a finite, non-negative float; anything else stops the purchase.

    A NaN compares False against every bound, so it would pass both the ``max_cost`` skip and
    the budget check and reach the paid endpoint; a negative quote would lower today's
    recorded spend.
    """
    if isinstance(cost, bool) or not isinstance(cost, int | float):
        raise RuntimeError(f"Databento quoted a cost that is not a number ({cost!r}); nothing bought")
    if not math.isfinite(cost) or cost < 0:
        raise RuntimeError(f"Databento quoted an invalid cost ({cost!r}); nothing bought")
    return float(cost)


def guarded_get_range(client: db.Historical, *, max_cost: float | None = None, **query):
    """One ``timeseries.get_range`` call behind the cost guard, as a pandas frame.

    The query (``dataset``, ``schema``, ``symbols``, ``start``, ``end`` and any other
    ``get_range`` argument) is priced first with ``metadata.get_cost``; a cost that would
    push today's spend past ``MW_DATABENTO_DAILY_BUDGET`` raises before anything is bought.
    The check and the ledger entry happen together under :func:`_ledger_lock`, before the
    purchase, so two concurrent queries can never both fit under the cap; a purchase that
    then fails still counts, which errs toward spending less. A server error (5xx) is retried
    as :func:`_with_retry` would, but each attempt is checked and counted again, since a
    gateway error may still have been billed. With ``max_cost``, a query quoted above it is
    skipped and None returned, for optional extras such as open interest.
    """
    cost = _valid_quote(_with_retry(lambda: client.metadata.get_cost(**query)))
    if max_cost is not None and cost > max_cost:
        return None
    attempts, backoff_s = 3, 2.0
    for attempt in range(attempts):
        with _ledger_lock():
            _enforce_budget(cost)
            _record_spend(cost)
        try:
            data = client.timeseries.get_range(**query)
        except BentoServerError:
            if attempt == attempts - 1:
                raise
            sleep(backoff_s * 2**attempt)
        else:
            return data.to_df()
    raise AssertionError("unreachable: the last attempt returns or raises")


def _fetch_frame(
    client: db.Historical,
    dataset: str,
    symbols: list[str],
    schema: str,
    start: datetime,
    end: datetime,
) -> pl.DataFrame:
    """Cost-check, fetch, and normalize one Databento query.

    Returns a frame keyed by bar-start timestamp (``ts_event``, UTC) so callers
    decide how a bar maps to a calendar date.
    """
    if start >= end:
        return _empty_frame(with_ts=True)
    pdf = guarded_get_range(
        client, dataset=dataset, symbols=symbols, schema=schema, start=start, end=end
    )
    if pdf.empty:
        return _empty_frame(with_ts=True)
    pdf = pdf.reset_index()
    return (
        pl.from_pandas(pdf[["ts_event", "symbol", "open", "high", "low", "close", "volume"]])
        .rename({"symbol": "ticker"})
        .with_columns(pl.col("open", "high", "low", "close", "volume").cast(pl.Float64))
        .sort("ticker", "ts_event")
    )


def _regular_hours_only(bars: pl.DataFrame) -> pl.DataFrame:
    """Keep intraday bars from the regular US session (09:30–16:00 ET).

    The 16:00 minute is kept so a closing-auction print isn't dropped.
    """
    if bars.is_empty():
        return bars
    return bars.filter(
        pl.col("ts_event")
        .dt.convert_time_zone("America/New_York")
        .dt.time()
        .is_between(pl.time(9, 30), pl.time(16, 0, 59))
    )


def aggregate_intraday_to_daily(bars: pl.DataFrame) -> pl.DataFrame:
    """Roll intraday bars up into one daily bar per ticker per US-Eastern date."""
    if bars.is_empty():
        return _empty_frame()
    return (
        bars.with_columns(
            pl.col("ts_event").dt.convert_time_zone("America/New_York").dt.date().alias("date")
        )
        .sort("ticker", "ts_event")
        .group_by("ticker", "date", maintain_order=True)
        .agg(
            pl.col("open").first(),
            pl.col("high").max(),
            pl.col("low").min(),
            pl.col("close").last(),
            pl.col("volume").sum(),
        )
        .select(*_SCHEMA)
    )


#: Databento caps symbols per historical request; larger universes must be chunked.
MAX_SYMBOLS_PER_REQUEST = 2000


def get_cost(
    tickers: list[str],
    start: date,
    end: date,
    *,
    chunk_size: int = MAX_SYMBOLS_PER_REQUEST,
    client: db.Historical | None = None,
) -> float:
    """Quote (USD) for EQUS.SUMMARY daily bars over [start, end] without purchasing.

    Metadata-only: nothing is fetched and the spend ledger is untouched. Symbols are
    quoted in chunks of ``chunk_size`` and summed, and the window is capped at the
    dataset's available end exactly as :func:`get_prices` does, so the quote matches the
    daily leg of a real pull (the intraday tail is not quoted).
    """
    client = client or _get_client()
    start_dt = datetime.combine(start, time.min, tzinfo=timezone.utc)
    request_end = datetime.combine(end + timedelta(days=1), time.min, tzinfo=timezone.utc)
    daily_end = min(request_end, get_available_end(DATASET_DAILY, "ohlcv-1d", client))
    if start_dt >= daily_end or not tickers:
        return 0.0
    total = 0.0
    for offset in range(0, len(tickers), chunk_size):
        chunk = tickers[offset : offset + chunk_size]
        total += float(
            _with_retry(
                lambda: client.metadata.get_cost(
                    dataset=DATASET_DAILY,
                    symbols=chunk,
                    schema="ohlcv-1d",
                    start=start_dt,
                    end=daily_end,
                )
            )
        )
    return total


def get_prices(tickers: list[str], start: date, end: date) -> pl.DataFrame:
    """Fetch daily OHLCV from Databento, schema-compatible with ``read.clean_yf_tickers``.

    Completed sessions come from EQUS.SUMMARY daily bars (official closes). If
    the requested window extends past the last daily bar (i.e. today,
    mid-session), the tail is built from EQUS.MINI 1-minute bars restricted to
    regular trading hours, mirroring yfinance's intraday partial daily bar.
    That tail is best-effort: when Databento refuses it (a weekday exchange
    holiday has no symbols to resolve, the gateway is down, or the connection
    drops) a warning is issued and the frame ends at the last official close.

    Callers go through ``read.get_prices``, which normalizes a single ticker
    string into a list.

    Args:
        tickers: Ticker symbols
        start: Start date for data fetch
        end: End date for data fetch (inclusive)

    Returns:
        Polars DataFrame with columns: [date, ticker, open, high, low, close, volume]
    """
    client = _get_client()

    start_dt = datetime.combine(start, time.min, tzinfo=timezone.utc)
    # get_range's end is exclusive and must not pass the dataset's available end.
    request_end = datetime.combine(end + timedelta(days=1), time.min, tzinfo=timezone.utc)
    daily_end = min(request_end, get_available_end(DATASET_DAILY, "ohlcv-1d", client))

    daily = _fetch_frame(client, DATASET_DAILY, tickers, "ohlcv-1d", start_dt, daily_end)
    # Daily bars are stamped at the UTC start of the trading date.
    frames = [
        daily.with_columns(pl.col("ts_event").dt.date().alias("date")).select(*_SCHEMA)
        if not daily.is_empty()
        else _empty_frame()
    ]

    last_daily = frames[0].get_column("date").max() if not frames[0].is_empty() else None
    # The tail covers only what EQUS.SUMMARY cannot yet: never earlier than its available
    # end, so a ticker with no daily bars (or none lately) does not buy months of minutes.
    tail_start = max(
        datetime.combine(
            (last_daily + timedelta(days=1)) if last_daily else start, time.min, tzinfo=timezone.utc
        ),
        daily_end,
    )
    try:
        intraday_end = min(request_end, get_available_end(DATASET_INTRADAY, "ohlcv-1m", client))
        if tail_start < intraday_end:
            minute_bars = _fetch_frame(
                client, DATASET_INTRADAY, tickers, "ohlcv-1m", tail_start, intraday_end
            )
            frames.append(aggregate_intraday_to_daily(_regular_hours_only(minute_bars)))
    except (BentoError, requests.RequestException) as exc:
        # Today's partial bar is an extra. On a weekday exchange holiday no symbol
        # resolves and Databento answers 422 symbology_invalid_request; a gateway can
        # also 5xx past the retries. The SDK passes connection errors and timeouts
        # through as requests exceptions, and a download cut off mid-stream comes back
        # as the base BentoError. In every case the last official close is the right
        # answer, so a report or page must not stop here. The budget guard's RuntimeError
        # is deliberately not caught.
        warnings.warn(f"Skipped today's intraday bar from {DATASET_INTRADAY}: {exc}", stacklevel=2)

    return pl.concat(frames, how="vertical").sort("ticker", "date")
