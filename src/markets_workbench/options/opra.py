"""Option chains from OPRA through Databento (network, cost-guarded).

Databento's ``OPRA.PILLAR`` dataset is the consolidated feed of every US options exchange.
Without a live OPRA license it sells only the sessions it has released: a request past the
start of today's session is refused, so this source gives the chain at the close of the
last released regular session, never live quotes. It is the source that works when Yahoo
has not yet picked up a new listing.

For one session :func:`chain` buys, through
:func:`markets_workbench.databento_prices.guarded_get_range` (the daily budget and the spend
ledger):

- ``definition``: the contracts listed that day; only standard contracts, whose OSI root
  is the ticker, are kept (an adjusted root such as ``ANT1`` is dropped);
- ``cbbo-1m``: the consolidated best bid and offer, one row per contract a minute, of
  which the last in the :data:`QUOTE_WINDOW` before the close is kept, with the last trade;
- ``statistics``: open interest, only when quoted at :data:`OPEN_INTEREST_MAX_USD` or less
  (it is the costly schema: about $0.05 for a chain of some 3,700 contracts);
- the underlying's last one-minute close from ``EQUS.MINI``.

A session is cached on disk (:func:`root`) as soon as its contracts are bought, so a
refresh never buys it twice: a session bought with no usable quotes is cached empty, and a
missing underlying price is fetched alone on the next load. A session with no contracts or
no quotes (a holiday, or before a listing) steps back a weekday, at most
:data:`MAX_SESSIONS` sessions. The close is 16:00 ET, or 13:00 ET on the exchanges' half
days (:func:`is_half_day`). Rows carry ``source="opra"``, restricted by
:mod:`markets_workbench.provenance`: OPRA data needs OPRA's own agreement to be published.
"""

from __future__ import annotations

import time
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from pathlib import Path

import polars as pl
from databento.common.error import BentoClientError

from markets_workbench import databento_prices as dbp
from markets_workbench import utils
from markets_workbench.options import history
from markets_workbench.options.pricing import EASTERN
from markets_workbench.options.snapshot import (
    CHAIN_SCHEMA,
    ChainSnapshot,
    ChainUnavailable,
    finish,
)

DATASET = "OPRA.PILLAR"
QUOTE_SCHEMA = "cbbo-1m"
#: The quotes kept are the last of each contract in this window before the close.
QUOTE_WINDOW = timedelta(minutes=5)
#: Open interest is skipped (left empty) when Databento quotes more than this for it.
OPEN_INTEREST_MAX_USD = 0.02
#: Sessions tried, newest first, before the ticker counts as having no listed options.
MAX_SESSIONS = 3
#: Databento's ``StatType.OPEN_INTEREST``.
OPEN_INTEREST_STAT = 9
SESSION_OPEN = clock(9, 30)
SESSION_CLOSE = clock(16, 0)
#: The close on a half day (equity options stop trading with the stocks).
HALF_DAY_CLOSE = clock(13, 0)
SOURCE = "opra"
#: Databento's error code when a parent symbol does not resolve in the requested window.
SYMBOL_NOT_FOUND = "symbology_invalid_request"


def root() -> Path:
    """The session cache: the gitignored ``.data/options/opra/chains/``, one folder per
    ticker."""
    return utils.get_project_root() / ".data" / "options" / "opra" / "chains"


def _previous_weekday(day: date) -> date:
    day -= timedelta(days=1)
    while day.weekday() >= 5:
        day -= timedelta(days=1)
    return day


def is_half_day(day: date) -> bool:
    """Whether US equity and equity option markets close at 13:00 ET on ``day`` (pure).

    The recurring half days: the day after Thanksgiving, and 3 July and 24 December when
    they fall on Monday to Thursday (on a Friday each is the observed holiday, and on a
    weekend there is no session).
    """
    if day.month == 11:
        first = date(day.year, 11, 1)
        thanksgiving = first + timedelta(days=(3 - first.weekday()) % 7 + 21)
        return day == thanksgiving + timedelta(days=1)
    if (day.month, day.day) in {(7, 3), (12, 24)}:
        return day.weekday() <= 3
    return False


def _close_of(day: date) -> datetime:
    close = HALF_DAY_CLOSE if is_half_day(day) else SESSION_CLOSE
    return datetime.combine(day, close, tzinfo=EASTERN).astimezone(UTC)


def session_as_of(available_end: datetime) -> datetime:
    """The latest regular-session moment (UTC) Databento has released (pure).

    ``available_end`` is the end of the ``cbbo-1m`` archive. When it falls on a weekend or
    at or before a weekday's 09:30 ET open, that is the previous weekday's close;
    otherwise the earlier of ``available_end`` and that day's close (an intraday end needs a
    live license).
    """
    local = available_end.astimezone(EASTERN)
    day = local.date()
    if day.weekday() >= 5 or local.time() <= SESSION_OPEN:
        return _close_of(_previous_weekday(day))
    return min(available_end.astimezone(UTC), _close_of(day))


def previous_session(as_of: datetime) -> datetime:
    """The close of the weekday before ``as_of``'s session (pure)."""
    return _close_of(_previous_weekday(as_of.astimezone(EASTERN).date()))


def _frame(pdf) -> pl.DataFrame:
    """A Databento pandas frame as polars, its index (the receive time) as a column."""
    if pdf is None or pdf.empty:
        return pl.DataFrame()
    return pl.from_pandas(pdf.reset_index())


def _positive(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.Float64)
    return pl.when(value.is_finite() & (value > 0)).then(value).otherwise(None)


def build_frame(
    defs: pl.DataFrame,
    quotes: pl.DataFrame,
    stats: pl.DataFrame | None,
    ticker: str,
) -> pl.DataFrame:
    """One session's contracts in :data:`~markets_workbench.options.snapshot.CHAIN_SCHEMA`
    (pure).

    ``defs``, ``quotes`` and ``stats`` are the ``definition``, ``cbbo-1m`` and
    ``statistics`` records as polars frames with ``ts_recv`` as a column. A contract with no
    quote in the window keeps empty quotes; a bid or ask of zero or less is empty.
    """
    if defs.is_empty():
        return pl.DataFrame(schema=CHAIN_SCHEMA)
    contracts = (
        defs.sort("ts_recv")
        .unique("instrument_id", keep="last", maintain_order=True)
        .filter(
            (pl.col("underlying") == ticker)
            & (pl.col("raw_symbol").str.slice(0, 6).str.strip_chars() == ticker)
            & pl.col("instrument_class").is_in(["C", "P"])
        )
        .select(
            "instrument_id",
            pl.col("raw_symbol").str.replace_all(" ", "").alias("contract"),
            pl.col("expiration").dt.date().alias("expiry"),
            pl.col("strike_price").cast(pl.Float64).alias("strike"),
            pl.when(pl.col("instrument_class") == "C")
            .then(pl.lit("call"))
            .otherwise(pl.lit("put"))
            .alias("right"),
        )
    )
    if quotes.is_empty():
        last = pl.DataFrame(
            schema={
                "instrument_id": contracts.schema["instrument_id"],
                "bid": pl.Float64,
                "ask": pl.Float64,
                "last": pl.Float64,
                "quote_time": pl.Datetime("us", "UTC"),
            }
        )
    else:
        last = (
            quotes.sort("ts_recv")
            .group_by("instrument_id")
            .agg(pl.all().last())
            .select(
                pl.col("instrument_id").cast(contracts.schema["instrument_id"]),
                _positive("bid_px_00").alias("bid"),
                _positive("ask_px_00").alias("ask"),
                pl.when(pl.col("ts_event").is_not_null())
                .then(_positive("price"))
                .otherwise(None)
                .alias("last"),
                pl.col("ts_recv").dt.cast_time_unit("us").alias("quote_time"),
            )
        )
    frame = contracts.join(last, on="instrument_id", how="left")
    if stats is not None and not stats.is_empty():
        oi = (
            stats.filter(pl.col("stat_type").cast(pl.Int64) == OPEN_INTEREST_STAT)
            .sort("ts_recv")
            .group_by("instrument_id")
            .agg(pl.col("quantity").last().cast(pl.Float64).alias("open_interest"))
            .with_columns(pl.col("instrument_id").cast(contracts.schema["instrument_id"]))
        )
        frame = frame.join(oi, on="instrument_id", how="left")
    else:
        frame = frame.with_columns(pl.lit(None, pl.Float64).alias("open_interest"))
    return (
        frame.with_columns(
            pl.lit(ticker).alias("ticker"),
            pl.lit(None, pl.Float64).alias("volume"),
            *(
                pl.lit(None, pl.Float64).alias(c)
                for c in (
                    "source_iv",
                    "source_delta",
                    "source_gamma",
                    "source_theta",
                    "source_vega",
                    "source_rho",
                )
            ),
            pl.lit(SOURCE).alias("source"),
        )
        .select(pl.col(name).cast(dtype) for name, dtype in CHAIN_SCHEMA.items())
        .sort("expiry", "strike", "right")
    )


def _cache_file(folder: Path, as_of: datetime) -> Path:
    return folder / f"{as_of:%Y%m%d_%H%M}.parquet"


def _read_cache(path: Path) -> tuple[pl.DataFrame, float | None] | None:
    """A cached session as (contracts, underlying), or None when absent or unreadable.

    An empty frame marks a session bought without usable contracts; a null underlying, a
    session whose underlying price is still to fetch.
    """
    if not path.exists():
        return None
    try:
        cached = pl.read_parquet(path)
    except (OSError, pl.exceptions.PolarsError):
        return None  # a damaged file counts as absent; the next write replaces it
    underlying = cached["underlying"][0] if cached.height else None
    return cached.drop("underlying"), underlying


def _write_cache(path: Path, frame: pl.DataFrame, underlying: float | None) -> None:
    """Write under a temporary name, then rename, so a cut-off write leaves no file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    column = pl.lit(underlying, dtype=pl.Float64).alias("underlying")
    frame.with_columns(column).write_parquet(tmp)
    tmp.replace(path)


def _fetch_contracts(client, ticker: str, as_of: datetime) -> tuple[pl.DataFrame, bool]:
    """Buy one session's contracts as ``(frame, bought)``; ``bought`` says whether any
    definitions came back, so that an empty result is still worth caching."""
    day_start = datetime.combine(
        as_of.astimezone(EASTERN).date(), clock(0), tzinfo=EASTERN
    ).astimezone(UTC)
    parent = {"dataset": DATASET, "symbols": [f"{ticker}.OPT"], "stype_in": "parent"}
    try:
        defs = _frame(
            dbp.guarded_get_range(client, schema="definition", start=day_start, end=as_of, **parent)
        )
    except BentoClientError as exc:
        # Before a listing (or for a ticker without options) the parent symbol does not
        # resolve: Databento answers 422 symbology_invalid_request rather than no records.
        if SYMBOL_NOT_FOUND not in str(exc):
            raise
        defs = pl.DataFrame()
    if defs.is_empty():
        return pl.DataFrame(schema=CHAIN_SCHEMA), False
    quotes = _frame(
        dbp.guarded_get_range(
            client, schema=QUOTE_SCHEMA, start=as_of - QUOTE_WINDOW, end=as_of, **parent
        )
    )
    if quotes.is_empty():
        return pl.DataFrame(schema=CHAIN_SCHEMA), True
    stats = _frame(
        dbp.guarded_get_range(
            client,
            max_cost=OPEN_INTEREST_MAX_USD,
            schema="statistics",
            start=day_start,
            end=as_of,
            **parent,
        )
    )
    return build_frame(defs, quotes, stats, ticker), True


def _fetch_underlying(client, ticker: str, as_of: datetime) -> float | None:
    """The underlying's last one-minute close in the half hour before ``as_of``."""
    bars = dbp._fetch_frame(
        client, dbp.DATASET_INTRADAY, [ticker], "ohlcv-1m", as_of - timedelta(minutes=30), as_of
    )
    return None if bars.is_empty() else float(bars.get_column("close")[-1])


def chain(ticker: str, *, client=None, cache_dir: Path | None = None) -> ChainSnapshot:
    """``ticker``'s chain at the close of the last session Databento has released.

    ``fetched_at`` is that close, so time to expiry runs from the quotes (as in
    :func:`markets_workbench.options.quality.closing_trades`). Raises
    :class:`~markets_workbench.options.snapshot.ChainUnavailable` when none of the last
    :data:`MAX_SESSIONS` sessions lists the ticker's options, ``RuntimeError`` without an
    underlying price or over the Databento daily budget.
    """
    ticker = ticker.strip().upper()
    # A typed ticker names a cache folder, so one that could reach any other folder is
    # refused before any file or Databento call: on Windows, a path such as \\host\share
    # would make the machine connect out to that host.
    folder = history.ticker_folder(cache_dir or root(), ticker)
    started = time.perf_counter()
    client = client or dbp._get_client()
    as_of = session_as_of(dbp.get_available_end(DATASET, QUOTE_SCHEMA, client))
    tried = []
    for _ in range(MAX_SESSIONS):
        tried.append(as_of)
        path = _cache_file(folder, as_of)
        cached = _read_cache(path)
        if cached is None:
            frame, bought = _fetch_contracts(client, ticker, as_of)
            underlying = None
            if bought:  # cache what was paid for before anything else can fail
                _write_cache(path, frame, None)
        else:
            frame, underlying = cached
        if frame.is_empty():
            as_of = previous_session(as_of)
            continue
        if underlying is None:
            underlying = _fetch_underlying(client, ticker, as_of)
            if underlying is None:
                raise RuntimeError(
                    f"Databento returned no {ticker} price for the "
                    f"{as_of.astimezone(EASTERN):%Y-%m-%d} session."
                )
            _write_cache(path, frame, underlying)
        snap = finish(ticker, frame.to_dicts(), underlying, started, SOURCE)
        return replace(snap, fetched_at=as_of)
    days = ", ".join(f"{t.astimezone(EASTERN):%Y-%m-%d}" for t in tried)
    raise ChainUnavailable(
        f"No listed options for {ticker} on OPRA in the sessions Databento has released ({days})."
    )
