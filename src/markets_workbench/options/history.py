"""Saved option chain snapshots, so a chain can be followed through time.

Every fetch on the Options page is recorded once
(:func:`record`): the raw chain (:data:`~markets_workbench.options.snapshot.CHAIN_SCHEMA`
plus the underlying price) goes to
``<root>/<TICKER>/<YYYY-MM-DD>/<HHMMSSffffff>_<source>.parquet`` (Eastern time, to the
microsecond) and its headline row to ``<root>/<TICKER>/summary.parquet``. An operating
system lock on a per-ticker lock file serializes writers (page sessions and
scripts), so none drops another's row; the system releases it if a writer crashes.

The headline rows are priced on one fixed basis (:class:`Basis`: the Treasury curve, and
the ticker's dividend yield from ``options.toml``), whatever the page's sidebar says, so a
change between two rows is a market move and not a setting. Each row also records its
quality verdict (:mod:`markets_workbench.options.quality`). "Previous" values compare rows of
the same source, priced on the same basis, whose quotes were reliable or usable with care.
Chain files older than :data:`KEEP_DAYS` are pruned; headline rows are kept.

The root is the gitignored ``.data/options/snapshots/``; ``MW_OPTIONS_SNAPSHOT_DIR`` moves
it (a relative path is read from the project root). yfinance and Schwab rows are
restricted: these files stay private and are never committed.
"""

from __future__ import annotations

import os
import shutil
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from markets_workbench import utils
from markets_workbench.options import chains, pricing, quality
from markets_workbench.options.snapshot import ChainSnapshot

ROOT_ENV = "MW_OPTIONS_SNAPSHOT_DIR"
SUMMARY_FILE = "summary.parquet"
#: Chain files are pruned after this many days; the headline rows are kept.
KEEP_DAYS = 30
LOCK_FILE = ".lock"
#: Seconds to wait for another writer before giving up.
LOCK_TIMEOUT = 30.0
#: The headline row plus the basis it was priced on and the quality of its quotes.
HISTORY_SCHEMA: dict[str, pl.DataType] = {
    **chains.SUMMARY_SCHEMA,
    "rate_basis": pl.String,  # "treasury" or "flat"
    "dividend_yield": pl.Float64,
    "quality": pl.String,  # quality.Quality.verdict
    "near_usable_share": pl.Float64,
}
#: Verdicts whose rows can serve as a "previous" value and stay in the History view.
TRUSTED = ("reliable", "use with care")


@dataclass(frozen=True)
class Basis:
    """The fixed pricing basis of the saved history."""

    rate: chains.RateFn | float
    rate_label: str  # "treasury" or "flat"
    dividend_yield: float


def standard_basis(spots, dividend_yield: float = 0.0) -> Basis:
    """The Treasury spot curve when there is one, else the flat default rate, with the
    ticker's dividend yield."""
    return Basis(
        rate=chains.rate_from_curve(spots),
        rate_label="flat" if spots is None else "treasury",
        dividend_yield=dividend_yield,
    )


@dataclass(frozen=True)
class Record:
    """A fetch priced on the standard basis, with its place in the history.

    ``current`` is its headline row; ``previous`` the latest earlier row from the same
    source, priced on the same basis, with trusted quotes (:data:`TRUSTED`; None when there
    is none); ``rows`` every saved row from that source, oldest first.
    """

    priced: ChainSnapshot
    term: pl.DataFrame
    current: dict
    previous: dict | None
    rows: pl.DataFrame


def root() -> Path:
    """The snapshot folder: ``MW_OPTIONS_SNAPSHOT_DIR`` (relative paths are read from the
    project root, not the working directory) or ``.data/options/snapshots``."""
    override = utils.get_env(ROOT_ENV)
    if not override:
        return utils.get_project_root() / ".data" / "options" / "snapshots"
    path = Path(override)
    return path if path.is_absolute() else utils.get_project_root() / path


def price(snapshot: ChainSnapshot, basis: Basis) -> Record:
    """Price a fetch on ``basis`` without touching the history (no previous, no rows)."""
    priced = chains.enrich(snapshot, rate=basis.rate, dividend_yield=basis.dividend_yield)
    term = chains.term_structure(priced)
    grade = quality.assess(priced)
    current = {
        **chains.summary(priced, term),
        "rate_basis": basis.rate_label,
        "dividend_yield": basis.dividend_yield,
        "quality": grade.verdict,
        "near_usable_share": grade.near_share,
    }
    return Record(priced, term, current, None, pl.DataFrame(schema=HISTORY_SCHEMA))


def ticker_folder(base: Path, ticker: str) -> Path:
    """``base / ticker``, refused (ValueError) when the ticker could name any other folder.

    The Options page accepts typed tickers, and :func:`record` prunes under the folder, so
    a name with a path separator, a drive colon, or ``.``/``..`` must never reach the
    filesystem. Index symbols such as ``^SPX`` or ``$SPX`` stay allowed.
    """
    name = (ticker or "").strip()
    if (
        not name
        or name in {".", ".."}
        or any(mark in name for mark in ("/", "\\", ":"))
        or Path(name).name != name
    ):
        raise ValueError(f"{ticker!r} is not a ticker the snapshot history can store")
    folder = base / name
    if folder.resolve().parent != base.resolve():
        raise ValueError(f"{ticker!r} is not a ticker the snapshot history can store")
    return folder


def record(snapshot: ChainSnapshot, basis: Basis, *, base: Path | None = None) -> Record:
    """Price a fetch on ``basis``, save it (once: a repeat of the same fetch replaces its
    row), prune old chain files, and return it with the earlier rows from its source.

    Raises ValueError for a ticker that could name a folder outside the history
    (:func:`ticker_folder`) before anything is written."""
    folder = ticker_folder(base or root(), snapshot.ticker)
    priced = price(snapshot, basis)
    stamp = snapshot.fetched_at.astimezone(pricing.EASTERN)
    chain = snapshot.frame.with_columns(pl.lit(snapshot.underlying).alias("underlying"))
    name = f"{stamp:%H%M%S%f}_{snapshot.source}.parquet"
    row = pl.DataFrame([priced.current], schema=HISTORY_SCHEMA)
    with _locked(folder):
        _write(chain, folder / f"{stamp:%Y-%m-%d}" / name)
        rows = (
            pl.concat([read_rows(folder / SUMMARY_FILE), row])
            .unique(["fetched_at", "source"], keep="last")
            .sort("fetched_at")
        )
        _write(rows, folder / SUMMARY_FILE)
        prune(folder, today=stamp.date())

    same = rows.filter(pl.col("source") == snapshot.source)
    earlier = same.filter(
        (pl.col("fetched_at") < snapshot.fetched_at)
        & (pl.col("rate_basis") == basis.rate_label)
        & (pl.col("dividend_yield") == basis.dividend_yield)
        & pl.col("quality").is_in(TRUSTED)
    )
    previous = None if earlier.is_empty() else earlier.row(-1, named=True)
    return Record(priced.priced, priced.term, priced.current, previous, same)


def read_rows(path: Path) -> pl.DataFrame:
    """A summary file in :data:`HISTORY_SCHEMA`, oldest first; empty when there is none.

    Columns added to the schema since the file was written read as null, and columns it no
    longer has are dropped, so an older history keeps working.
    """
    if not path.exists():
        return pl.DataFrame(schema=HISTORY_SCHEMA)
    frame = pl.read_parquet(path)
    return frame.select(
        (pl.col(c) if c in frame.columns else pl.lit(None)).cast(d).alias(c)
        for c, d in HISTORY_SCHEMA.items()
    ).sort("fetched_at")


def load_rows(ticker: str, *, source: str | None = None, base: Path | None = None) -> pl.DataFrame:
    """Every saved headline row for ``ticker`` (of one source when given), oldest first."""
    rows = read_rows((base or root()) / ticker.strip().upper() / SUMMARY_FILE)
    return rows if source is None else rows.filter(pl.col("source") == source)


def prune(folder: Path, *, today: date, keep_days: int = KEEP_DAYS) -> list[Path]:
    """Delete the dated chain folders older than ``keep_days``; returns what was removed."""
    cutoff = today - timedelta(days=keep_days)
    removed = []
    for path in folder.iterdir() if folder.exists() else ():
        try:
            day = date.fromisoformat(path.name)
        except ValueError:
            continue
        if path.is_dir() and day < cutoff:
            shutil.rmtree(path)
            removed.append(path)
    return removed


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
def _locked(folder: Path) -> Iterator[None]:
    """Hold an operating system lock on ``folder``'s lock file while its summary is read,
    merged and written.

    The lock belongs to the open file (``msvcrt.locking`` on Windows, ``flock`` elsewhere),
    so it excludes other threads and processes alike, and the system releases it when the
    file closes or the holder's process ends: a crash never leaves it held, and nobody
    has to take it over. The file itself stays. A writer waits up to
    :data:`LOCK_TIMEOUT` seconds.
    """
    folder.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + LOCK_TIMEOUT
    with open(folder / LOCK_FILE, "a+b") as handle:
        while not _try_lock(handle):
            if time.monotonic() > deadline:
                raise TimeoutError(f"{folder / LOCK_FILE} is held by another writer")
            time.sleep(0.05)
        try:
            yield
        finally:
            _unlock(handle)


def _write(frame: pl.DataFrame, path: Path) -> None:
    """Write through a temporary file of its own and an atomic rename, so an interrupted
    write never leaves a half-written file behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    frame.write_parquet(temporary)
    os.replace(temporary, path)
