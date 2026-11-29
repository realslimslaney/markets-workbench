"""How current the valuation files are (pure, plus file reads).

Each valuation file, a forward valuation (``valuation/<TICKER>.toml``) or a reverse DCF
(``implied/<ticker>.toml``) under the workspace, carries its own ``[market] price`` and
``price_date`` and cites the filings behind its figures. :func:`file_status` tells which
files are priced before the latest session and which do not cite the company's latest
report.

:func:`window_to_buy` gives the sessions the price cache lacks, :func:`valuation_files` reads
the files, :func:`latest_report` picks a company's newest report from its EDGAR filings,
:func:`lines` words the table for a terminal and :func:`summary` closes it with what was
and was not compared. Nothing here edits a valuation file or
calls the network: a price, a share count and a cost of capital belong to the file's
owner, so a stale input is reported, never rewritten.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import polars as pl

VALUATION, IMPLIED = "valuation", "implied"
#: Folder under the content directory -> kind of valuation file. Segment files are left out:
#: they hold a published valuation, dated by its author.
KINDS: dict[str, str] = {"valuation": VALUATION, "implied": IMPLIED}
#: Forms that reset a company's reported figures: periodic reports, and the registration
#: statement and prospectus of a company that has not filed one yet.
REPORT_FORMS: tuple[str, ...] = ("10-K", "10-Q", "20-F", "40-F", "S-1", "424B4")

SCHEMA: dict[str, pl.DataType] = {
    "file": pl.Utf8,
    "ticker": pl.Utf8,
    "price": pl.Float64,
    "price_date": pl.Date,
    "screen_close": pl.Float64,
    "screen_date": pl.Date,
    "days_behind": pl.Int64,
    "reprice": pl.Boolean,
    "report": pl.Utf8,
    "report_filed": pl.Date,
    "report_cited": pl.Boolean,
}


@dataclass(frozen=True)
class ValuationFile:
    """One valuation file's market price and the text its sources are cited in.

    Attributes:
        path: The TOML file.
        kind: :data:`VALUATION` or :data:`IMPLIED`.
        ticker: ``[company] ticker``, upper case.
        price: ``[market] price`` in dollars per share; None when the file has none.
        price_date: ``[market] price_date``; None when absent or unreadable.
        text: The file's text followed by the ticker's research sources CSV when one
            exists, the text :func:`report_cited` searches.
    """

    path: Path
    kind: str
    ticker: str
    price: float | None
    price_date: date | None
    text: str

    @property
    def label(self) -> str:
        """``valuation/ABC.toml``: the path under the content directory."""
        return f"{self.path.parent.name}/{self.path.name}"


def _as_date(value: Any) -> date | None:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        return None


def read_valuation_file(path: Path, kind: str, research_dir: Path | None = None) -> ValuationFile:
    """Read ``[company] ticker`` and ``[market] price`` and ``price_date`` from ``path``.

    ``research_dir`` is the folder of ``<TICKER>_sources.csv`` files; a generated file
    such as ABC.toml cites source ids, so its filing dates sit in that CSV.
    """
    text = path.read_text(encoding="utf-8")
    raw = tomllib.loads(text)
    ticker = str(raw.get("company", {}).get("ticker") or path.stem).upper()
    market = raw.get("market", {})
    price = market.get("price")
    sources = (research_dir / f"{ticker}_sources.csv") if research_dir else None
    if sources is not None and sources.exists():
        text = f"{text}\n{sources.read_text(encoding='utf-8')}"
    return ValuationFile(
        path=path,
        kind=kind,
        ticker=ticker,
        price=float(price) if isinstance(price, int | float) else None,
        price_date=_as_date(market.get("price_date")),
        text=text,
    )


def valuation_files(content_dir: Path) -> list[ValuationFile]:
    """Every valuation and reverse-DCF file under ``content_dir``, by kind then name."""
    research = content_dir / "research"
    return [
        read_valuation_file(path, kind, research)
        for folder, kind in KINDS.items()
        for path in sorted((content_dir / folder).glob("*.toml"))
    ]


def window_to_buy(cache_end: date | None, last_bar: date) -> tuple[date, date] | None:
    """The first and last date the price cache lacks, or None when it reaches ``last_bar``.

    ``cache_end`` is the last date in the cached bars (None for an empty cache, which this
    command does not fill).
    """
    if cache_end is None or cache_end >= last_bar:
        return None
    return cache_end + timedelta(days=1), last_bar


def latest_report(
    filings: pl.DataFrame, forms: Sequence[str] = REPORT_FORMS
) -> tuple[str, date] | None:
    """Form and filing date of the newest report in ``filings``; None when there is none.

    ``filings`` is the frame of :func:`markets_workbench.sec_edgar.get_recent_filings`
    (columns ``form`` and ``filed``). An amendment counts with its form (``10-Q/A``).
    """
    if filings.is_empty():
        return None
    base = pl.col("form").str.replace(r"/A$", "")
    rows = filings.filter(base.is_in(list(forms)) & pl.col("filed").is_not_null()).sort(
        "filed", descending=True
    )
    if rows.is_empty():
        return None
    return str(rows["form"][0]), rows["filed"][0]


def report_cited(text: str, filed: date) -> bool:
    """Whether ``text`` names the filing date ``filed`` in ISO form (``2026-11-05``).

    The valuation files cite each figure as "10-Q ... (filed 2026-11-05)", and a research
    sources CSV dates each row the same way, so a report filed on a date the text never
    mentions has not been read into the file. A date match is a prompt to check, not
    proof that every figure moved to that report.
    """
    return filed.isoformat() in text


def file_status(
    files: Sequence[ValuationFile],
    closes: pl.DataFrame,
    reports: Mapping[str, tuple[str, date] | None] | None = None,
) -> pl.DataFrame:
    """One row per valuation file: its price against the screen's close, and its latest report.

    Args:
        files: The valuation files (:func:`valuation_files`).
        closes: The screen's price snapshot, columns ``ticker``, ``date`` and ``close``.
        reports: Ticker -> (form, filing date) of the latest report (:func:`latest_report`),
            None for a ticker with no report found. A ticker missing from the mapping
            gets nulls in the three report columns.

    Returns:
        Frame with :data:`SCHEMA`. ``days_behind`` is calendar days from ``price_date`` to
        ``screen_date``; ``reprice`` is true when the screen's close is later than the
        file's price, null when the screen has no close for the ticker (a company that
        does not trade, or one outside the universe). ``report_cited`` is
        :func:`report_cited` on the file's text.
    """
    by_ticker: dict[str, tuple[date, float]] = {}
    if not closes.is_empty():
        for row in closes.select("ticker", "date", "close").iter_rows(named=True):
            if row["date"] is not None and row["close"] is not None:
                by_ticker[str(row["ticker"]).upper()] = (row["date"], float(row["close"]))
    rows = []
    for item in files:
        screen_date, screen_close = by_ticker.get(item.ticker, (None, None))
        behind = reprice = None
        if screen_date is not None:
            reprice = item.price_date is None or item.price_date < screen_date
            if item.price_date is not None:
                behind = (screen_date - item.price_date).days
        form = filed = cited = None
        report = (reports or {}).get(item.ticker)
        if report is not None:
            form, filed = report
            cited = report_cited(item.text, filed)
        rows.append(
            {
                "file": item.label,
                "ticker": item.ticker,
                "price": item.price,
                "price_date": item.price_date,
                "screen_close": screen_close,
                "screen_date": screen_date,
                "days_behind": behind,
                "reprice": reprice,
                "report": form,
                "report_filed": filed,
                "report_cited": cited,
            }
        )
    return pl.DataFrame(rows, schema=SCHEMA)


def _priced(price: float | None, price_date: date | None) -> str:
    """How a file states its price, worded for a file that lacks the price, the date or both."""
    if price is None:
        return f"has no price (price_date {price_date})" if price_date else "has no price"
    return f"priced at {price:,.2f} " + (f"on {price_date}" if price_date else "with no price_date")


def lines(status: pl.DataFrame) -> list[str]:
    """What to do about ``status``, one sentence per file that needs a look."""
    out = []
    for row in status.iter_rows(named=True):
        if row["reprice"]:
            out.append(
                f"{row['file']}: {_priced(row['price'], row['price_date'])}; the screen closes at "
                f"{row['screen_close']:,.2f} on {row['screen_date']}."
            )
        if row["report_cited"] is False:
            out.append(
                f"{row['file']}: does not cite the {row['report']} filed {row['report_filed']}; "
                "check its filing figures."
            )
    return out


def _tally(status: pl.DataFrame, column: str, *, stale: bool) -> tuple[int, int, list[str]]:
    """Files current, files stale and the labels of the files not compared, for one check.

    ``stale`` is the value of ``column`` that marks a stale file; a null is a file the
    check could not compare.
    """
    current = behind = 0
    unknown: list[str] = []
    for label, value in zip(status["file"], status[column], strict=True):
        if value is None:
            unknown.append(label)
        elif value == stale:
            behind += 1
        else:
            current += 1
    return current, behind, unknown


def summary(status: pl.DataFrame, *, reports_checked: bool = True) -> list[str]:
    """The closing lines for ``status``: what the two checks established, and what they did not.

    A null is not a pass. ``reprice`` is null when the screen has no close for the ticker
    and ``report_cited`` is null when no report was found for it or the filing lookup did
    not run, so each check counts its files as current, stale or not compared and names
    the last group. The one-sentence all clear is returned only when every file was
    compared on both checks and none is stale.

    Args:
        status: The frame of :func:`file_status`.
        reports_checked: False when the filing lookup was skipped, so that the report
            check reads as not run instead of as files without a report.
    """
    if status.is_empty():
        return ["No valuation files were found, so nothing was compared."]
    current, behind, unknown = _tally(status, "reprice", stale=True)
    cited, uncited, unreported = _tally(status, "report_cited", stale=False)
    if reports_checked and not (behind or unknown or uncited or unreported):
        return ["Every valuation file is priced at the screen's session and cites its latest report."]
    price = (
        f"Price: {current} at the screen's session, {behind} to re-price, {len(unknown)} not compared"
    )
    if unknown:
        price += f" (the screen has no close for {', '.join(unknown)})"
    if not reports_checked:
        report = "Latest report: not checked for any file (the filing lookup was skipped)"
    else:
        report = f"Latest report: {cited} cited, {uncited} not cited, {len(unreported)} not compared"
        if unreported:
            report += f" (no report found for {', '.join(unreported)})"
    return [f"{price}.", f"{report}."]
