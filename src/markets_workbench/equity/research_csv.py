"""Reading the hand-kept research CSVs under ``workspace/research`` (pure).

Each of those files is typed by a person from a filing or an article, so the reader is
strict: the columns must be exactly the schema's, every cell is parsed to its type, and
every bad cell is reported with its file and line in one error, so a file can be fixed in
one pass. :func:`read_rows` is shared by the sources, lock-up, merger and commitments
loaders; it imports nothing heavier than Polars.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_WHOLE = re.compile(r"\d+")


def clean_text(value: str | None) -> str | None:
    """A cell with its whitespace collapsed; None when blank."""
    if value is None:
        return None
    text = " ".join(value.split())
    return text or None


def iso_date(text: str) -> date:
    if not ISO_DATE.fullmatch(text):
        raise ValueError(f"{text!r} is not an ISO date (YYYY-MM-DD)")
    return date.fromisoformat(text)


def whole(text: str) -> int:
    cleaned = text.replace(",", "")
    if not _WHOLE.fullmatch(cleaned):
        raise ValueError(f"{text!r} is not a whole number")
    return int(cleaned)


def decimal(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{text!r} is not a number") from None
    if not math.isfinite(value):
        raise ValueError(f"{text!r} is not finite")
    return value


PARSERS: dict[Any, Callable[[str], Any]] = {
    pl.Date: iso_date,
    pl.Int64: whole,
    pl.Float64: decimal,
}


def read_rows(
    path: Path,
    schema: Mapping[str, Any],
    required: Sequence[str],
    check: Callable[[dict[str, Any]], list[str]] | None = None,
) -> list[dict[str, Any]]:
    """Every row of ``path`` typed by ``schema``; ValueError lists each bad cell.

    Columns must be exactly ``schema``'s (any order). Cells are trimmed, a blank cell is
    None, ``required`` columns may not be blank, and ``check`` returns extra problems
    for a typed row.
    """
    path = Path(path)
    try:
        frame = pl.read_csv(path, infer_schema=False)
    except pl.exceptions.PolarsError as exc:
        raise ValueError(f"{path.name}: cannot read the CSV ({exc})") from exc
    missing = [c for c in schema if c not in frame.columns]
    extra = [c for c in frame.columns if c not in schema]
    if missing or extra:
        raise ValueError(
            f"{path.name}: columns must be exactly {list(schema)}; "
            f"missing {missing}, unexpected {extra}"
        )
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    for line, raw in enumerate(frame.select(list(schema)).iter_rows(named=True), start=2):
        row: dict[str, Any] = {}
        problems: list[str] = []
        for column, dtype in schema.items():
            text = clean_text(raw[column])
            if text is None:
                if column in required:
                    problems.append(f"{column} is blank")
                row[column] = None
                continue
            parse = PARSERS.get(dtype)
            try:
                row[column] = parse(text) if parse else text
            except ValueError as exc:
                problems.append(f"{column}: {exc}")
                row[column] = None
        if not problems and check is not None:
            problems = check(row)
        errors += [f"{path.name} line {line}: {p}" for p in problems]
        rows.append(row)
    if errors:
        raise ValueError("\n".join(errors))
    return rows
