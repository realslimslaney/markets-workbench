"""Cross-check of a ticker's two assumption files (pure, plus one file read).

A company can have a forward valuation file (``workspace/valuation/<TICKER>.toml``, read by
:mod:`markets_workbench.equity.valuation_config`) and a reverse-DCF file
(``workspace/implied/<ticker>.toml``, read by :mod:`markets_workbench.equity.implied_report`).
Both describe the same business, so the inputs they share should agree, or differ on
purpose. :func:`compare` lines those inputs up and flags each pair that differs by more
than its tolerance (:data:`CHECKS`); :func:`differences` keeps the flagged rows,
:func:`display` formats the table and :func:`lines` words the differences for a terminal. :func:`for_ticker` finds and loads the
reverse-DCF file for a valuation config. Nothing here changes either file: a difference
is reported, never resolved, because which value is right is the owner's call. Rules in
``docs/explanation/methodology.md`` section on consistency checks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_report as ir
from markets_workbench.equity import valuation as v
from markets_workbench.equity import valuation_config as vc

RELATIVE, ABSOLUTE, EXACT = "relative", "absolute", "exact"

SCHEMA: dict[str, pl.DataType] = {
    "input": pl.Utf8,
    "valuation_file": pl.Float64,
    "implied_file": pl.Float64,
    "difference": pl.Float64,
    "tolerance": pl.Float64,
    "basis": pl.Utf8,
    "differs": pl.Boolean,
}


def _first(value: Any) -> float | None:
    if value is None:
        return None
    return float(value) if isinstance(value, int | float) else float(value[0])


def _last(value: Any) -> float | None:
    if value is None:
        return None
    return float(value) if isinstance(value, int | float) else float(value[-1])


def _margin(base: Any, year: int) -> float:
    """The reverse DCF's operating margin in explicit year ``year`` (-1 for the final year)."""
    path = im.margin_path(base)
    return float(path[year - 1] if year > 0 else path[-1])


@dataclass(frozen=True)
class Check:
    """One shared input: how each file states it and how far apart the two may sit.

    ``basis`` is :data:`RELATIVE` (difference over the larger absolute value),
    :data:`ABSOLUTE` (the plain difference, for rates) or :data:`EXACT`.
    """

    label: str
    basis: str
    tolerance: float
    valuation: Callable[[vc.ValuationConfig, v.FcffInputs], float | None]
    implied: Callable[[ir.ImpliedConfig], float | None]


#: The inputs the two files share, in report order.
CHECKS: tuple[Check, ...] = (
    Check("Price", RELATIVE, 0.005, lambda c, i: c.market.price, lambda m: m.price),
    Check("Shares", RELATIVE, 0.01, lambda c, i: c.market.shares, lambda m: m.base.shares),
    Check(
        "Net debt (debt less cash)",
        RELATIVE,
        0.02,
        lambda c, i: c.market.net_debt,
        lambda m: m.base.debt - m.base.cash,
    ),
    Check("Base revenue", RELATIVE, 0.01, lambda c, i: i.revenue, lambda m: m.base.revenue),
    Check(
        "Operating margin, first year",
        ABSOLUTE,
        0.005,
        lambda c, i: _first(i.ebit_margin),
        lambda m: _margin(m.base, 1),
    ),
    Check(
        "Operating margin, final explicit year",
        ABSOLUTE,
        0.02,
        lambda c, i: _last(i.ebit_margin),
        lambda m: _margin(m.base, -1),
    ),
    Check(
        "Sales to capital",
        RELATIVE,
        0.10,
        lambda c, i: i.sales_to_capital,
        lambda m: m.base.sales_to_capital,
    ),
    Check("Explicit years", EXACT, 0.0, lambda c, i: float(i.years), lambda m: m.base.horizon),
    Check(
        "Tax rate, first year",
        ABSOLUTE,
        0.005,
        lambda c, i: _first(i.tax_rate),
        lambda m: m.base.tax_rate,
    ),
    Check("Net operating losses", RELATIVE, 0.01, lambda c, i: i.nol, lambda m: m.base.nol),
    Check(
        "Cost of capital",
        ABSOLUTE,
        0.005,
        lambda c, i: i.wacc,
        lambda m: m.base.cost_of_capital,
    ),
    Check(
        "Terminal growth",
        ABSOLUTE,
        0.0025,
        lambda c, i: i.terminal_growth,
        lambda m: m.base.terminal_growth,
    ),
)


def _gap(a: float, b: float, basis: str) -> float:
    """The difference the tolerance is read against: relative to the larger value, or plain."""
    if basis == RELATIVE:
        scale = max(abs(a), abs(b))
        return 0.0 if scale == 0 else (a - b) / scale
    return a - b


def compare(valuation: vc.ValuationConfig, implied: ir.ImpliedConfig) -> pl.DataFrame:
    """One row per shared input (:data:`SCHEMA`), flagged where the two files differ.

    ``difference`` is valuation less implied: as a share of the larger absolute value on
    a relative basis, in the input's own units otherwise. ``differs`` is true when its
    absolute value exceeds ``tolerance`` (any difference on an exact basis), and null
    when either file does not state the input (capex-based reinvestment has no sales to
    capital; a reverse DCF without a price has none to compare).
    """
    inputs = valuation.fcff_inputs()
    rows = []
    for check in CHECKS:
        a, b = check.valuation(valuation, inputs), check.implied(implied)
        a = None if a is None else float(a)
        b = None if b is None else float(b)
        gap = None if a is None or b is None else _gap(a, b, check.basis)
        rows.append(
            {
                "input": check.label,
                "valuation_file": a,
                "implied_file": b,
                "difference": gap,
                "tolerance": check.tolerance,
                "basis": check.basis,
                "differs": None if gap is None else abs(gap) > check.tolerance,
            }
        )
    return pl.DataFrame(rows, schema=SCHEMA)


def differences(frame: pl.DataFrame) -> pl.DataFrame:
    """The rows of :func:`compare` whose inputs differ beyond tolerance."""
    return frame.filter(pl.col("differs").fill_null(False))


def _show(value: float, label: str) -> str:
    """A value in the units its input is quoted in: counts and dollars compact, rates as percent."""
    if label in ("Sales to capital", "Explicit years"):
        return f"{value:,.2f}".rstrip("0").rstrip(".")
    if label == "Price":
        return f"${value:,.2f}"
    if abs(value) >= 1e6:
        for unit, name in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
            if abs(value) >= unit:
                return f"{value / unit:,.2f}{name}"
    return f"{value:.2%}"


def display(frame: pl.DataFrame) -> pl.DataFrame:
    """:func:`compare` as text for a table: Input, Valuation file, Reverse DCF file, Status.

    Values read in their own units; Status is "differs", "agrees" or "n/a" (an input one
    file does not state).
    """
    rows = []
    for row in frame.iter_rows(named=True):
        label, a, b = row["input"], row["valuation_file"], row["implied_file"]
        status = "n/a" if row["differs"] is None else ("differs" if row["differs"] else "agrees")
        rows.append(
            {
                "Input": label,
                "Valuation file": "n/a" if a is None else _show(a, label),
                "Reverse DCF file": "n/a" if b is None else _show(b, label),
                "Status": status,
            }
        )
    return pl.DataFrame(
        rows,
        schema={k: pl.Utf8 for k in ("Input", "Valuation file", "Reverse DCF file", "Status")},
    )


def lines(frame: pl.DataFrame) -> list[str]:
    """One sentence per differing input, for a terminal: both values, valuation file first."""
    out = []
    for row in differences(frame).iter_rows(named=True):
        label = row["input"]
        out.append(
            f"{label}: valuation file {_show(row['valuation_file'], label)}, "
            f"reverse DCF file {_show(row['implied_file'], label)}"
        )
    return out


def implied_path(ticker: str, content_dir: Path) -> Path:
    """Where a ticker's reverse-DCF file lives: ``<content_dir>/implied/<ticker>.toml``."""
    return Path(content_dir) / "implied" / f"{ticker.lower()}.toml"


def for_ticker(valuation: vc.ValuationConfig, content_dir: Path) -> pl.DataFrame | None:
    """:func:`compare` against the ticker's reverse-DCF file; None when it has none.

    A reverse-DCF file that does not parse raises as :func:`implied_report.load_config`
    does (ValueError, KeyError or a TOML error).
    """
    path = implied_path(valuation.company.ticker, content_dir)
    if not path.exists():
        return None
    return compare(valuation, ir.load_config(path))
