"""Formula-driven Excel valuation model for one company.

:func:`build_valuation_workbook` writes a valuation file
(:mod:`markets_workbench.equity.valuation_config`) and the models of
:mod:`markets_workbench.equity.valuation` as a workbook of live formulas, so a reader can
flex any input and watch the projection, the values per share, the scenario target and
the sensitivity grids recalculate. Sheets, in order:

- Assumptions: every config value as a labeled cell with a defined name and the
  source comment from the file. A scenario selector picks the column (dcf or a
  scenario) every live DCF input reads, through ``INDEX``/``MATCH``.
- Historical: EDGAR statement history by fiscal year (:mod:`markets_workbench.equity.history`)
  with the XBRL tag and source of each line and the ratios as formulas; without it, the
  screen row the file was seeded from and the seed ratios as formulas.
- Projected: the FCFF projection, Gordon and exit terminal values, the bridge to equity
  and per share, and check rows holding the Python run beside a difference.
- Analysis: values per share by model, the scenario target, the sensitivity grids (one
  formula per cell), peer multiples, residual income and the dividend discount model.
- Sources: every comment in the file, the run details, the sheet map and the names.

Every formula is written with its Python value cached, so the file shows numbers
before Excel recalculates; Excel recalculates on load. The file has no external links,
no hyperlinks and no data tables (xlsxwriter cannot write them). The sheet map, the
naming scheme and the check rows are in ``docs/explanation/methodology.md``
section on the Excel model. The only I/O is the workbook written to ``path`` (through a temporary file
beside it).
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import Any

import polars as pl
import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell

from markets_workbench.loans.excel import FORMATS as LOAN_FORMATS
from markets_workbench.equity import history as hist
from markets_workbench.equity import valuation as v
from markets_workbench.equity.lenses import BLUME_MARKET_WEIGHT, BLUME_RAW_WEIGHT
from markets_workbench.equity.valuation_config import Grid, ValuationConfig, ValuationRun

ASSUMPTIONS = "Assumptions"
HISTORICAL = "Historical"
PROJECTED = "Projected"
ANALYSIS = "Analysis"
SOURCES = "Sources"
SHEETS: tuple[str, ...] = (ASSUMPTIONS, HISTORICAL, PROJECTED, ANALYSIS, SOURCES)

#: Defined name of the scenario selector cell.
SELECTOR = "scenario"
#: Selector option for the [dcf] table with no scenario overrides.
DCF_OPTION = "dcf"
#: A check passes when the absolute differences sum to less than this (dollars).
CHECK_TOLERANCE = 0.01
#: Excel's limit on the length of a formula's contents (characters after the "=").
FORMULA_LIMIT = 8192
#: The single-stage justified P/B holds year-1 ROE and payout forever, with no fade, so
#: it need not match the multistage value to book.
JUSTIFIED_PB_LABEL = (
    "Justified P/B, single stage on year-1 ROE and payout held constant (no fade): "
    "(ROE - g) / (r - g)"
)

#: Number formats by kind, extending the loan export's (loans/excel.py) kinds.
FORMATS: dict[str, str] = {
    **LOAN_FORMATS,
    "pct": "0.00%",
    "money": '$#,##0.0,,"m"',
    "count": '#,##0.0,,"m"',
    "mult": '0.00"x"',
    "beta": "0.000",
    "factor": "0.0000",
    "flag": "0",
    "year": "0",
    "years": "0.00",
    "months": 'General" months"',
}

_ROLES: dict[str, dict[str, Any]] = {
    "input": {"font_color": "#0000FF", "bg_color": "#FFF2CC", "border": 1, "border_color": "#BFBFBF"},
    "formula": {},
    "result": {"bold": True, "top": 1},
    "check": {"font_color": "#7F7F7F", "italic": True},
    "header": {"bold": True, "bottom": 1, "align": "right"},
}
_TEXT_STYLES: dict[str, dict[str, Any]] = {
    "title": {"bold": True, "font_size": 14},
    "note": {"italic": True, "font_color": "#595959"},
    "section": {"bold": True, "bg_color": "#D9E1F2", "bottom": 1},
    "header": {"bold": True, "bottom": 1},
    "bold": {"bold": True},
    "key": {"font_color": "#595959"},
    "date": {"font_color": "#595959", "align": "right"},
    "check": {"font_color": "#7F7F7F", "italic": True},
    "text": {},
}

#: Screen columns :func:`~markets_workbench.equity.valuation_config.scaffold` reads (plus
#: sector), as (group, column, label, kind), for the Historical sheet.
HISTORICAL_ITEMS: tuple[tuple[str, str, str, str], ...] = (
    ("Company", "ticker", "Ticker", "text"),
    ("Company", "company_name", "Company name", "text"),
    ("Company", "sector", "Sector", "text"),
    ("Company", "theme", "Lens (theme)", "text"),
    ("Company", "as_of", "Screen run date", "text"),
    ("Market", "close", "Close (Databento official close)", "usd"),
    ("Market", "shares", "Shares outstanding, the current count", "count"),
    ("Market", "diluted_shares_fy", "Diluted shares, fiscal-year weighted average", "count"),
    ("Market", "market_cap", "Market capitalization", "money"),
    ("Market", "beta", "Beta, raw one-year daily slope against SPY", "beta"),
    ("Income statement", "revenue_ttm", "Revenue, trailing twelve months", "money"),
    ("Income statement", "revenue_fy", "Revenue, fiscal year", "money"),
    ("Income statement", "revenue_ttm_yoy", "Revenue growth, TTM year over year", "pct"),
    ("Income statement", "revenue_cagr_2y", "Revenue growth, two-year CAGR", "pct"),
    ("Income statement", "operating_margin_ttm", "Operating margin, TTM", "pct"),
    ("Income statement", "ebit_margin_fy", "EBIT margin, fiscal year", "pct"),
    ("Income statement", "ebitda_fy", "EBITDA, fiscal year", "money"),
    ("Income statement", "da_fy", "Depreciation and amortization, fiscal year", "money"),
    ("Income statement", "interest_expense_fy", "Interest expense, fiscal year", "money"),
    ("Income statement", "nopat_tax_rate", "Operating (NOPAT) tax rate", "pct"),
    ("Income statement", "net_income_ttm", "Net income, TTM", "money"),
    ("Income statement", "net_income_common_ttm", "Net income to common, TTM", "money"),
    ("Income statement", "dividends_fy", "Dividends paid, fiscal year", "money"),
    ("Balance sheet", "total_debt", "Total debt", "money"),
    ("Balance sheet", "net_cash", "Net cash (cash less debt)", "money"),
    ("Balance sheet", "preferred_used_q", "Preferred stock, latest quarter", "money"),
    ("Balance sheet", "equity_fye", "Total equity, fiscal year end", "money"),
    ("Balance sheet", "common_equity_q", "Common equity, latest quarter", "money"),
    ("Balance sheet", "common_equity_fy", "Common equity, fiscal year end", "money"),
    ("Cash flow", "capex_fy", "Capital expenditure, fiscal year", "money"),
    ("Ratios", "roe_fy", "Return on equity, fiscal year", "pct"),
)

#: Per-year [dcf] fields: defined-name prefix (the year follows), label and kind.
_PATH_FIELDS: dict[str, tuple[str, str, str]] = {
    "revenue_growth": ("growth_y", "Revenue growth", "pct"),
    "ebit_margin": ("ebit_margin_y", "EBIT margin", "pct"),
    "tax_rate": ("tax_y", "Operating tax rate", "pct"),
    "capex_pct_revenue": ("capex_pct_y", "Capex / revenue", "pct"),
    "da_pct_revenue": ("da_pct_y", "D&A / revenue", "pct"),
    "nwc_pct_revenue": ("nwc_pct_y", "Working-capital investment / revenue increase", "pct"),
}
#: Single-value [dcf] fields: defined name, label and kind.
_SCALAR_FIELDS: dict[str, tuple[str, str, str]] = {
    "revenue": ("revenue_0", "Base-year revenue (year 0)", "money"),
    "nol": ("nol_0", "Net operating loss carryforward at the start of year 1", "money"),
    "sales_to_capital": ("sales_to_capital", "Sales to capital", "mult"),
    "wacc": ("wacc", "Discount rate (WACC)", "pct"),
    "terminal_growth": ("g_terminal", "Terminal growth", "pct"),
    "terminal_roic": (
        "terminal_roic",
        "Terminal ROIC (0 = reinvestment sized by the mode to terminal growth)",
        "pct",
    ),
    "exit_ev_ebitda": ("exit_multiple", "Exit EV/EBITDA (0 = no exit value)", "mult"),
    "mid_year": ("mid_year", "Mid-year discounting (1 = yes, 0 = no)", "flag"),
}
#: Extra invalid-input tests for a grid axis, as in FcffInputs validation ({a} the axis).
_GRID_TESTS: dict[str, tuple[str, ...]] = {
    "revenue": ("{a}<=0",),
    "revenue_growth": ("{a}<=-1",),
    "wacc": ("{a}<=-1",),
    "tax_rate": ("{a}<0", "{a}>1"),
    "nol": ("{a}<0",),
    "sales_to_capital": ("{a}<=0",),
    "terminal_roic": ("{a}<=0",),
    "exit_ev_ebitda": ("{a}<=0",),
}
_PEER_LABELS = {"ev_ebitda": "EV/EBITDA", "ev_sales": "EV/Sales", "pe": "P/E", "pb": "P/B"}
_METRIC_NAMES = {
    "ebitda": "m_ebitda",
    "revenue": "m_revenue",
    "earnings": "m_earnings",
    "book_value": "m_book",
}
_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_UNSAFE_FILENAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
#: Scenario names the selector's MATCH reads literally: no wildcards, not numeric.
_SCENARIO_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")
_NA = '"n/a"'
#: Historical sheet ratio -> (inputs as (item, prior year?), positive-denominator test,
#: value), with {0}, {1}, ... the input cells in order. The same ratios as
#: ``history.RATIO_EXPRS``; a ratio reads "n/a" unless every input is a number.
_HISTORY_FORMULAS: dict[str, tuple[tuple[tuple[str, bool], ...], str | None, str]] = {
    "revenue_growth": ((("revenue", False), ("revenue", True)), "{1}>0", "{0}/{1}-1"),
    "ebit_margin": ((("operating_income", False), ("revenue", False)), "{1}>0", "{0}/{1}"),
    "da_pct_revenue": ((("da", False), ("revenue", False)), "{1}>0", "{0}/{1}"),
    "capex_pct_revenue": ((("capex", False), ("revenue", False)), "{1}>0", "{0}/{1}"),
    "fcf": ((("ocf", False), ("capex", False)), None, "{0}-{1}"),
    "net_debt": ((("total_debt", False), ("cash", False)), None, "{0}-{1}"),
    "roe_avg_equity": (
        (("net_income", False), ("equity", False), ("equity", True)),
        "{1}+{2}>0",
        "{0}/(({1}+{2})/2)",
    ),
}
#: The Historical sheet's legend when it holds the statement history.
_HISTORY_LEGEND: tuple[str, ...] = (
    "Blue: values as filed, the fiscal-year total for a flow and the fiscal-year-end "
    "balance for the balance sheet. Black: formulas on them. Blank: no value in the frames "
    "file. n/a: a ratio missing an input, or the year before for growth and ROE.",
    "XBRL tag and Source are those of the latest year with a value; the Sources sheet "
    "lists every tag with its years. xbrl: the SEC XBRL frames API. fsds: the SEC "
    "Financial Statement Data Sets, matched by statement line where the filer used its "
    "own extension element; the value is stored under the standard tag shown, and "
    "fsds_fills.csv, written beside the frames file, names the filer's element and line.",
    "A filer that changed tags keeps one row: each year takes the alias with the freshest "
    "data first (methodology section on data sources). Total debt is the combined tag, else long-term "
    "debt noncurrent plus the current portion when filed, and blank when neither is filed.",
    "The frames file holds the periods the screen requests (annual periods from calendar "
    "2022, balances at the last twelve quarter ends), so balance sheet rows can hold fewer "
    "years than the income statement.",
)


# ------------------------------------------------------------------ file comments


@dataclass(frozen=True)
class FileComment:
    """One ``key = value  # comment`` line of a valuation file.

    ``key`` is ``table.key`` (``scenarios.bull.ebit_margin``, ``grids[0].rows``),
    ``value`` the value text as written and ``active`` False for a commented-out key.
    """

    key: str
    value: str
    comment: str
    active: bool = True


@dataclass(frozen=True)
class FileComments:
    """The comments of a valuation file: one entry per key, and the header notes."""

    entries: tuple[FileComment, ...] = ()
    notes: tuple[str, ...] = ()

    def comment(self, key: str) -> str:
        """The comment beside the active ``key``, or an empty string."""
        for entry in self.entries:
            if entry.active and entry.key == key:
                return entry.comment
        return ""


_KEY_LINE = re.compile(r'^([A-Za-z0-9_-]+|"[^"]*")\s*=\s*(.*)$')


def _scan(text: str) -> tuple[int, int]:
    """(index of the first ``#`` outside a string or -1, open bracket depth) of a line."""
    quote, depth, i = "", 0, 0
    while i < len(text):
        ch = text[i]
        if quote:
            if ch == "\\" and quote == '"':
                i += 2
                continue
            if ch == quote:
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return i, depth
        elif ch in "[{":
            depth += 1
        elif ch in "]}":
            depth -= 1
        i += 1
    return -1, depth


def _split_comment(text: str) -> tuple[str, str, int]:
    """(value text, comment, bracket depth) of a ``key = value  # comment`` remainder."""
    at, depth = _scan(text)
    if at < 0:
        return text.strip(), "", depth
    return text[:at].strip(), text[at + 1 :].strip(), depth


def _table_name(text: str) -> str:
    return ".".join(part.strip().strip('"').strip("'") for part in text.split("."))


def _bare(key: str) -> str:
    return key.strip('"')


def read_comments(text: str) -> FileComments:
    """The comment beside every key of a valuation file's TOML ``text``.

    :func:`~markets_workbench.equity.valuation_config.load_config` drops comments, so this
    re-reads the text: ``[table]`` and ``[[grids]]`` headers set the key prefix, a
    ``# key = value  # comment`` line inside a table is a commented-out key, and
    ``# - note`` lines before the first table are the scaffold's notes. A ``#`` inside
    a quoted string is not a comment; a multi-line array joins its lines' comments.
    """
    entries: list[FileComment] = []
    notes: list[str] = []
    table: str | None = None
    arrays: dict[str, int] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line:
            continue
        if line.startswith("[["):
            name = _table_name(line[2:].split("]]", 1)[0])
            index = arrays.get(name, 0)
            arrays[name] = index + 1
            table = f"{name}[{index}]"
            continue
        if line.startswith("["):
            table = _table_name(line[1:].split("]", 1)[0])
            continue
        if line.startswith("#"):
            body = line.lstrip("#").strip()
            if table is None:
                if body.startswith("- "):
                    notes.append(body[2:].strip())
                continue
            match = _KEY_LINE.match(body)
            if match:
                value, comment, _ = _split_comment(match.group(2))
                key = f"{table}.{_bare(match.group(1))}"
                entries.append(FileComment(key, value, comment, active=False))
            continue
        match = _KEY_LINE.match(line)
        if match is None:
            continue
        value, comment, depth = _split_comment(match.group(2))
        comments = [comment] if comment else []
        while depth > 0 and i < len(lines):
            more, extra, more_depth = _split_comment(lines[i].strip())
            i += 1
            value, depth = f"{value} {more}".strip(), depth + more_depth
            if extra:
                comments.append(extra)
        prefix = f"{table}." if table else ""
        entries.append(FileComment(f"{prefix}{_bare(match.group(1))}", value, "; ".join(comments)))
    return FileComments(tuple(entries), tuple(notes))


# ------------------------------------------------------------------ paths


def export_path(out_dir: Path, ticker: str, *, suffix: str = ".xlsx") -> Path:
    """``out_dir / <TICKER><suffix>`` with a file name Windows accepts.

    Characters Windows forbids (``<>:"/\\|?*`` and control characters) become ``-``,
    trailing dots and spaces go, and a reserved device name (``CON``, ``NUL``, ``COM1``)
    gets a trailing ``_``.
    """
    stem = _UNSAFE_FILENAME.sub("-", ticker.strip().upper()).rstrip(" .") or "MODEL"
    if stem.split(".")[0] in _WINDOWS_RESERVED:
        stem += "_"
    return Path(out_dir) / f"{stem}{suffix}"


# ------------------------------------------------------------------ helpers


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _or_na(value: Any) -> Any:
    return value if _finite(value) else "n/a"


def _is_scalar(value: Any) -> bool:
    return isinstance(value, int | float)


def _input_value(inputs: v.FcffInputs, field: str, year: int | None) -> float:
    """One FCFF input as the workbook holds it: None as 0, a flag as 1 or 0."""
    raw = getattr(inputs, field)
    if raw is None:
        return 0.0
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if _is_scalar(raw):
        return float(raw)
    return float(raw[(year or 1) - 1])


def _per_year(raw: Any, years: int) -> list[float]:
    if raw is None:
        return [0.0] * years
    if _is_scalar(raw):
        return [float(raw)] * years
    return [float(x) for x in raw]


def _driver_name(field: str, year: int | None) -> str:
    if field in _PATH_FIELDS:
        return f"{_PATH_FIELDS[field][0]}{year}"
    return _SCALAR_FIELDS[field][0]


def _field_kind(field: str) -> str:
    if field in _PATH_FIELDS:
        return _PATH_FIELDS[field][2]
    return _SCALAR_FIELDS[field][2]


def _version() -> str:
    try:
        return metadata.version("markets_workbench")
    except metadata.PackageNotFoundError:
        return "unknown"


def _check_formula(*ranges: str) -> str:
    """OK when the absolute values in ``ranges`` sum below :data:`CHECK_TOLERANCE`.

    SUMIF skips error cells, so an error in any range (SUM propagates it) reads Check.
    """
    errors = ",".join(f"ISERROR(SUM({rng}))" for rng in ranges)
    total = "+".join(f'SUMIF({rng},">0")-SUMIF({rng},"<0")' for rng in ranges)
    return f'=IF(OR({errors}),"Check",IF({total}<{CHECK_TOLERANCE},"OK","Check"))'


#: A row of a value block: (key, label, formula, cached value, number kind). A key that
#: starts with ``py:`` also gets the cached value as a Python check and a difference.
_Spec = tuple[str, str, str, Any, str]


class _Styles:
    """Formats by (number kind, role), created once per workbook."""

    def __init__(self, workbook: xlsxwriter.Workbook) -> None:
        self._wb = workbook
        self._cache: dict[tuple[str, str], Any] = {}

    def get(self, kind: str = "text", role: str = "formula") -> Any:
        key = (kind, role)
        if key not in self._cache:
            props: dict[str, Any] = dict(_ROLES.get(role, {}))
            if kind in FORMATS:
                props["num_format"] = FORMATS[kind]
            self._cache[key] = self._wb.add_format(props)
        return self._cache[key]

    def text(self, style: str) -> Any:
        key = ("_text", style)
        if key not in self._cache:
            self._cache[key] = self._wb.add_format(dict(_TEXT_STYLES[style]))
        return self._cache[key]


class _Sheet:
    """A worksheet with the model's styles and an A1 reference helper."""

    def __init__(self, builder: _Builder, name: str, widths: Mapping[int, float]) -> None:
        self.ws = builder.wb.add_worksheet(name)
        self.name = name
        self.styles = builder.styles
        self.horizon = builder.n
        for col, width in widths.items():
            self.ws.set_column(col, col, width)

    def a1(self, row: int, col: int, *, absolute: bool = False, sheet: bool = False) -> str:
        cell = xl_rowcol_to_cell(row, col, row_abs=absolute, col_abs=absolute)
        return f"{self.name}!{cell}" if sheet else cell

    def text(self, row: int, col: int, value: Any, style: str = "text") -> None:
        self.ws.write_string(row, col, "" if value is None else str(value), self.styles.text(style))

    def section(self, row: int, title: str, width: int) -> None:
        self.text(row, 0, title, "section")
        for col in range(1, width):
            self.ws.write_blank(row, col, None, self.styles.text("section"))

    def number(self, row: int, col: int, value: Any, kind: str, role: str = "input") -> None:
        fmt = self.styles.get(kind, role)
        if isinstance(value, bool):
            self.ws.write_number(row, col, int(value), fmt)
        elif _finite(value):
            self.ws.write_number(row, col, value, fmt)
        elif isinstance(value, str):
            self.ws.write_string(row, col, value, fmt)
        else:
            self.ws.write_blank(row, col, None, fmt)

    def formula(
        self, row: int, col: int, formula: str, value: Any, kind: str, role: str = "formula"
    ) -> None:
        length = len(formula.removeprefix("="))
        if length > FORMULA_LIMIT:
            raise ValueError(
                f"{self.a1(row, col, sheet=True)} needs a formula of {length:,} characters, "
                f"over Excel's limit of {FORMULA_LIMIT:,}; shorten the {self.horizon}-year "
                "explicit horizon"
            )
        cached: Any = value
        if isinstance(value, bool):
            cached = int(value)
        elif value is None or (isinstance(value, float) and not math.isfinite(value)):
            cached = ""
        self.ws.write_formula(row, col, formula, self.styles.get(kind, role), cached)


@dataclass(frozen=True)
class _Driver:
    field: str
    year: int | None
    name: str
    label: str
    kind: str

    @property
    def key(self) -> str:
        return f"dcf.{self.field}" + ("" if self.year is None else f"[{self.year}]")


# ------------------------------------------------------------------ builder


class _Builder:
    """Writes the five sheets; holds the cell positions later sheets refer to."""

    def __init__(
        self,
        config: ValuationConfig,
        result: ValuationRun,
        peers: pl.DataFrame | None,
        historical: Mapping[str, Any] | None,
        comments: FileComments,
        path: Path,
        history: pl.DataFrame | None = None,
    ) -> None:
        self.config = config
        self.result = result
        self.peers = peers
        self.historical = historical
        self.history = history if history is not None and not history.is_empty() else None
        reason = (
            "no frames file was read (absent or unreadable), the screen row has no CIK, or "
            "--no-history was given"
            if history is None
            else "the frames file holds no annual revenue or net income for this CIK"
        )
        self.history_note = (
            f"EDGAR statement history was not available for this build ({reason}), so this "
            "sheet shows the screen row."
        )
        self.comments = comments
        self.inputs = result.inputs
        self.n = result.inputs.years
        self.mode = "s2c" if result.inputs.sales_to_capital is not None else "capex"
        self.options: dict[str, v.FcffInputs] = {DCF_OPTION: result.inputs}
        seen = {DCF_OPTION}
        for name, scenario in config.scenarios.items():
            # MATCH ignores case and reads * ? ~ as wildcards, so names stay plain and distinct.
            if not _SCENARIO_NAME.fullmatch(name):
                raise ValueError(
                    f"scenario {name!r}: the workbook selector needs a name of letters, digits, "
                    "_ and - that starts with a letter"
                )
            if name.lower() in seen:
                raise ValueError(
                    f"scenario {name!r} repeats {DCF_OPTION!r} or another scenario name apart "
                    "from case; the workbook selector ignores case"
                )
            seen.add(name.lower())
            inputs = config.fcff_inputs(**scenario.overrides)
            if inputs.years != self.n:
                raise ValueError(
                    f"scenario {name!r} has {inputs.years} explicit years and [dcf] has "
                    f"{self.n}; the workbook needs one horizon"
                )
            self.options[name] = inputs
        every = list(self.options.values())
        self.has_da = any(i.da_pct_revenue is not None for i in every)
        self.has_roic = any(i.terminal_roic is not None for i in every)
        self.has_exit = any(i.exit_ev_ebitda is not None for i in every)
        base = config.scenarios.get("base")
        self.selected = "base" if base is not None and not base.overrides else DCF_OPTION
        self.src_col = 4 + len(self.options)
        self.names: list[tuple[str, str, str]] = []
        self.driver_rows: dict[tuple[str, int | None], int] = {}
        self.prob_cells: dict[str, str] = {}
        self.summary_refs: dict[str, tuple[str, Any]] = {}
        self.wb = xlsxwriter.Workbook(str(path), {"strings_to_urls": False})
        self.styles = _Styles(self.wb)

    # -------------------------------------------------------------- shared

    def define(self, name: str, sheet: _Sheet, row: int, col: int, label: str) -> None:
        ref = sheet.a1(row, col, absolute=True, sheet=True)
        if self.wb.define_name(name, f"={ref}") != 0:
            raise ValueError(f"cannot define the Excel name {name!r}")
        self.names.append((name, ref, label))

    def option_col(self, option: str) -> int:
        return 3 + list(self.options).index(option)

    def option_ref(self, option: str, field: str, year: int | None) -> str:
        row = self.driver_rows[(field, year)]
        return self.a.a1(row, self.option_col(option), absolute=True, sheet=True)

    def per_share_formula(
        self,
        ref: Callable[[str, int | None], str],
        *,
        roic: bool,
        tests: Sequence[str] = (),
        balance: Callable[[int], str] | None = None,
    ) -> str:
        """The FCFF Gordon value per share as one formula over the inputs ``ref`` names.

        With R_t = R_0 x (1 + g_1) ... (1 + g_t), year t's FCFF is R_t-1 x X_t. The loss
        balance in the same unit is n_t = NOL_t / R_t: n_0 = NOL_0 / R_0 and
        n_t = MAX(n_t-1 / (1 + g_t) - m_t, 0), so taxable income / R_t-1 is
        MAX((1 + g_t) m_t - n_t-1, 0), EBIT less the balance and never below zero. Then
        X_t = (1 + g_t)(m_t - capex_t + da_t) - nwc_t g_t - tax_t x that (capex mode) or
        (1 + g_t) m_t - g_t / sales_to_capital - tax_t x that. Discounting nests as
        EV = R_0 (1 + W)^(0.5 mid) / (1 + W) x (X_1 + (1 + g_1) / (1 + W) x (X_2 + ...
        (X_N + T))), where T = FCFF_N+1 / R_N-1 / (W - g) is the Gordon terminal value
        in the same unit, taxed in full on positive EBIT with no NOL, so one formula
        reproduces ``fcff_dcf``'s per_share_gordon. X_t holds n_t-1, so the formula grows
        with the square of the horizon. ``balance`` names cells that hold n_0 to n_N-1
        (:meth:`loss_balance_rows`); the formula then reads them and grows with the horizon
        only.
        """
        n = self.n
        w, g = ref("wacc", None), ref("terminal_growth", None)
        growth = partial(ref, "revenue_growth")
        margin = partial(ref, "ebit_margin")
        tax = partial(ref, "tax_rate")
        if balance is not None:
            losses = [balance(t) for t in range(n)]
        else:
            losses = [f"{ref('nol', None)}/{ref('revenue', None)}"]
            for t in range(1, n):
                losses.append(f"MAX({losses[-1]}/(1+{growth(t)})-{margin(t)},0)")

        def capex_net(t: int) -> str:
            return f"({ref('capex_pct_revenue', t)}-{ref('da_pct_revenue', t)})"

        def x(t: int) -> str:
            gt, m = growth(t), margin(t)
            taxes = f"{tax(t)}*MAX((1+{gt})*{m}-{losses[t - 1]},0)"
            if self.mode == "capex":
                nwc = ref("nwc_pct_revenue", t)
                return f"((1+{gt})*({m}-{capex_net(t)})-{nwc}*{gt}-{taxes})"
            return f"((1+{gt})*{m}-{gt}/{ref('sales_to_capital', None)}-{taxes})"

        gn = growth(n)
        ebit_next = f"(1+{g})*{margin(n)}"
        nopat_next = f"(1+{gn})*({ebit_next}-{tax(n)}*MAX({ebit_next},0))"
        if self.mode == "capex":
            nwc_n = ref("nwc_pct_revenue", n)
            reinvest = f"(1+{gn})*({capex_net(n)}*(1+{g})+{nwc_n}*{g})"
        else:
            reinvest = f"(1+{gn})*{g}/{ref('sales_to_capital', None)}"
        terminal = f"({nopat_next}-{reinvest})"
        if roic:
            r = ref("terminal_roic", None)
            terminal = f"IF({r}>0,{nopat_next}-MAX({nopat_next},0)*{g}/{r},{terminal})"
        nest = f"({x(n)}+{terminal}/({w}-{g}))"
        for t in range(n - 1, 0, -1):
            nest = f"({x(t)}+(1+{growth(t)})/(1+{w})*{nest})"
        ev = f"{ref('revenue', None)}*(1+{w})^(0.5*{ref('mid_year', None)})/(1+{w})*{nest}"
        checks = ",".join([f"{w}-{g}<=0", *tests])
        return f"=IF(OR({checks}),{_NA},({ev}-claims)/shares)"

    def value_block(self, s: _Sheet, r: int, rows: Sequence[_Spec]) -> tuple[int, dict[str, int]]:
        """Rows of :data:`_Spec` with a Python column and a difference for ``py:`` rows.

        Returns the next free row and each row's index by key (``py:`` dropped).
        """
        for col, header in enumerate(("Item", "Workbook", "Python", "Difference")):
            s.text(r, col, header, "header")
        r += 1
        at: dict[str, int] = {}
        for key, label, formula, cached, kind in rows:
            checked = key.startswith("py:")
            key = key.removeprefix("py:")
            at[key] = r
            s.text(r, 0, label)
            s.formula(r, 1, formula, _or_na(cached), kind)
            if checked and _finite(cached):
                s.number(r, 2, cached, kind, "check")
                s.formula(r, 3, f"={s.a1(r, 1)}-{s.a1(r, 2)}", 0.0, kind, "check")
            r += 1
        return r, at

    # -------------------------------------------------------------- Assumptions

    def assumptions(self) -> None:
        widths = {0: 52, 1: 30, 2: 15, self.src_col: 90}
        widths |= {c: 13 for c in range(3, self.src_col)}
        s = self.a = _Sheet(self, ASSUMPTIONS, widths)
        company = self.config.company
        s.text(0, 0, f"{company.name} ({company.ticker}) valuation model", "title")
        s.text(
            1,
            0,
            "Blue cells on yellow are inputs; black cells are formulas. Every other sheet "
            "recalculates from this one.",
            "note",
        )
        s.text(
            2,
            0,
            "Money in dollars, shown in millions; rates as decimals, shown as percentages; "
            "per-share values in dollars.",
            "note",
        )
        r = self._company(s, 4)
        r = self._market(s, r + 1)
        r = self._wacc(s, r + 1)
        r = self._drivers(s, r + 1)
        r = self._multiples(s, r + 1)
        if self.config.residual_income is not None:
            r = self._ri_inputs(s, r + 1)
        if self.config.ddm is not None:
            self._ddm_inputs(s, r + 1)
        s.ws.freeze_panes(3, 1)

    def _row(
        self,
        s: _Sheet,
        r: int,
        label: str,
        key: str,
        value: Any,
        kind: str,
        *,
        name: str | None = None,
        formula: str | None = None,
        note: str | None = None,
        role: str = "input",
    ) -> int:
        """One labeled cell in column C: an input, or a formula when ``formula`` is set.

        ``role`` "formula" styles a value no formula reads (fixed when the file is built).
        """
        s.text(r, 0, label)
        s.text(r, 1, key, "key")
        if formula is not None:
            s.formula(r, 2, formula, value, kind)
        elif kind == "text":
            text = "" if value is None else str(value)
            s.ws.write_string(r, 2, text, self.styles.get("text", role))
        else:
            s.number(r, 2, value, kind, role)
        if name:
            self.define(name, s, r, 2, label)
        text = self.comments.comment(key) if note is None else note
        if text:
            s.text(r, self.src_col, text, "note")
        return r + 1

    def _company(self, s: _Sheet, r: int) -> int:
        s.section(r, "Company ([company])", self.src_col + 1)
        for col, header in ((0, "Item"), (1, "Key in the file"), (2, "Value")):
            s.text(r + 1, col, header, "header")
        s.text(r + 1, self.src_col, "Source (comment in the file)", "header")
        r += 2
        c = self.config.company
        for key, label, value in (
            ("ticker", "Ticker", c.ticker),
            ("name", "Company name", c.name),
            ("lens", "Valuation lens", c.lens),
            ("as_of", "Screen run date", c.as_of),
            ("price_source", "Price source", c.price_source),
        ):
            r = self._row(s, r, label, f"company.{key}", value, "text")
        return r

    def _market(self, s: _Sheet, r: int) -> int:
        s.section(r, "Market and claims ([market])", self.src_col + 1)
        r += 1
        m = self.config.market
        rows: tuple[tuple[str, str, Any, str, str | None], ...] = (
            ("Share price", "price", m.price, "usd", "share_price"),
            ("Price date", "price_date", m.price_date, "text", None),
            ("Diluted shares", "shares", m.shares, "count", "shares"),
            ("Net debt (negative for net cash)", "net_debt", m.net_debt, "money", "net_debt"),
            (
                "Minority interest",
                "minority_interest",
                m.minority_interest,
                "money",
                "minority_interest",
            ),
            ("Preferred stock", "preferred", m.preferred, "money", "preferred"),
            (
                "Non-operating assets",
                "non_operating_assets",
                m.non_operating_assets,
                "money",
                "non_operating_assets",
            ),
        )
        if m.target_years:
            rows += (
                (
                    "Target horizon, years (scenario values grown at the cost of equity)",
                    "target_years",
                    m.target_years,
                    "years",
                    "target_years",
                ),
            )
        for label, key, value, kind, name in rows:
            r = self._row(s, r, label, f"market.{key}", value, kind, name=name)
        r = self._row(
            s,
            r,
            "Claims: net debt + minorities + preferred - non-operating assets",
            "",
            self.inputs.claims,
            "money",
            name="claims",
            formula="=net_debt+minority_interest+preferred-non_operating_assets",
            note="EV less equity value in every model",
        )
        return self._row(
            s,
            r,
            "Market capitalization: price x shares",
            "",
            m.price * m.shares,
            "money",
            name="market_cap",
            formula="=share_price*shares",
            note="",
        )

    def _wacc(self, s: _Sheet, r: int) -> int:
        s.section(r, "Cost of capital ([wacc])", self.src_col + 1)
        r += 1
        w = self.config.wacc
        res = self.result.wacc
        for label, field, name, kind in (
            ("Risk-free rate", "risk_free", "rf", "pct"),
            ("Equity risk premium", "equity_risk_premium", "erp", "pct"),
            ("Beta, raw regression", "beta", "beta_raw", "beta"),
            ("Size premium", "size_premium", "size_premium", "pct"),
            ("Pretax cost of debt", "pretax_cost_of_debt", "kd_pretax", "pct"),
            ("Tax rate for the debt shield", "tax_rate", "wacc_tax", "pct"),
            ("Debt weight, debt / (debt + equity)", "debt_weight", "w_debt", "pct"),
        ):
            r = self._row(s, r, label, f"wacc.{field}", getattr(w, field), kind, name=name)
        formulas = (
            (
                f"Blume-adjusted beta: {BLUME_RAW_WEIGHT} x raw + {BLUME_MARKET_WEIGHT}",
                "beta_adj",
                f"={BLUME_RAW_WEIGHT}*beta_raw+{BLUME_MARKET_WEIGHT}",
                res.beta,
                "beta",
            ),
            (
                "Cost of equity: rf + beta x ERP + size premium",
                "cost_of_equity",
                "=rf+beta_adj*erp+size_premium",
                res.cost_of_equity,
                "pct",
            ),
            (
                "After-tax cost of debt",
                "kd_after_tax",
                "=kd_pretax*(1-wacc_tax)",
                res.after_tax_cost_of_debt,
                "pct",
            ),
            ("Equity weight", "w_equity", "=1-w_debt", res.equity_weight, "pct"),
            (
                "WACC: w_e x r_e + w_d x r_d x (1 - t)",
                "wacc_capm",
                "=w_equity*cost_of_equity+w_debt*kd_after_tax",
                res.wacc,
                "pct",
            ),
        )
        for label, name, formula, cached, kind in formulas:
            r = self._row(s, r, label, "", cached, kind, name=name, formula=formula, note="")
        s.text(r, 0, "Check: WACC from the Python run", "check")
        s.number(r, 2, res.wacc, "pct", "check")
        s.text(r + 1, 0, "Difference: workbook - Python", "check")
        s.formula(r + 1, 2, f"={s.a1(r - 1, 2)}-{s.a1(r, 2)}", 0.0, "factor", "check")
        return r + 2

    def _drivers(self, s: _Sheet, r: int) -> int:
        options = list(self.options)
        last = self.option_col(options[-1])
        s.section(r, "Scenario selector and DCF drivers ([dcf] and [scenarios])", self.src_col + 1)
        r += 1
        s.text(r, 0, "Scenario in use", "bold")
        s.text(r, 1, "selector", "key")
        s.ws.write_string(r, 2, self.selected, self.styles.get("text", "input"))
        self.define(SELECTOR, s, r, 2, "Scenario in use")
        hdr = r + 3
        header_range = f"{s.a1(hdr, 3, absolute=True)}:{s.a1(hdr, last, absolute=True)}"
        source: Any = options if len(",".join(options)) <= 250 else f"={header_range}"
        s.ws.data_validation(
            r,
            2,
            r,
            2,
            {
                "validate": "list",
                "source": source,
                "input_title": "Scenario",
                "input_message": "dcf is the [dcf] table; a scenario overrides the fields it sets.",
            },
        )
        s.text(
            r,
            self.src_col,
            f"Pick {DCF_OPTION} or a scenario; the projection, the values and the grids follow it.",
            "note",
        )
        s.text(
            r + 1,
            0,
            "Live = INDEX of the dcf and scenario columns at the selector. In a scenario "
            "column a blue cell is its override and a black cell links to dcf.",
            "note",
        )
        for col, header in ((0, "Driver"), (1, "Key in the file"), (2, "Live")):
            s.text(hdr, col, header, "header")
        for option in options:
            s.text(hdr, self.option_col(option), option, "header")
        s.text(hdr, self.src_col, "Source (comment in the file)", "header")
        r = hdr + 1
        if self.config.scenarios:
            first = s.a1(r, self.option_col(options[1]))
            total = sum(sc.probability for sc in self.config.scenarios.values())
            s.text(r, 0, "Scenario probability (Live: the sum, must be 100%)")
            s.text(r, 1, "scenarios.<name>.probability", "key")
            s.formula(r, 2, f"=SUM({first}:{s.a1(r, last)})", total, "pct")
            notes = []
            for name, scenario in self.config.scenarios.items():
                col = self.option_col(name)
                s.number(r, col, scenario.probability, "pct", "input")
                self.prob_cells[name] = s.a1(r, col, absolute=True, sheet=True)
                comment = self.comments.comment(f"scenarios.{name}.probability")
                if comment:
                    notes.append(f"{name}: {comment}")
            if notes:
                s.text(r, self.src_col, "; ".join(notes), "note")
            r += 1
        s.text(r, 0, "Explicit years (fixed when the workbook is built)")
        s.text(r, 1, "dcf.horizon", "key")
        s.number(r, 2, self.n, "int", "formula")
        s.text(r, self.src_col, "Change the horizon in the file and rebuild the workbook", "note")
        r += 1
        for driver in self._driver_list():
            r = self._driver_row(s, r, driver, header_range, last)
        return r

    def _driver_list(self) -> list[_Driver]:
        def path(field: str) -> list[_Driver]:
            prefix, label, kind = _PATH_FIELDS[field]
            return [
                _Driver(field, t, f"{prefix}{t}", f"{label}, year {t}", kind)
                for t in range(1, self.n + 1)
            ]

        def scalar(field: str) -> _Driver:
            name, label, kind = _SCALAR_FIELDS[field]
            return _Driver(field, None, name, label, kind)

        out = [scalar("revenue"), *path("revenue_growth"), *path("ebit_margin"), *path("tax_rate")]
        out.append(scalar("nol"))
        if self.mode == "s2c":
            out.append(scalar("sales_to_capital"))
        else:
            out += path("capex_pct_revenue")
        if self.has_da:
            out += path("da_pct_revenue")
        if self.mode == "capex":
            out += path("nwc_pct_revenue")
        out += [scalar("wacc"), scalar("terminal_growth")]
        if self.has_roic:
            out.append(scalar("terminal_roic"))
        if self.has_exit:
            out.append(scalar("exit_ev_ebitda"))
        out.append(scalar("mid_year"))
        return out

    def _driver_row(self, s: _Sheet, r: int, d: _Driver, header_range: str, last: int) -> int:
        self.driver_rows[(d.field, d.year)] = r
        s.text(r, 0, d.label)
        s.text(r, 1, d.key, "key")
        year_one = self.driver_rows.get((d.field, 1)) if d.year is not None else None
        dcf_col = self.option_col(DCF_OPTION)
        for option, inputs in self.options.items():
            col = self.option_col(option)
            value = _input_value(inputs, d.field, d.year)
            if option == DCF_OPTION:
                if d.field == "wacc" and "wacc" not in self.config.dcf:
                    s.formula(r, col, "=wacc_capm", value, d.kind)
                    continue
                raw = self.config.dcf.get(d.field)
            else:
                overrides = self.config.scenarios[option].overrides
                if d.field not in overrides:
                    s.formula(r, col, f"={s.a1(r, dcf_col)}", value, d.kind)
                    continue
                raw = overrides[d.field]
            # A single value (or a model default) fills every year: years 2+ link to year 1.
            single = raw is None or _is_scalar(raw)
            if d.year is not None and d.year > 1 and year_one is not None and single:
                s.formula(r, col, f"={s.a1(year_one, col)}", value, d.kind)
            else:
                s.number(r, col, value, d.kind, "input")
        live = _input_value(self.options[self.selected], d.field, d.year)
        row_range = f"{s.a1(r, 3, absolute=True)}:{s.a1(r, last, absolute=True)}"
        s.formula(r, 2, f"=INDEX({row_range},MATCH({SELECTOR},{header_range},0))", live, d.kind)
        self.define(d.name, s, r, 2, d.label)
        if d.year in (None, 1):
            note = self._driver_note(d.field)
            if note:
                s.text(r, self.src_col, note, "note")
        return r + 1

    def _driver_note(self, field: str) -> str:
        if field == "wacc" and "wacc" not in self.config.dcf:
            text = "follows [wacc]: the dcf cell is wacc_capm"
        elif field in self.config.dcf:
            text = self.comments.comment(f"dcf.{field}")
        else:
            default = _input_value(self.inputs, field, 1)
            text = f"not in the file; the model default ({default:g})"
        overridden = [name for name, sc in self.config.scenarios.items() if field in sc.overrides]
        if overridden:
            text = f"{text}; overridden by {', '.join(overridden)}".lstrip("; ")
        return text

    def _multiples(self, s: _Sheet, r: int) -> int:
        s.section(r, "Company metrics for peer multiples ([multiples])", self.src_col + 1)
        r += 1
        m = self.config.multiples
        revenue_row = self.driver_rows[("revenue", None)]
        if m.revenue is None:
            r = self._row(
                s,
                r,
                "Revenue (default: the [dcf] revenue)",
                "multiples.revenue",
                self.inputs.revenue,
                "money",
                name="m_revenue",
                formula=f"={s.a1(revenue_row, self.option_col(DCF_OPTION))}",
                note="not in the file; links to the dcf column's base-year revenue",
            )
        else:
            r = self._row(s, r, "Revenue", "multiples.revenue", m.revenue, "money", name="m_revenue")
        for label, field, name in (
            ("EBITDA", "ebitda", "m_ebitda"),
            ("Earnings (net income to common)", "earnings", "m_earnings"),
            ("Book value (common equity)", "book_value", "m_book"),
        ):
            r = self._row(s, r, label, f"multiples.{field}", getattr(m, field), "money", name=name)
        return r

    def _year_inputs(
        self,
        s: _Sheet,
        r: int,
        key: str,
        label: str,
        raw: Any,
        years: int,
        prefix: str,
        kind: str,
    ) -> int:
        """A per-year input: year 1 an input; later years link to it for a single value."""
        values = _per_year(raw, years)
        scalar = raw is None or _is_scalar(raw)
        first = r
        for t in range(1, years + 1):
            s.text(r, 0, f"{label}, year {t}")
            s.text(r, 1, f"{key}[{t}]", "key")
            if t > 1 and scalar:
                s.formula(r, 2, f"={s.a1(first, 2)}", values[t - 1], kind)
            else:
                s.number(r, 2, values[t - 1], kind, "input")
            self.define(f"{prefix}{t}", s, r, 2, f"{label}, year {t}")
            if t == 1:
                note = self.comments.comment(key)
                if raw is None:
                    note = "not in the file; the model default (0)"
                if note:
                    s.text(r, self.src_col, note, "note")
            r += 1
        return r

    def _ri_inputs(self, s: _Sheet, r: int) -> int:
        ri = self.config.residual_income or {}
        inputs = self.config.residual_income_inputs()
        assert inputs is not None
        s.section(r, "Residual income ([residual_income])", self.src_col + 1)
        r += 1
        r = self._row(
            s,
            r,
            "Book value B0 (common)",
            "residual_income.book_value",
            inputs.book_value,
            "money",
            name="ri_book",
        )
        key = "residual_income.cost_of_equity"
        if "cost_of_equity" in ri:
            r = self._row(s, r, "Cost of equity", key, inputs.cost_of_equity, "pct", name="ri_coe")
        else:
            r = self._row(
                s,
                r,
                "Cost of equity (follows the [wacc] CAPM)",
                key,
                inputs.cost_of_equity,
                "pct",
                name="ri_coe",
                formula="=cost_of_equity",
                note="not in the file; follows cost_of_equity from [wacc]",
            )
        if inputs.roe is not None:
            r = self._year_inputs(
                s,
                r,
                "residual_income.roe",
                "ROE on beginning book",
                inputs.roe,
                inputs.years,
                "ri_roe_y",
                "pct",
            )
        else:
            r = self._year_inputs(
                s,
                r,
                "residual_income.earnings",
                "Earnings",
                inputs.earnings,
                inputs.years,
                "ri_earnings_y",
                "money",
            )
        r = self._year_inputs(
            s,
            r,
            "residual_income.payout_ratio",
            "Payout ratio",
            ri.get("payout_ratio"),
            inputs.years,
            "ri_payout_y",
            "pct",
        )
        r = self._row(
            s,
            r,
            "Persistence factor omega",
            "residual_income.persistence",
            inputs.persistence,
            "factor",
            name="ri_persistence",
            note=None if "persistence" in ri else "not in the file; the model default (0)",
        )
        s.text(r, 0, f"Explicit years: {inputs.years} (fixed when the workbook is built)")
        s.text(r, 1, "residual_income.horizon", "key")
        return r + 1

    def _ddm_inputs(self, s: _Sheet, r: int) -> int:
        ddm = self.config.ddm or {}
        inputs = self.config.ddm_inputs()
        assert inputs is not None
        s.section(r, "Dividend discount ([ddm])", self.src_col + 1)
        r += 1
        r = self._row(
            s,
            r,
            "Last annual dividend per share, D0",
            "ddm.last_dividend",
            inputs.last_dividend,
            "usd",
            name="ddm_d0",
        )
        if "required_return" in ddm:
            r = self._row(
                s,
                r,
                "Required return",
                "ddm.required_return",
                inputs.required_return,
                "pct",
                name="ddm_r",
            )
        else:
            r = self._row(
                s,
                r,
                "Required return (follows the [wacc] CAPM)",
                "ddm.required_return",
                inputs.required_return,
                "pct",
                name="ddm_r",
                formula="=cost_of_equity",
                note="not in the file; follows cost_of_equity from [wacc]",
            )
        r = self._row(
            s,
            r,
            "Long-run dividend growth",
            "ddm.terminal_growth",
            inputs.terminal_growth,
            "pct",
            name="ddm_g",
        )
        if inputs.high_growth is not None:
            r = self._row(
                s,
                r,
                "First-stage dividend growth",
                "ddm.high_growth",
                inputs.high_growth,
                "pct",
                name="ddm_gs",
            )
        if inputs.model == "h_model":
            r = self._row(
                s,
                r,
                "First-stage years n (H = n / 2)",
                "ddm.high_years",
                inputs.high_years,
                "int",
                name="ddm_n",
            )
        elif inputs.high_years:
            # The two-stage rows are laid out when the workbook is built; no formula reads it.
            r = self._row(
                s,
                r,
                "First-stage years (fixed when the workbook is built)",
                "ddm.high_years",
                inputs.high_years,
                "int",
                role="formula",
            )
        s.text(r, 0, f"Model: {inputs.model} (fixed when the workbook is built)")
        s.text(r, 1, "ddm.h_model", "key")
        return r + 1

    # -------------------------------------------------------------- Historical

    def historical_sheet(self) -> None:
        if self.history is not None:
            self._history_sheet(self.history)
            return
        s = _Sheet(self, HISTORICAL, {0: 72, 1: 26, 2: 16})
        s.text(0, 0, "Screen row the assumptions were seeded from", "title")
        s.text(2, 0, self.history_note, "note")
        row = self.historical
        if row is None:
            s.text(1, 0, "No screen row was given to the builder.", "note")
            return
        as_of = row.get("as_of") or self.config.company.as_of
        s.text(
            1,
            0,
            f"workspace/screen.csv, screen run {as_of}. Values as the screen "
            "computed them; the Assumptions sheet holds the edited values.",
            "note",
        )
        r = 3
        for col, header in enumerate(("Item", "Screen column", "Value")):
            s.text(r, col, header, "header")
        r += 1
        at: dict[str, int] = {}
        group = None
        for item_group, column, label, kind in HISTORICAL_ITEMS:
            if item_group != group:
                group = item_group
                s.section(r, group, 3)
                r += 1
            value = row.get(column)
            at[column] = r
            s.text(r, 0, label)
            s.text(r, 1, column, "key")
            if kind == "text":
                s.text(r, 2, value)
            else:
                s.number(r, 2, value if _finite(value) else None, kind, "input")
            r += 1
        r += 1
        s.section(
            r,
            "Seed ratios, before the file's clipping and rounding (methodology, valuation files)",
            3,
        )
        r += 1
        for label, formula, cached, kind in _seed_ratios(row, {k: s.a1(i, 2) for k, i in at.items()}):
            s.text(r, 0, label)
            s.formula(r, 2, formula, _or_na(cached), kind)
            r += 1
        s.ws.freeze_panes(4, 0)

    def _history_sheet(self, history: pl.DataFrame) -> None:
        """Fiscal years across, items down, the tag and source of the latest year at right."""
        periods = history.select("fiscal_year", "period_end").unique().sort("fiscal_year")
        years = periods.get_column("fiscal_year").to_list()
        n = len(years)
        tag_col, source_col, width = n + 1, n + 2, n + 3
        widths = {0: 58, tag_col: 64, source_col: 10} | {c: 14 for c in range(1, n + 1)}
        s = _Sheet(self, HISTORICAL, widths)
        s.text(0, 0, f"Statement history from SEC EDGAR, FY{years[0]} to FY{years[-1]}", "title")
        cik = (self.historical or {}).get("cik")
        s.text(
            1,
            0,
            "Annual XBRL values"
            + (f" for CIK {cik}" if cik else "")
            + " from the screen's frames file (frames_long.parquet), as "
            "filed; the Assumptions sheet holds the edited values. Money in dollars and "
            "shares, both shown in millions.",
            "note",
        )
        r = 3
        s.text(r, 0, "Item", "header")
        for j, (year, end) in enumerate(periods.iter_rows()):
            s.ws.write_string(r, 1 + j, f"FY{year}", self.styles.get("text", "header"))
            s.text(r + 1, 1 + j, end.isoformat(), "date")
        s.text(r, tag_col, "XBRL tag, latest year", "header")
        s.text(r, source_col, "Source", "header")
        s.text(r + 1, 0, "Fiscal year end", "key")
        r += 2
        meta = {item.key: item for item in hist.HISTORY_ITEMS}
        cells: dict[str, dict[int, str]] = {}
        group = None
        for part in history.partition_by("item", maintain_order=True):
            key = part.item(0, "item")
            item = meta.get(key)
            item_group = item.group if item is not None else "Statement values"
            if item_group != group:
                group = item_group
                s.section(r, group, width)
                r += 1
            kind = "count" if item is not None and item.unit == "shares" else "money"
            values = dict(zip(part.get_column("fiscal_year"), part.get_column("value")))
            s.text(r, 0, part.item(0, "label"))
            cells[key] = {}
            for j, year in enumerate(years):
                s.number(r, 1 + j, values.get(year), kind, "input")
                cells[key][year] = s.a1(r, 1 + j)
            filed = part.filter(pl.col("value").is_not_null()).sort("fiscal_year")
            if filed.is_empty():
                s.text(r, tag_col, "not in the frames file", "note")
            else:
                tag = filed.item(-1, "tag")
                if filed.get_column("tag").n_unique() > 1:
                    tag += " (the tag changed; see Sources)"
                s.text(r, tag_col, tag, "key")
                s.text(r, source_col, filed.item(-1, "source"))
            r += 1
        r += 1
        s.section(r, "Ratios: formulas on the values above", width)
        r += 1
        ratios = {
            row["fiscal_year"]: row for row in hist.history_ratios(history).iter_rows(named=True)
        }
        for key, (label, kind) in hist.RATIO_LABELS.items():
            s.text(r, 0, label)
            for j, year in enumerate(years):
                prior = years[j - 1] if j > 0 and years[j - 1] == year - 1 else None
                formula = _history_formula(key, cells, year, prior)
                if formula is None:
                    s.number(r, 1 + j, "n/a", kind, "formula")
                else:
                    s.formula(r, 1 + j, formula, _or_na(ratios[year][key]), kind)
            r += 1
        r += 1
        s.section(r, "Legend", width)
        for line in _HISTORY_LEGEND:
            r += 1
            s.text(r, 0, line, "note")
        s.ws.freeze_panes(5, 1)

    # -------------------------------------------------------------- Projected

    def projected(self) -> None:
        n = self.n
        widths = {0: 62} | {1 + t: 15 for t in range(0, n + 1)}
        s = self.p = _Sheet(self, PROJECTED, widths)
        s.text(0, 0, "Projected free cash flow to the firm", "title")
        s.text(
            1,
            0,
            "Every cell is a formula on the Assumptions sheet's named inputs; the selector "
            "there switches scenarios. Money shown in millions.",
            "note",
        )
        proj = self.result.projection
        py = {col: proj.get_column(col).to_list() for col in proj.columns}
        year_row = 3
        s.text(year_row, 0, "Year", "header")
        for t in range(0, n + 1):
            s.number(year_row, 1 + t, t, "year", "header")
        keys = ["growth", "revenue", "margin", "ebit", "tax", "nol_used", "taxes", "nopat", "nol"]
        if self.has_da:
            keys += ["da", "ebitda"]
        if self.mode == "capex":
            keys += ["capex", "nwc"]
        keys += ["reinvestment", "fcff", "period", "df", "pv"]
        rows = {key: year_row + 1 + i for i, key in enumerate(keys)}
        reinvest_label = (
            "Reinvestment: capex - D&A + working capital"
            if self.mode == "capex"
            else "Reinvestment: revenue increase / sales to capital"
        )
        labels = {
            "growth": ("Revenue growth", "pct", "revenue_growth"),
            "revenue": ("Revenue", "money", "revenue"),
            "margin": ("EBIT margin", "pct", "ebit_margin"),
            "ebit": ("EBIT", "money", "ebit"),
            "tax": ("Operating tax rate", "pct", "tax_rate"),
            "nol_used": ("NOL used: MIN(opening NOL, EBIT) when EBIT > 0", "money", "nol_used"),
            "taxes": ("Operating tax: tax rate x (EBIT - NOL used); none on a loss", "money", "tax"),
            "nopat": ("NOPAT: EBIT - operating tax", "money", "nopat"),
            "nol": ("NOL balance at year end: MAX(opening NOL - EBIT, 0)", "money", "nol_balance"),
            "da": ("D&A", "money", "depreciation"),
            "ebitda": ("EBITDA: EBIT + D&A", "money", "ebitda"),
            "capex": ("Capital expenditure", "money", "capex"),
            "nwc": ("Working-capital investment", "money", "nwc_investment"),
            "reinvestment": (reinvest_label, "money", "reinvestment"),
            "fcff": ("FCFF: NOPAT - reinvestment", "money", "fcff"),
            "period": ("Discount period (t, less 0.5 if mid-year)", "num", "discount_period"),
            "df": ("Discount factor: 1 / (1 + WACC)^period", "factor", "discount_factor"),
            "pv": ("PV of FCFF", "money", "pv_fcff"),
        }

        def at(key: str, t: int) -> str:
            return s.a1(rows[key], 1 + t)

        def formula(key: str, t: int) -> str:
            # Lambdas, so only the rows this model has are looked up.
            change = f"({at('revenue', t)}-{at('revenue', t - 1)})"
            build: dict[str, Callable[[], str]] = {
                "growth": lambda: f"=growth_y{t}",
                "revenue": lambda: f"={at('revenue', t - 1)}*(1+{at('growth', t)})",
                "margin": lambda: f"=ebit_margin_y{t}",
                "ebit": lambda: f"={at('revenue', t)}*{at('margin', t)}",
                "tax": lambda: f"=tax_y{t}",
                "nol_used": lambda: f"=MIN({at('nol', t - 1)},MAX({at('ebit', t)},0))",
                "taxes": lambda: f"={at('tax', t)}*MAX({at('ebit', t)}-{at('nol_used', t)},0)",
                "nopat": lambda: f"={at('ebit', t)}-{at('taxes', t)}",
                "nol": lambda: f"=MAX({at('nol', t - 1)}-{at('ebit', t)},0)",
                "da": lambda: f"={at('revenue', t)}*da_pct_y{t}",
                "ebitda": lambda: f"={at('ebit', t)}+{at('da', t)}",
                "capex": lambda: f"={at('revenue', t)}*capex_pct_y{t}",
                "nwc": lambda: f"=nwc_pct_y{t}*{change}",
                "reinvestment": lambda: (
                    f"={at('capex', t)}-{at('da', t)}+{at('nwc', t)}"
                    if self.mode == "capex"
                    else f"={change}/sales_to_capital"
                ),
                "fcff": lambda: f"={at('nopat', t)}-{at('reinvestment', t)}",
                "period": lambda: f"={s.a1(year_row, 1 + t)}-0.5*mid_year",
                "df": lambda: f"=1/(1+wacc)^{at('period', t)}",
                "pv": lambda: f"={at('fcff', t)}*{at('df', t)}",
            }
            return build[key]()

        for key in keys:
            label, kind, column = labels[key]
            role = "result" if key == "fcff" else "formula"
            s.text(rows[key], 0, label, "bold" if key == "fcff" else "text")
            if key == "revenue":
                s.formula(rows[key], 1, "=revenue_0", self.inputs.revenue, kind)
            if key == "nol":
                s.formula(rows[key], 1, "=nol_0", self.inputs.nol, kind)
            for t in range(1, n + 1):
                cached = py[column][t - 1]
                if cached is None and key in ("da", "ebitda"):
                    # Only a scenario sets D&A: the dcf column holds 0, so EBITDA = EBIT.
                    cached = 0.0 if key == "da" else py["ebit"][t - 1]
                s.formula(rows[key], 1 + t, formula(key, t), cached, kind, role)
        check_row = rows["pv"] + 2
        diff_row = check_row + 1
        s.text(check_row, 0, "Check: FCFF from the Python run of [dcf]", "check")
        s.text(diff_row, 0, "Difference: workbook - Python", "check")
        for t in range(1, n + 1):
            s.number(check_row, 1 + t, py["fcff"][t - 1], "money", "check")
            diff = f"={at('fcff', t)}-{s.a1(check_row, 1 + t)}"
            s.formula(diff_row, 1 + t, diff, 0.0, "money", "check")
        self._valuation(s, diff_row + 2, rows, year_row, diff_row)
        s.ws.freeze_panes(year_row + 1, 1)

    def _valuation(
        self, s: _Sheet, r: int, rows: Mapping[str, int], year_row: int, diff_row: int
    ) -> int:
        n = self.n
        f = self.result.fcff
        inputs = self.inputs
        market = self.config.market
        last = 1 + n
        last_year = s.a1(year_row, last)
        pv_range = f"{s.a1(rows['pv'], 2)}:{s.a1(rows['pv'], last)}"
        ebit_n, rate_n = s.a1(rows["ebit"], last), s.a1(rows["tax"], last)
        revenue_n, nol_n = s.a1(rows["revenue"], last), s.a1(rows["nol"], last)
        s.section(r, "Valuation: FCFF to equity value per share", 4)
        r += 1
        keys = ["sum", "tnopat", "treinv", "tfcff", "unused", "tv", "tperiod", "pvtv", "ev"]
        keys += ["claims", "equity", "shares", "vps"]
        b = {key: s.a1(r + 1 + i, 1) for i, key in enumerate(keys)}
        ebit_next = f"{ebit_n}*(1+g_terminal)"
        if self.mode == "capex":
            net_capex = f"({s.a1(rows['capex'], last)}-{s.a1(rows['da'], last)})"
            by_mode = f"{net_capex}*(1+g_terminal)+nwc_pct_y{n}*g_terminal*{revenue_n}"
            reinvest_label = (
                "Terminal reinvestment: net capex N x (1 + g) + working-capital % x g x revenue N"
            )
        else:
            by_mode = f"g_terminal*{revenue_n}/sales_to_capital"
            reinvest_label = "Terminal reinvestment: g x revenue N / sales to capital"
        reinvest = f"={by_mode}"
        if self.has_roic:
            reinvest = f"=IF(terminal_roic>0,MAX({b['tnopat']},0)*g_terminal/terminal_roic,{by_mode})"
            reinvest_label += " (MAX(NOPAT N+1, 0) x g / terminal ROIC when ROIC > 0)"
        mid = 0.5 if inputs.mid_year else 0.0
        vps = f.per_share_gordon
        upside = None if vps is None else vps / market.price - 1
        spec: list[_Spec] = [
            ("py:sum", "Sum of PV of explicit FCFF", f"=SUM({pv_range})", f.pv_explicit, "money"),
            (
                "py:tnopat",
                "Terminal-year NOPAT, year N+1: EBIT N x (1 + g), taxed if positive, no NOL",
                f"={ebit_next}-{rate_n}*MAX({ebit_next},0)",
                f.terminal_nopat,
                "money",
            ),
            ("py:treinv", reinvest_label, reinvest, f.terminal_reinvestment, "money"),
            (
                "py:tfcff",
                "Terminal-year FCFF, year N+1: NOPAT - reinvestment",
                f"={b['tnopat']}-{b['treinv']}",
                f.terminal_fcff,
                "money",
            ),
            (
                "py:unused",
                "NOL left at year N (not valued in the terminal value)",
                f"={nol_n}",
                f.unused_nol,
                "money",
            ),
            (
                "py:tv",
                "Terminal value, Gordon: FCFF N+1 / (WACC - g)",
                f"=IF(wacc>g_terminal,{b['tfcff']}/(wacc-g_terminal),NA())",
                f.terminal_value_gordon,
                "money",
            ),
            (
                "tperiod",
                "Terminal discount period (N, less 0.5 if mid-year)",
                f"={last_year}-0.5*mid_year",
                n - mid,
                "num",
            ),
            (
                "py:pvtv",
                "PV of terminal value",
                f"={b['tv']}/(1+wacc)^{b['tperiod']}",
                f.pv_terminal_gordon,
                "money",
            ),
            (
                "py:ev",
                "Enterprise value",
                f"={b['sum']}+{b['pvtv']}",
                f.enterprise_value_gordon,
                "money",
            ),
            (
                "claims",
                "Less claims: net debt + minorities + preferred - non-operating assets",
                "=claims",
                inputs.claims,
                "money",
            ),
            (
                "py:equity",
                "Equity value",
                f"={b['ev']}-{b['claims']}",
                f.equity_value_gordon,
                "money",
            ),
            ("shares", "Diluted shares", "=shares", market.shares, "count"),
            ("py:vps", "Value per share", f"={b['equity']}/{b['shares']}", vps, "usd"),
            ("price", "Share price", "=share_price", market.price, "usd"),
            ("py:upside", "Upside to price", f"={b['vps']}/share_price-1", upside, "pct"),
            (
                "py:tshare",
                "Terminal value share of EV",
                f"=IF({b['ev']}>0,{b['pvtv']}/{b['ev']},{_NA})",
                f.terminal_share_gordon,
                "pct",
            ),
        ]
        if inputs.da_pct_revenue is not None:
            # Only when [dcf] sets D&A: with D&A from a scenario alone, the dcf column's
            # EBITDA is EBIT and Python reports no implied multiple.
            ebitda_n = s.a1(rows["ebitda"], last)
            restated = f"{b['tv']}*(1+wacc)^({last_year}-{b['tperiod']})"
            spec += [
                ("py:ebitda", "EBITDA, year N", f"={ebitda_n}", f.terminal_ebitda, "money"),
                (
                    "py:implied",
                    "Implied exit EV/EBITDA of the Gordon value",
                    f"=IF(AND({b['tv']}>0,{ebitda_n}>0),{restated}/{ebitda_n},{_NA})",
                    f.implied_exit_multiple,
                    "mult",
                ),
            ]
        if self.has_exit:
            e0 = r + 1 + len(spec)
            e = {k: s.a1(e0 + i, 1) for i, k in enumerate(["mult", "tv", "pv", "ev", "eq", "vps"])}
            ebitda_n = s.a1(rows["ebitda"], last)
            exit_vps = f.per_share_exit
            spec += [
                (
                    "mult",
                    "Exit EV/EBITDA",
                    "=exit_multiple",
                    _input_value(inputs, "exit_ev_ebitda", None),
                    "mult",
                ),
                (
                    "py:exit_tv",
                    "Terminal value, exit multiple x EBITDA N",
                    f"=IF(AND(exit_multiple>0,{ebitda_n}>0),exit_multiple*{ebitda_n},{_NA})",
                    f.terminal_value_exit,
                    "money",
                ),
                (
                    "py:exit_pv",
                    "PV of exit value (discounted from year N)",
                    f"=IF(ISNUMBER({e['tv']}),{e['tv']}/(1+wacc)^{last_year},{_NA})",
                    f.pv_terminal_exit,
                    "money",
                ),
                (
                    "py:exit_ev",
                    "Enterprise value, exit",
                    f"=IF(ISNUMBER({e['pv']}),{b['sum']}+{e['pv']},{_NA})",
                    f.enterprise_value_exit,
                    "money",
                ),
                (
                    "py:exit_eq",
                    "Equity value, exit",
                    f"=IF(ISNUMBER({e['ev']}),{e['ev']}-claims,{_NA})",
                    f.equity_value_exit,
                    "money",
                ),
                (
                    "py:exit_vps",
                    "Value per share, exit",
                    f"=IF(ISNUMBER({e['eq']}),{e['eq']}/shares,{_NA})",
                    exit_vps,
                    "usd",
                ),
                (
                    "py:exit_upside",
                    "Upside to price, exit",
                    f"=IF(ISNUMBER({e['vps']}),{e['vps']}/share_price-1,{_NA})",
                    None if exit_vps is None else exit_vps / market.price - 1,
                    "pct",
                ),
            ]
        r, at = self.value_block(s, r, spec)
        for key, name, label in (
            ("ev", "ev_gordon", "Enterprise value, FCFF Gordon"),
            ("equity", "equity_gordon", "Equity value, FCFF Gordon"),
            ("vps", "value_per_share", "Value per share, FCFF Gordon"),
        ):
            self.define(name, s, at[key], 1, label)
        self.summary_refs["fcff_gordon"] = (s.a1(at["vps"], 1, absolute=True, sheet=True), vps)
        if self.has_exit:
            self.define("value_per_share_exit", s, at["exit_vps"], 1, "Value per share, FCFF exit")
            ref = s.a1(at["exit_vps"], 1, absolute=True, sheet=True)
            self.summary_refs["fcff_exit"] = (ref, f.per_share_exit)
        diffs = f"{s.a1(diff_row, 2)}:{s.a1(diff_row, last)}"
        block = f"{s.a1(at['sum'], 3)}:{s.a1(r - 1, 3)}"
        r += 1
        s.text(
            r,
            0,
            "Check: the workbook matches the Python run of [dcf] (holds while the selector is "
            "dcf or a scenario without overrides)",
            "check",
        )
        s.formula(r, 1, _check_formula(diffs, block), "OK", "text", "check")
        return r + 1

    # -------------------------------------------------------------- Analysis

    def analysis(self) -> None:
        widths = {0: 58} | {c: 14 for c in range(1, 16)}
        s = _Sheet(self, ANALYSIS, widths)
        s.text(0, 0, "Analysis: values per share, scenarios, sensitivity, peers", "title")
        s.text(
            1,
            0,
            "Formulas on the Assumptions sheet's names; gray italic cells hold the Python run "
            "for the checks.",
            "note",
        )
        models = [("fcff_gordon", "FCFF, Gordon terminal value")]
        if self.has_exit:
            models.append(("fcff_exit", "FCFF, exit multiple"))
        if self.result.residual_income is not None:
            models.append(("residual_income", "Residual income"))
        if self.result.ddm is not None:
            models.append(("ddm", "Dividend discount"))
        present = self._peer_multiples_present()
        models += [(f"peer_{m}", f"Peers, median {_PEER_LABELS[m]}") for m in present]
        if self.result.target is not None:
            models.append(("scenario_target", "Scenario target, probability-weighted"))
        summary_row = 4
        r = summary_row + len(models) + 2
        if self.result.target is not None:
            r = self._scenario_target(s, r) + 1
        for grid in self.config.grids:
            r = self._grid(s, r, grid, self.result.grids[grid.name]) + 1
        if present:
            r = self._peers(s, r, present) + 1
        if self.result.residual_income is not None:
            r = self._residual_income(s, r) + 1
        if self.result.ddm is not None:
            self._ddm(s, r)
        self._summary(s, summary_row, models)
        s.ws.freeze_panes(2, 1)

    def _summary(self, s: _Sheet, r: int, models: Sequence[tuple[str, str]]) -> None:
        s.section(r - 1, "Value per share by model", 5)
        for col, header in enumerate(("Model", "Value per share", "Upside", "Python", "Difference")):
            s.text(r, col, header, "header")
        python = {
            row["model"]: row["value_per_share"]
            for row in self.result.summary().iter_rows(named=True)
        }
        price = self.config.market.price
        for i, (model, label) in enumerate(models, start=1):
            row = r + i
            ref, cached = self.summary_refs[model]
            b = s.a1(row, 1)
            s.text(row, 0, label)
            s.formula(row, 1, f"={ref}", _or_na(cached), "usd", "result")
            upside = cached / price - 1 if _finite(cached) else "n/a"
            s.formula(row, 2, f"=IF(ISNUMBER({b}),{b}/share_price-1,{_NA})", upside, "pct")
            if _finite(python.get(model)):
                s.number(row, 3, python[model], "usd", "check")
                s.formula(row, 4, f"={b}-{s.a1(row, 3)}", 0.0, "usd", "check")

    def _scenario_target(self, s: _Sheet, r: int) -> int:
        target = self.result.target
        assert target is not None
        frame = {row["scenario"]: row for row in self.result.scenarios.iter_rows(named=True)}
        dated = bool(self.config.market.target_years)
        if dated:
            # The horizon is an input, so the title names it and the row below reads it:
            # an edit to target_years changes both the values and the months shown.
            title = (
                "Scenario target, dated: each scenario's FCFF Gordon value per share grown "
                "target_years (Assumptions) at the cost of equity"
            )
        else:
            title = "Scenario target: each scenario's FCFF Gordon value per share"
        s.section(r, title, 7)
        r += 1
        s.text(
            r,
            0,
            "Each value is the whole model on that scenario's column of the Assumptions sheet, "
            "so it does not depend on the selector; the loss balance by year sits in the "
            "grouped rows under the table.",
            "note",
        )
        r += 1
        if dated:
            s.text(r, 0, "Target horizon")
            months = 12 * self.config.market.target_years
            s.formula(r, 1, "=12*target_years", months, "months")
            r += 1
        headers = (
            "Scenario",
            "Probability",
            "Value per share",
            "Upside",
            "Contribution",
            "Python value",
            "Difference",
        )
        for col, header in enumerate(headers):
            s.text(r, col, header, "header")
        r += 1
        first = r
        names = list(self.config.scenarios)
        # The loss balance rows sit under the Low and High rows: header, then one per scenario.
        balance_top = r + len(names) + 4
        for i, name in enumerate(names):
            row = frame[name]
            s.text(r, 0, name)
            s.formula(r, 1, f"={self.prob_cells[name]}", row["probability"], "pct")
            formula = self.per_share_formula(
                lambda field, year, name=name: self.option_ref(name, field, year),
                roic=self.has_roic,
                balance=lambda t, rr=balance_top + 1 + i: s.a1(rr, 1 + t),
            )
            if self.config.market.target_years:
                # A dated target: the value today grown at the cost of equity. The roll goes
                # inside the IF so an unsolved scenario still reads n/a.
                assert formula.endswith("/shares)"), formula[-40:]
                formula = formula[:-1] + "*(1+cost_of_equity)^target_years)"
            s.formula(r, 2, formula, row["value"], "usd")
            value = s.a1(r, 2)
            upside = f"=IF(ISNUMBER({value}),{value}/share_price-1,{_NA})"
            s.formula(r, 3, upside, row["upside"], "pct")
            s.formula(r, 4, f"={s.a1(r, 1)}*{value}", row["contribution"], "usd")
            s.number(r, 5, row["value"], "usd", "check")
            s.formula(r, 6, f"={value}-{s.a1(r, 5)}", 0.0, "usd", "check")
            r += 1
        last = r - 1

        def span(col: int) -> str:
            return f"{s.a1(first, col)}:{s.a1(last, col)}"

        # SUMPRODUCT reads "n/a" as 0 and MIN/MAX skip it, so every scenario must solve.
        solved = f"COUNT({span(2)})=ROWS({span(2)})"
        # The weights follow v.scenario_target: numbers, none negative, summing to 1.
        probs = span(1)
        weighted = (
            f'AND({solved},COUNT({probs})=ROWS({probs}),COUNTIF({probs},"<0")=0,'
            f"ABS(SUM({probs})-1)<=1E-6)"
        )
        total = sum(sc.probability for sc in self.config.scenarios.values())
        target_cell = s.a1(r, 2)
        s.text(r, 0, "Probability-weighted target", "bold")
        s.formula(r, 1, f"=SUM({probs})", total, "pct", "result")
        s.formula(
            r,
            2,
            f"=IF({weighted},SUMPRODUCT({probs},{span(2)}),{_NA})",
            target.target,
            "usd",
            "result",
        )
        s.formula(
            r,
            3,
            f"=IF(ISNUMBER({target_cell}),{target_cell}/share_price-1,{_NA})",
            target.upside,
            "pct",
            "result",
        )
        s.formula(r, 4, f"=IF({weighted},SUM({span(4)}),{_NA})", target.target, "usd", "result")
        s.number(r, 5, target.target, "usd", "check")
        s.formula(r, 6, f"={target_cell}-{s.a1(r, 5)}", 0.0, "usd", "check")
        self.define("target_price", s, r, 2, "Probability-weighted scenario target")
        ref = s.a1(r, 2, absolute=True, sheet=True)
        self.summary_refs["scenario_target"] = (ref, target.target)
        for label, func, cached in (("Low", "MIN", target.low), ("High", "MAX", target.high)):
            r += 1
            s.text(r, 0, label)
            s.formula(r, 2, f"=IF({solved},{func}({span(2)}),{_NA})", cached, "usd")
            s.number(r, 5, cached, "usd", "check")
            s.formula(r, 6, f"={s.a1(r, 2)}-{s.a1(r, 5)}", 0.0, "usd", "check")
        r += 2
        assert r == balance_top, (r, balance_top)
        return self.loss_balance_rows(s, r, names) + 1

    def loss_balance_rows(self, s: _Sheet, r: int, names: Sequence[str]) -> int:
        """Grouped rows of each scenario's loss balance per dollar of revenue, n_0 to n_N-1.

        n_0 = NOL / revenue and n_t = MAX(n_t-1 / (1 + g_t) - m_t, 0), the balance
        :meth:`per_share_formula` otherwise nests in one formula. Kept in cells, a fifteen-year
        scenario value fits Excel's formula limit. Returns the last row written.
        """
        grouped = {"level": 1, "hidden": True}
        s.ws.set_row(r, None, None, grouped)
        s.text(r, 0, "Loss balance per dollar of revenue, start of year (n)", "header")
        for t in range(self.n):
            s.text(r, 1 + t, f"Year {t + 1}", "header")
        for name in names:
            r += 1
            s.ws.set_row(r, None, None, grouped)
            s.text(r, 0, name)
            inputs = self.options[name]
            revenue = _input_value(inputs, "revenue", None)
            nol = _input_value(inputs, "nol", None)
            cached: float | None = nol / revenue if revenue else None
            prev = ""
            for t in range(self.n):
                if t == 0:
                    ref = partial(self.option_ref, name)
                    formula = f"={ref('nol', None)}/{ref('revenue', None)}"
                else:
                    g = self.option_ref(name, "revenue_growth", t)
                    m = self.option_ref(name, "ebit_margin", t)
                    formula = f"=MAX({prev}/(1+{g})-{m},0)"
                    if cached is not None:
                        growth = _input_value(inputs, "revenue_growth", t)
                        margin = _input_value(inputs, "ebit_margin", t)
                        cached = max(cached / (1 + growth) - margin, 0.0)
                s.formula(r, 1 + t, formula, cached, "pct")
                prev = s.a1(r, 1 + t)
        return r

    def _grid_compatible(self, field: str, other: str) -> bool:
        """False for a field the [dcf] inputs reject: the Python grid has no values.

        ``other`` is the grid's other axis: an exit multiple needs D&A, which that axis
        may supply.
        """
        if field in ("capex_pct_revenue", "nwc_pct_revenue"):
            return self.mode == "capex"
        if field == "sales_to_capital":
            return self.mode == "s2c"
        if field == "exit_ev_ebitda":
            return self.inputs.da_pct_revenue is not None or other == "da_pct_revenue"
        return True

    def _grid(self, s: _Sheet, r: int, grid: Grid, frame: pl.DataFrame) -> int:
        row_field, row_values = grid.rows
        col_field, col_values = grid.cols
        ncols = len(col_values)
        s.section(r, f"Sensitivity {grid.name}: FCFF Gordon value per share", ncols + 2)
        r += 1
        s.text(
            r,
            0,
            f"Rows vary {row_field}, columns {col_field} (axis values are inputs). Each cell is "
            "the whole model in one formula on the live inputs with the axis values in place; "
            "a per-year input takes the axis value every year.",
            "note",
        )
        hr = r + 1
        s.text(hr, 0, f"{row_field} (rows) by {col_field} (columns)", "header")
        s.text(hr, 1, "", "header")
        for j, value in enumerate(col_values):
            s.number(hr, 2 + j, value, _field_kind(col_field), "input")
        values = frame.get_column("per_share").to_list()
        ok = self._grid_compatible(row_field, col_field) and self._grid_compatible(
            col_field, row_field
        )
        roic = self.has_roic or "terminal_roic" in (row_field, col_field)
        for i, row_value in enumerate(row_values):
            rr = hr + 1 + i
            s.number(rr, 1, row_value, _field_kind(row_field), "input")
            axis_row = s.a1(rr, 1, absolute=True)
            for j in range(ncols):
                axis_col = s.a1(hr, 2 + j, absolute=True)

                def ref(field: str, year: int | None, a: str = axis_row, c: str = axis_col) -> str:
                    if field == row_field:
                        return a
                    if field == col_field:
                        return c
                    return _driver_name(field, year)

                tests = [t.format(a=axis_row) for t in _GRID_TESTS.get(row_field, ())]
                tests += [t.format(a=axis_col) for t in _GRID_TESTS.get(col_field, ())]
                formula = self.per_share_formula(ref, roic=roic, tests=tests) if ok else f"={_NA}"
                s.formula(rr, 2 + j, formula, _or_na(values[i * ncols + j]), "usd")
        status_row = hr + 1 + len(row_values)
        py_top = status_row + 2
        diff_top = py_top + len(row_values) + 1
        hidden = {"level": 1, "hidden": True}
        s.ws.set_row(py_top - 1, None, None, hidden)
        s.text(py_top - 1, 0, "Python grid of the [dcf] run (check)", "check")
        s.ws.set_row(diff_top - 1, None, None, hidden)
        s.text(diff_top - 1, 0, "Difference: workbook - Python, 1 where only one solves", "check")
        for i in range(len(row_values)):
            s.ws.set_row(py_top + i, None, None, hidden)
            s.ws.set_row(diff_top + i, None, None, hidden)
            for j in range(ncols):
                live, py_cell = s.a1(hr + 1 + i, 2 + j), s.a1(py_top + i, 2 + j)
                s.number(py_top + i, 2 + j, _or_na(values[i * ncols + j]), "usd", "check")
                s.formula(
                    diff_top + i,
                    2 + j,
                    f"=IF(ISNUMBER({live}),IF(ISNUMBER({py_cell}),{live}-{py_cell},1),"
                    f"IF(ISNUMBER({py_cell}),1,0))",
                    0.0,
                    "usd",
                    "check",
                )
        diffs = f"{s.a1(diff_top, 2)}:{s.a1(diff_top + len(row_values) - 1, 1 + ncols)}"
        s.text(
            status_row,
            0,
            "Check: the grid matches the Python grid in the grouped rows below (holds while the "
            "selector is dcf or a scenario without overrides)",
            "check",
        )
        s.formula(status_row, 1, _check_formula(diffs), "OK", "text", "check")
        return diff_top + len(row_values)

    def _peer_multiples_present(self) -> list[str]:
        if self.peers is None or self.peers.is_empty():
            return []
        return [m for m in v.PEER_MULTIPLES if m in self.peers.columns]

    def _peer_frame(self) -> pl.DataFrame:
        if self.result.peers is not None:
            return self.result.peers
        assert self.peers is not None
        m, market = self.config.multiples, self.config.market
        return v.peer_multiples(
            self.peers,
            ebitda=m.ebitda,
            revenue=m.revenue if m.revenue is not None else self.inputs.revenue,
            earnings=m.earnings,
            book_value=m.book_value,
            net_debt=market.net_debt,
            other_claims=market.other_claims,
            shares=market.shares,
        )

    def _peers(self, s: _Sheet, r: int, present: Sequence[str]) -> int:
        peers = self.peers
        assert peers is not None
        text_cols = [c for c in ("ticker", "sector", "theme") if c in peers.columns]
        s.section(r, "Peer multiples: same sector and lens, passing names (the screen)", 15)
        r += 1
        s.text(
            r,
            0,
            "The Used columns keep positive values only, as the Python model does; Q1 and Q3 "
            "are QUARTILE (inclusive, linear interpolation).",
            "note",
        )
        r += 1
        raw_col = {m: len(text_cols) + i for i, m in enumerate(present)}
        used_col = {m: len(text_cols) + len(present) + i for i, m in enumerate(present)}
        for col, name in enumerate(text_cols):
            s.text(r, col, name.capitalize(), "header")
        for m in present:
            s.text(r, raw_col[m], _PEER_LABELS[m], "header")
            s.text(r, used_col[m], f"Used {_PEER_LABELS[m]}", "header")
        r += 1
        first = r
        for row in peers.iter_rows(named=True):
            for col, name in enumerate(text_cols):
                s.text(r, col, row[name])
            for m in present:
                value = row[m]
                s.number(r, raw_col[m], value if _finite(value) else None, "mult", "input")
                raw = s.a1(r, raw_col[m])
                used = value if _finite(value) and value > 0 else ""
                formula = f'=IF(AND(ISNUMBER({raw}),{raw}>0),{raw},"")'
                s.formula(r, used_col[m], formula, used, "mult")
            r += 1
        last = r - 1
        r += 1
        headers = (
            "Multiple",
            "Metric",
            "Metric value",
            "Peers used",
            "Q1",
            "Median",
            "Q3",
            "Equity, Q1",
            "Equity, median",
            "Equity, Q3",
            "Per share, Q1",
            "Per share, median",
            "Per share, Q3",
            "Python, median",
            "Difference",
        )
        for col, header in enumerate(headers):
            s.text(r, col, header, "header")
        r += 1
        frame = {row["multiple"]: row for row in self._peer_frame().iter_rows(named=True)}
        for m in present:
            metric, enterprise = v.PEER_MULTIPLES[m]
            py = frame[m]
            top = s.a1(first, used_col[m], absolute=True)
            rng = f"{top}:{s.a1(last, used_col[m], absolute=True)}"
            value, count = s.a1(r, 2), s.a1(r, 3)
            s.text(r, 0, _PEER_LABELS[m])
            s.text(r, 1, metric)
            # A metric the file omits is a blank cell, which Excel reads as 0.
            named = _METRIC_NAMES[metric]
            s.formula(
                r,
                2,
                f"=IF(ISNUMBER({named}),{named},{_NA})",
                _or_na(py["metric_value"]),
                "money",
            )
            s.formula(r, 3, f"=COUNT({rng})", py["n_peers"], "int")
            stats = (
                (4, "peer_q1", f"QUARTILE({rng},1)"),
                (5, "peer_median", f"MEDIAN({rng})"),
                (6, "peer_q3", f"QUARTILE({rng},3)"),
            )
            for col, key, func in stats:
                s.formula(r, col, f"=IF({count}>0,{func},{_NA})", _or_na(py[key]), "mult")
            less = "-claims" if enterprise else ""
            for col, label in zip((7, 8, 9), ("low", "mid", "high"), strict=True):
                stat = s.a1(r, col - 3)
                # Excel ranks text above numbers, so "n/a">0 is TRUE without ISNUMBER.
                guard = f"AND(ISNUMBER({stat}),ISNUMBER({value}),{value}>0)"
                s.formula(
                    r,
                    col,
                    f"=IF({guard},{stat}*{value}{less},{_NA})",
                    _or_na(py[f"equity_value_{label}"]),
                    "money",
                )
                equity = s.a1(r, col)
                s.formula(
                    r,
                    col + 3,
                    f"=IF(ISNUMBER({equity}),{equity}/shares,{_NA})",
                    _or_na(py[f"per_share_{label}"]),
                    "usd",
                    "result" if label == "mid" else "formula",
                )
            if _finite(py["per_share_mid"]):
                s.number(r, 13, py["per_share_mid"], "usd", "check")
                s.formula(r, 14, f"={s.a1(r, 11)}-{s.a1(r, 13)}", 0.0, "usd", "check")
            ref = s.a1(r, 11, absolute=True, sheet=True)
            self.summary_refs[f"peer_{m}"] = (ref, py["per_share_mid"])
            r += 1
        return r

    def _residual_income(self, s: _Sheet, r: int) -> int:
        inputs = self.config.residual_income_inputs()
        res = self.result.residual_income
        proj = self.result.residual_income_projection
        assert inputs is not None and res is not None and proj is not None
        years = inputs.years
        py = {col: proj.get_column(col).to_list() for col in proj.columns}
        payout = _per_year(inputs.payout_ratio, years)
        s.section(r, "Residual income: clean surplus, persistence in the terminal", years + 2)
        r += 1
        s.text(
            r,
            0,
            "B_t = B_t-1 + E_t - D_t; RI_t = E_t - r x B_t-1; value = B0 + PV of RI + "
            "RI_T x omega / (1 + r - omega) x DF_T.",
            "note",
        )
        year_row = r + 1
        s.text(year_row, 0, "Year", "header")
        for t in range(0, years + 1):
            s.number(year_row, 1 + t, t, "year", "header")
        keys = ["begin", "roe", "earn", "payout", "div", "end", "charge", "ri", "df", "pv"]
        rows = {key: year_row + 1 + i for i, key in enumerate(keys)}

        def at(key: str, t: int) -> str:
            return s.a1(rows[key], 1 + t)

        roe_mode = inputs.roe is not None
        spec = {
            "begin": ("Beginning book value", "money", "beginning_book"),
            "roe": ("ROE on beginning book", "pct", "roe"),
            "earn": ("Earnings", "money", "earnings"),
            "payout": ("Payout ratio", "pct", None),
            "div": ("Dividends: payout x earnings (none in a loss year)", "money", "dividends"),
            "end": ("Ending book value", "money", "ending_book"),
            "charge": ("Equity charge: r x beginning book", "money", "equity_charge"),
            "ri": ("Residual income", "money", "residual_income"),
            "df": ("Discount factor: 1 / (1 + r)^t", "factor", "discount_factor"),
            "pv": ("PV of residual income", "money", "pv_residual_income"),
        }

        def formula(key: str, t: int) -> str:
            begin, earn = at("begin", t), at("earn", t)
            # Earnings take the ROE driver directly. The ROE row is earnings over beginning
            # book in both modes and reads "n/a" once that book is not positive (v._ratio).
            return {
                "begin": "=ri_book" if t == 1 else f"={at('end', t - 1)}",
                "roe": f"=IF({begin}>0,{earn}/{begin},{_NA})",
                "earn": f"={begin}*ri_roe_y{t}" if roe_mode else f"=ri_earnings_y{t}",
                "payout": f"=ri_payout_y{t}",
                "div": f"={at('payout', t)}*MAX({earn},0)",
                "end": f"={begin}+{earn}-{at('div', t)}",
                "charge": f"=ri_coe*{begin}",
                "ri": f"={earn}-{at('charge', t)}",
                "df": f"=1/(1+ri_coe)^{s.a1(year_row, 1 + t)}",
                "pv": f"={at('ri', t)}*{at('df', t)}",
            }[key]

        for key in keys:
            label, kind, column = spec[key]
            s.text(rows[key], 0, label)
            for t in range(1, years + 1):
                cached = payout[t - 1] if column is None else py[column][t - 1]
                s.formula(rows[key], 1 + t, formula(key, t), _or_na(cached), kind)
        r = rows["pv"] + 2
        last = 1 + years
        names = ["b0", "sum", "tri", "omega", "pvt", "value", "shares", "vps", "upside", "vtb"]
        names += ["mpb", "roe1", "g", "jpb"]
        b = {key: s.a1(r + 1 + i, 1) for i, key in enumerate(names)}
        roe1 = py["roe"][0]
        growth = None if roe1 is None else (1 - payout[0]) * roe1
        try:
            justified = (
                None if growth is None else v.justified_pb(roe1, inputs.cost_of_equity, growth)
            )
        except ValueError:
            justified = None
        market = self.config.market
        vps = res.value / market.shares
        omega = b["omega"]
        rows_spec: list[_Spec] = [
            ("py:b0", "Book value B0", "=ri_book", res.book_value, "money"),
            (
                "py:sum",
                "Sum of PV of residual income",
                f"=SUM({at('pv', 1)}:{s.a1(rows['pv'], last)})",
                res.pv_residual_income,
                "money",
            ),
            (
                "py:tri",
                "Residual income, year T",
                f"={s.a1(rows['ri'], last)}",
                res.terminal_residual_income,
                "money",
            ),
            ("omega", "Persistence factor omega", "=ri_persistence", inputs.persistence, "factor"),
            (
                "py:pvt",
                "PV of residual income after year T: RI_T x omega / (1 + r - omega) x DF_T",
                f"={b['tri']}*{omega}/(1+ri_coe-{omega})*{s.a1(rows['df'], last)}",
                res.pv_terminal,
                "money",
            ),
            ("py:value", "Equity value", f"={b['b0']}+{b['sum']}+{b['pvt']}", res.value, "money"),
            ("shares", "Diluted shares", "=shares", market.shares, "count"),
            ("py:vps", "Value per share", f"={b['value']}/{b['shares']}", vps, "usd"),
            (
                "py:upside",
                "Upside to price",
                f"={b['vps']}/share_price-1",
                vps / market.price - 1,
                "pct",
            ),
            ("py:vtb", "Value to book", f"={b['value']}/{b['b0']}", res.value_to_book, "mult"),
            (
                "mpb",
                "Market price to book",
                "=market_cap/ri_book",
                market.price * market.shares / inputs.book_value,
                "mult",
            ),
            ("py:roe1", "ROE, year 1", f"={at('roe', 1)}", roe1, "pct"),
            (
                "py:g",
                "Sustainable growth g = (1 - payout, year 1) x ROE, year 1",
                f"=(1-{at('payout', 1)})*{b['roe1']}",
                growth,
                "pct",
            ),
            (
                "py:jpb",
                JUSTIFIED_PB_LABEL,
                f"=IF({b['g']}<ri_coe,({b['roe1']}-{b['g']})/(ri_coe-{b['g']}),{_NA})",
                justified,
                "mult",
            ),
        ]
        r, at_rows = self.value_block(s, r, rows_spec)
        ref = s.a1(at_rows["vps"], 1, absolute=True, sheet=True)
        self.summary_refs["residual_income"] = (ref, vps)
        return r

    def _ddm(self, s: _Sheet, r: int) -> int:
        inputs = self.config.ddm_inputs()
        res = self.result.ddm
        assert inputs is not None and res is not None
        s.section(r, f"Dividend discount model ({inputs.model}), dollars per share", 4)
        r += 1
        spec: list[_Spec]
        if inputs.model == "two_stage":
            proj = self.result.ddm_projection
            assert proj is not None
            n = inputs.high_years
            py = {col: proj.get_column(col).to_list() for col in proj.columns}
            year_row = r
            s.text(year_row, 0, "Year", "header")
            for t in range(0, n + 1):
                s.number(year_row, 1 + t, t, "year", "header")
            keys = ["growth", "div", "df", "pv"]
            rows = {key: year_row + 1 + i for i, key in enumerate(keys)}
            labels = {
                "growth": ("First-stage growth", "pct", "growth"),
                "div": ("Dividend per share", "usd", "dividend"),
                "df": ("Discount factor: 1 / (1 + r)^t", "factor", "discount_factor"),
                "pv": ("PV of dividend", "usd", "pv_dividend"),
            }
            s.formula(rows["div"], 1, "=ddm_d0", inputs.last_dividend, "usd")
            for key, (label, kind, column) in labels.items():
                s.text(rows[key], 0, label)
                for t in range(1, n + 1):
                    div, df = s.a1(rows["div"], 1 + t), s.a1(rows["df"], 1 + t)
                    formula = {
                        "growth": "=ddm_gs",
                        "div": f"={s.a1(rows['div'], t)}*(1+{s.a1(rows['growth'], 1 + t)})",
                        "df": f"=1/(1+ddm_r)^{s.a1(year_row, 1 + t)}",
                        "pv": f"={div}*{df}",
                    }[key]
                    s.formula(rows[key], 1 + t, formula, py[column][t - 1], kind)
            r = rows["pv"] + 2
            b = {k: s.a1(r + 1 + i, 1) for i, k in enumerate(["sum", "tv", "pvtv", "value"])}
            last_div, last_year = s.a1(rows["div"], 1 + n), s.a1(year_row, 1 + n)
            spec = [
                (
                    "py:sum",
                    "PV of first-stage dividends",
                    f"=SUM({s.a1(rows['pv'], 2)}:{s.a1(rows['pv'], 1 + n)})",
                    res.pv_dividends,
                    "usd",
                ),
                (
                    "py:tv",
                    "Terminal value at year n: D_n x (1 + g) / (r - g)",
                    f"=IF(ddm_r>ddm_g,{last_div}*(1+ddm_g)/(ddm_r-ddm_g),NA())",
                    res.terminal_value,
                    "usd",
                ),
                (
                    "py:pvtv",
                    "PV of terminal value",
                    f"={b['tv']}/(1+ddm_r)^{last_year}",
                    res.pv_terminal,
                    "usd",
                ),
                ("py:value", "Value per share", f"={b['sum']}+{b['pvtv']}", res.value, "usd"),
            ]
        elif inputs.model == "h_model":
            b = {k: s.a1(r + 1 + i, 1) for i, k in enumerate(["stable", "premium", "value"])}
            spec = [
                (
                    "py:stable",
                    "Stable-growth value: D0 x (1 + g_L) / (r - g_L)",
                    "=IF(ddm_r>ddm_g,ddm_d0*(1+ddm_g)/(ddm_r-ddm_g),NA())",
                    res.terminal_value,
                    "usd",
                ),
                (
                    "py:premium",
                    "Growth premium: D0 x (n / 2) x (g_S - g_L) / (r - g_L)",
                    "=IF(ddm_r>ddm_g,ddm_d0*(ddm_n/2)*(ddm_gs-ddm_g)/(ddm_r-ddm_g),NA())",
                    res.growth_premium,
                    "usd",
                ),
                ("py:value", "Value per share", f"={b['stable']}+{b['premium']}", res.value, "usd"),
            ]
        else:
            b = {k: s.a1(r + 1 + i, 1) for i, k in enumerate(["d1", "value"])}
            spec = [
                (
                    "d1",
                    "Next dividend D1 = D0 x (1 + g)",
                    "=ddm_d0*(1+ddm_g)",
                    inputs.last_dividend * (1 + inputs.terminal_growth),
                    "usd",
                ),
                (
                    "py:value",
                    "Value per share: D1 / (r - g)",
                    f"=IF(ddm_r>ddm_g,{b['d1']}/(ddm_r-ddm_g),NA())",
                    res.value,
                    "usd",
                ),
            ]
        upside = res.value / self.config.market.price - 1
        spec.append(("py:upside", "Upside to price", f"={b['value']}/share_price-1", upside, "pct"))
        r, at = self.value_block(s, r, spec)
        self.summary_refs["ddm"] = (s.a1(at["value"], 1, absolute=True, sheet=True), res.value)
        return r

    # -------------------------------------------------------------- Sources

    def _history_source(self) -> str:
        if self.history is None:
            return "not available; the Historical sheet shows the screen row"
        years = self.history.get_column("fiscal_year")
        cik = (self.historical or {}).get("cik")
        present = set(self.history.get_column("source").drop_nulls().to_list())
        names = [
            name
            for source, name in (
                (hist.SOURCE_XBRL, "XBRL frames"),
                (hist.SOURCE_FSDS, "Financial Statement Data Sets"),
            )
            if source in present
        ]
        return (
            "SEC "
            + " and ".join(names)
            + (f", CIK {cik}" if cik else "")
            + f", FY{years.min()} to FY{years.max()}"
        )

    def sources(self) -> None:
        s = _Sheet(self, SOURCES, {0: 50, 1: 44, 2: 100})
        c = self.config.company
        s.text(0, 0, "Sources, run details and names", "title")
        r = 2
        s.section(r, "Run", 3)
        r += 1
        for label, value in (
            ("Ticker", c.ticker),
            ("Company", c.name),
            ("Lens", c.lens),
            ("Screen run date", c.as_of or "not set"),
            ("Price date", self.config.market.price_date or "not set"),
            ("Price source", c.price_source),
            ("Valuation file", f"workspace/valuation/{c.ticker}.toml"),
            ("Library", f"markets_workbench {_version()}"),
            ("Workbook built", date.today().isoformat()),
            ("Scenario selected when built", self.selected),
            ("Statement history", self._history_source()),
        ):
            s.text(r, 0, label)
            s.text(r, 1, value)
            r += 1
        r += 1
        s.section(r, "Sheet map", 3)
        r += 1
        for name, text in (
            (ASSUMPTIONS, "Every input with its defined name and source; the scenario selector"),
            (
                HISTORICAL,
                "EDGAR statement history by fiscal year with each line's XBRL tag and source; "
                "ratios as formulas"
                if self.history is not None
                else "The screen row the file was seeded from; the seed ratios as formulas",
            ),
            (PROJECTED, "FCFF projection, terminal values, bridge to equity and per share; checks"),
            (ANALYSIS, "Values by model, scenario target, sensitivity grids, peers, RI, DDM"),
            (SOURCES, "Run details, comments in the file, defined names"),
        ):
            s.text(r, 0, name)
            s.text(r, 1, text)
            r += 1
        s.text(
            r,
            0,
            "Blue on yellow: inputs. Black: formulas. Gray italic: the Python run, for checks. "
            "LBO and Beneish results stay in the CSV run (just valuation).",
            "note",
        )
        r += 2
        if self.comments.notes:
            s.section(r, "Notes at the top of the file", 3)
            r += 1
            for note in self.comments.notes:
                s.text(r, 0, note)
                r += 1
            r += 1
        s.section(r, "Comments in the valuation file", 3)
        r += 1
        for col, header in enumerate(("Key", "Value in the file", "Comment")):
            s.text(r, col, header, "header")
        r += 1
        if not self.comments.entries:
            s.text(r, 0, "No file text was given, so there are no comments to list.", "note")
            r += 1
        for entry in self.comments.entries:
            s.text(r, 0, entry.key if entry.active else f"{entry.key} (commented out)")
            s.text(r, 1, entry.value)
            s.text(r, 2, entry.comment)
            r += 1
        r += 1
        if self.history is not None:
            s.section(r, "XBRL tags on the Historical sheet", 3)
            r += 1
            for col, header in enumerate(
                ("Item", "XBRL tag (a + b: the sum of two tags)", "Fiscal years (source)")
            ):
                s.text(r, col, header, "header")
            r += 1
            for item in hist.tags_used(self.history).iter_rows(named=True):
                years = ", ".join(f"FY{year}" for year in item["fiscal_years"])
                s.text(r, 0, item["label"])
                s.text(r, 1, item["tag"])
                s.text(r, 2, f"{years} ({item['source']})")
                r += 1
            r += 1
        s.section(r, "Defined names", 3)
        r += 1
        for col, header in enumerate(("Name", "Cell", "Meaning")):
            s.text(r, col, header, "header")
        r += 1
        for name, ref, label in self.names:
            s.text(r, 0, name)
            s.text(r, 1, ref)
            s.text(r, 2, label)
            r += 1


def _history_formula(
    key: str, cells: Mapping[str, Mapping[int, str]], year: int, prior: int | None
) -> str | None:
    """The Historical sheet formula for ratio ``key`` in ``year``; None without its inputs.

    ``cells`` maps item -> fiscal year -> A1 cell; ``prior`` is the year before when it
    is a column of the sheet. Nested IFs keep a value typed over a cell from erroring.
    """
    inputs, test, value = _HISTORY_FORMULAS[key]
    refs = []
    for item, previous in inputs:
        at = prior if previous else year
        ref = cells.get(item, {}).get(at) if at is not None else None
        if ref is None:
            return None
        refs.append(ref)
    body = value.format(*refs)
    if test is not None:
        body = f"IF({test.format(*refs)},{body},{_NA})"
    numbers = ",".join(f"ISNUMBER({ref})" for ref in refs)
    return f"=IF(AND({numbers}),{body},{_NA})"


def _seed_ratios(
    row: Mapping[str, Any], cell: Mapping[str, str]
) -> list[tuple[str, str, float | None, str]]:
    """(label, formula, Python value, kind) for the seed ratios on the Historical sheet."""

    def num(column: str) -> float | None:
        value = row.get(column)
        return float(value) if _finite(value) else None

    interest, debt, mcap = num("interest_expense_fy"), num("total_debt"), num("market_cap")
    capex, da, rev = num("capex_fy"), num("da_fy"), num("revenue_fy")
    cash, beta = num("net_cash"), num("beta")
    i, d, m = cell["interest_expense_fy"], cell["total_debt"], cell["market_cap"]
    c, a, rv = cell["capex_fy"], cell["da_fy"], cell["revenue_fy"]
    nc, bt = cell["net_cash"], cell["beta"]
    has_rev = rev is not None and rev > 0
    return [
        (
            "Net debt: -net_cash",
            f"=IF(ISNUMBER({nc}),-{nc},{_NA})",
            None if cash is None else -cash,
            "money",
        ),
        (
            "Pretax cost of debt: interest_expense_fy / total_debt (the file clips to 2% to 12%)",
            f"=IF(AND(ISNUMBER({i}),ISNUMBER({d}),{i}>0,{d}>0),{i}/{d},{_NA})",
            interest / debt if interest and debt and interest > 0 and debt > 0 else None,
            "pct",
        ),
        (
            "Debt weight: total_debt / (total_debt + market_cap)",
            f"=IF(AND(ISNUMBER({d}),ISNUMBER({m}),{d}>=0,{m}>0),{d}/({d}+{m}),{_NA})",
            debt / (debt + mcap)
            if debt is not None and mcap is not None and debt >= 0 and mcap > 0
            else None,
            "pct",
        ),
        (
            "Capex / revenue: |capex_fy| / revenue_fy",
            f"=IF(AND(ISNUMBER({c}),ISNUMBER({rv}),{rv}>0),ABS({c})/{rv},{_NA})",
            abs(capex) / rev if capex is not None and rev is not None and has_rev else None,
            "pct",
        ),
        (
            "D&A / revenue: da_fy / revenue_fy",
            f"=IF(AND(ISNUMBER({a}),ISNUMBER({rv}),{rv}>0),{a}/{rv},{_NA})",
            da / rev if da is not None and rev is not None and has_rev else None,
            "pct",
        ),
        (
            f"Blume-adjusted beta: {BLUME_RAW_WEIGHT} x beta + {BLUME_MARKET_WEIGHT}",
            f"=IF(ISNUMBER({bt}),{BLUME_RAW_WEIGHT}*{bt}+{BLUME_MARKET_WEIGHT},{_NA})",
            None if beta is None else BLUME_RAW_WEIGHT * beta + BLUME_MARKET_WEIGHT,
            "beta",
        ),
    ]


# ------------------------------------------------------------------ entry point


def build_valuation_workbook(
    config: ValuationConfig,
    result: ValuationRun,
    *,
    peers: pl.DataFrame | None,
    path: Path,
    historical: Mapping[str, Any] | None = None,
    source_text: str | None = None,
    history: pl.DataFrame | None = None,
) -> Path:
    """Write the formula-driven valuation workbook for ``config`` and its run to ``path``.

    Args:
        config: The loaded valuation file.
        result: :func:`~markets_workbench.equity.valuation_config.run` of ``config`` with
            ``peers``; its values are cached in every formula and fill the check rows.
        peers: The peer frame the run used (``valuation_config.peers_for``), written as a
            table under the peer statistics; None skips the peers.
        path: The .xlsx to write; parent folders are created.
        historical: The screen row the file was seeded from: the Historical sheet when
            there is no ``history``, and the CIK the sheet names.
        source_text: The valuation file's text, read for the comment beside each value.
        history: :func:`~markets_workbench.equity.history.statement_history` for the
            company, for the Historical sheet; None or an empty frame keeps the screen
            row there, with a note that the history was not available.

    Returns:
        ``path``. Raises ValueError when a scenario changes the explicit horizon (the
        workbook has one set of year columns) or is named ``dcf``, or when a formula
        passes Excel's limit of :data:`FORMULA_LIMIT` characters. Where that happens
        depends on the file: a scenario value reads its loss balance from helper cells
        (:meth:`_Builder.loss_balance_rows`) and grows with the horizon, while a sensitivity
        grid cell nests the balance and grows with its square; the test file builds through
        17 explicit years. The workbook is built in a temporary file beside ``path`` and
        moved onto it only after a clean close, so an error leaves an earlier export as
        it was.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    comments = read_comments(source_text) if source_text else FileComments()
    # A name, not mkstemp's file, so the export keeps the default permissions.
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        builder = _Builder(config, result, peers, historical, comments, temp, history)
        wb = builder.wb
        try:
            wb.set_properties(
                {
                    "title": f"{config.company.name} ({config.company.ticker}) valuation model",
                    "subject": "Formula-driven FCFF, residual income, DDM, peers and scenarios",
                    "comments": "Built by markets_workbench.equity.excel_model; no external links",
                }
            )
            wb.set_calc_mode("auto")
            wb.calc_on_load = True
            builder.assumptions()
            builder.historical_sheet()
            builder.projected()
            builder.analysis()
            builder.sources()
            builder.a.ws.activate()
        finally:
            wb.close()
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
