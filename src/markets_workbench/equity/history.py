"""EDGAR statement history for one company by fiscal year, with the XBRL tag of each value.

The screen's frames stage writes every filer's XBRL facts for the tags
:mod:`markets_workbench.screen.frames` requests to ``.data/equity/frames_long.parquet``
(:data:`sec_edgar.FRAME_SCHEMA`: one row per CIK, taxonomy, tag, unit and period), and
:mod:`markets_workbench.screen.fsds` adds the Financial Statement Data Sets fills under the
standard tag with taxonomy ``fsds``. :func:`statement_history` reads one CIK's fiscal
years from that frame:

- Periods ending after ``as_of`` (the screen run date the valuation file was seeded
  from) are dropped first, as ``screen.frames`` drops them, because the frames stage
  writes its observations without that cutoff and the file can be refreshed later.
  Like the screen, the cutoff is by period end: the frames carry no filing date.
- Fiscal years are the annual (340 to 380 day) revenue periods, net income when revenue
  is not filed, as in ``screen.frames``; ends within 20 days of each other are one year.
- A flow is the annual duration ending within 20 days of the fiscal year end; a balance
  is the instant within 20 days of it.
- An item's aliases are coalesced year by year, the alias with the freshest data first
  and declaration order breaking ties (``screen.frames._pick_duration_alias``), so a
  filer that moves between tags keeps an unbroken history and the tag column says which
  alias supplied each year.
- Total debt is the combined tag, else long-term debt noncurrent plus the current portion
  when filed (``screen.frames._debt_near``); with neither it is null, not zero.

:func:`history_ratios` derives the ratios the Excel model's Historical sheet shows as
formulas, each a Polars expression in :data:`RATIO_EXPRS`. Everything is pure except
:func:`load_frames`, which reads the parquet file.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from markets_workbench.screen import frames as fr

#: The frames stage's output under ``.data/equity/``.
FRAMES_FILENAME = "frames_long.parquet"
#: Source labels: the XBRL frames API, or the Financial Statement Data Sets fill.
SOURCE_XBRL = "xbrl"
SOURCE_FSDS = "fsds"

_ANNUAL_DAYS = (340, 380)
#: A value belongs to a fiscal year when its period ends within this many days of the
#: year's end (``screen.frames._ANNUAL_TOLERANCE``).
_TOLERANCE_DAYS = 20
#: A 52/53-week year can end in the first days of January; it is labeled with the
#: calendar year before.
_YEAR_LABEL_SHIFT = timedelta(days=7)
#: Items whose annual periods define the fiscal years, the first one filed.
ANCHOR_ITEMS = ("revenue", "net_income")


@dataclass(frozen=True)
class HistoryItem:
    """One statement line: its aliases in precedence order and how it is measured.

    ``instant`` marks a balance (an instant at the fiscal year end) rather than a flow
    (the fiscal-year duration). ``components`` apply when no alias has the year: the sum
    of the components filed for it, so one filed alone also counts (total debt).
    """

    key: str
    label: str
    group: str
    tags: tuple[str, ...]
    instant: bool = False
    unit: str = "USD"
    components: tuple[tuple[str, ...], ...] = ()


#: The Historical sheet's items, in sheet order. Aliases are the ``screen.frames`` lists,
#: the only tags the frames file holds.
HISTORY_ITEMS: tuple[HistoryItem, ...] = (
    HistoryItem("revenue", "Revenue", "Income statement", tuple(fr.REVENUE_TAGS)),
    HistoryItem(
        "operating_income",
        "Operating income (EBIT)",
        "Income statement",
        tuple(fr.OPERATING_INCOME_TAGS),
    ),
    HistoryItem(
        "net_income",
        "Net income attributable to the parent",
        "Income statement",
        tuple(fr.NET_INCOME_TAGS),
    ),
    HistoryItem("da", "Depreciation and amortization", "Cash flow", tuple(fr.DA_TAGS)),
    HistoryItem("capex", "Capital expenditure", "Cash flow", tuple(fr.CAPEX_TAGS)),
    HistoryItem("ocf", "Operating cash flow", "Cash flow", tuple(fr.OCF_TAGS)),
    HistoryItem(
        "cash", "Cash and cash equivalents", "Balance sheet", tuple(fr.CASH_TAGS), instant=True
    ),
    HistoryItem(
        "total_debt",
        "Total debt",
        "Balance sheet",
        tuple(fr.DEBT_COMBINED_TAGS),
        instant=True,
        components=(tuple(fr.DEBT_NONCURRENT_TAGS), tuple(fr.DEBT_CURRENT_TAGS)),
    ),
    HistoryItem(
        "equity", "Shareholders' equity", "Balance sheet", tuple(fr.EQUITY_TAGS), instant=True
    ),
    HistoryItem(
        "shares",
        "Diluted shares, weighted average",
        "Shares",
        tuple(fr.DILUTED_SHARES_TAGS),
        unit="shares",
    ),
)

HISTORY_SCHEMA: dict[str, pl.DataType] = {
    "item": pl.Utf8,
    "label": pl.Utf8,
    "fiscal_year": pl.Int32,
    "period_end": pl.Date,
    "value": pl.Float64,
    "tag": pl.Utf8,
    "taxonomy": pl.Utf8,
    "source": pl.Utf8,
}


# ------------------------------------------------------------------ ratios


def _prior(column: str) -> pl.Expr:
    """The previous fiscal year's value; null unless that row is the year before."""
    return pl.when(pl.col("fiscal_year").diff() == 1).then(pl.col(column).shift(1))


def _per_revenue(column: str) -> pl.Expr:
    return pl.when(pl.col("revenue") > 0).then(pl.col(column) / pl.col("revenue"))


_AVERAGE_EQUITY = (pl.col("equity") + _prior("equity")) / 2

#: Ratio -> expression on a frame with one row per fiscal year (sorted by year) and one
#: column per item. A null or non-positive denominator gives null.
RATIO_EXPRS: dict[str, pl.Expr] = {
    "revenue_growth": pl.when(_prior("revenue") > 0).then(pl.col("revenue") / _prior("revenue") - 1),
    "ebit_margin": _per_revenue("operating_income"),
    "da_pct_revenue": _per_revenue("da"),
    "capex_pct_revenue": _per_revenue("capex"),
    "fcf": pl.col("ocf") - pl.col("capex"),
    "net_debt": pl.col("total_debt") - pl.col("cash"),
    "roe_avg_equity": pl.when(_AVERAGE_EQUITY > 0).then(pl.col("net_income") / _AVERAGE_EQUITY),
}
#: Ratio -> (label, number kind for the workbook), in sheet order.
RATIO_LABELS: dict[str, tuple[str, str]] = {
    "revenue_growth": ("Revenue growth", "pct"),
    "ebit_margin": ("EBIT margin: operating income / revenue", "pct"),
    "da_pct_revenue": ("D&A / revenue", "pct"),
    "capex_pct_revenue": ("Capex / revenue", "pct"),
    "fcf": ("Free cash flow: operating cash flow - capex", "money"),
    "net_debt": ("Net debt: total debt - cash", "money"),
    "roe_avg_equity": ("ROE: net income / average of opening and closing equity", "pct"),
}
RATIO_SCHEMA: dict[str, pl.DataType] = {
    "fiscal_year": pl.Int32,
    "period_end": pl.Date,
    **{key: pl.Float64 for key in RATIO_EXPRS},
}


# ------------------------------------------------------------------ history


def load_frames(data_dir: Path | str) -> pl.DataFrame | None:
    """``data_dir / frames_long.parquet`` (the frames stage's output), or None if absent."""
    path = Path(data_dir) / FRAMES_FILENAME
    if not path.exists():
        return None
    return pl.read_parquet(path)


def _cik(cik: str | int) -> str:
    return f"{int(cik):010d}"


def _alias_table(items: Sequence[HistoryItem]) -> pl.DataFrame:
    """One row per (pick, tag): an item's own aliases, and each component's as ``key#n``."""
    rows = []
    for item in items:
        picks = [(item.key, item.tags)]
        picks += [(f"{item.key}#{n}", tags) for n, tags in enumerate(item.components)]
        for pick, tags in picks:
            for rank, tag in enumerate(tags):
                rows.append((pick, tag, item.unit, item.instant, rank))
    return pl.DataFrame(
        rows,
        schema={
            "pick": pl.Utf8,
            "tag": pl.Utf8,
            "unit": pl.Utf8,
            "instant": pl.Boolean,
            "rank": pl.Int32,
        },
        orient="row",
    )


def _fiscal_year_ends(ends: list[date], years: int) -> pl.DataFrame:
    """The last ``years`` fiscal years: [fiscal_year, period_end], oldest first."""
    kept: list[date] = []
    for end in sorted(set(ends), reverse=True):
        if all(abs((other - end).days) > _TOLERANCE_DAYS for other in kept):
            kept.append(end)
    return (
        pl.DataFrame({"period_end": kept}, schema={"period_end": pl.Date})
        .with_columns(
            (pl.col("period_end") - _YEAR_LABEL_SHIFT).dt.year().cast(pl.Int32).alias("fiscal_year")
        )
        .sort("period_end", descending=True)
        .unique("fiscal_year", keep="first", maintain_order=True)
        .head(years)
        .sort("fiscal_year")
        .select("fiscal_year", "period_end")
    )


def statement_history(
    frames: pl.DataFrame,
    cik: str | int,
    *,
    items: Sequence[HistoryItem] = HISTORY_ITEMS,
    years: int = 5,
    as_of: date | None = None,
) -> pl.DataFrame:
    """One CIK's fiscal-year statement values with the XBRL tag behind each (pure).

    Args:
        frames: A :data:`sec_edgar.FRAME_SCHEMA` long frame (the frames file).
        cik: The company's CIK, padded or not.
        items: The lines to read, in output order.
        years: The most recent fiscal years to keep.
        as_of: Ignore periods ending after this date, before the fiscal years and the
            freshest alias are chosen; None keeps every period.

    Returns:
        :data:`HISTORY_SCHEMA` rows, one per item and fiscal year (oldest first within an
        item), so a missing value is a row with null value, tag, taxonomy and source.
        ``source`` is ``fsds`` for a Financial Statement Data Sets fill, else ``xbrl``.
        Empty when the CIK has no annual revenue or net income period.
    """
    empty = pl.DataFrame(schema=HISTORY_SCHEMA)
    company = frames.filter(pl.col("cik") == _cik(cik))
    if as_of is not None:
        company = company.filter(pl.col("end") <= as_of)
    obs = (
        company.join(_alias_table(items), on=["tag", "unit"], how="inner")
        .filter(pl.col("start").is_null() == pl.col("instant"))
        .with_columns(pl.col("end").max().over("pick", "tag").alias("latest"))
        .filter(
            pl.col("instant")
            | (pl.col("end") - pl.col("start")).dt.total_days().is_between(*_ANNUAL_DAYS)
        )
    )
    anchor = next((key for key in ANCHOR_ITEMS if (obs.get_column("pick") == key).any()), None)
    if anchor is None:
        return empty
    fy = _fiscal_year_ends(obs.filter(pl.col("pick") == anchor).get_column("end").to_list(), years)
    picked = (
        fy.join(obs, how="cross")
        .with_columns((pl.col("end") - pl.col("period_end")).dt.total_days().abs().alias("gap"))
        .filter(pl.col("gap") <= _TOLERANCE_DAYS)
        .sort(
            ["pick", "fiscal_year", "latest", "rank", "gap"],
            descending=[False, False, True, False, False],
        )
        .group_by("pick", "fiscal_year", maintain_order=True)
        .first()
        .select("pick", "fiscal_year", pl.col("val").alias("value"), "tag", "taxonomy")
    )
    order = pl.DataFrame(
        {
            "item": [item.key for item in items],
            "label": [item.label for item in items],
            "_order": list(range(len(items))),
        },
        schema={"item": pl.Utf8, "label": pl.Utf8, "_order": pl.Int32},
    )
    grid = order.join(fy, how="cross").join(
        picked.rename({"pick": "item"}), on=["item", "fiscal_year"], how="left"
    )
    for item in items:
        if item.components:
            grid = _fill_components(grid, picked, item)
    taxonomy = pl.col("taxonomy")
    return (
        grid.with_columns(
            pl.when(pl.col("value").is_null())
            .then(None)
            .when(taxonomy.str.contains(SOURCE_FSDS, literal=True))
            .then(pl.lit(SOURCE_FSDS))
            .otherwise(pl.lit(SOURCE_XBRL))
            .alias("source")
        )
        .sort("_order", "fiscal_year")
        .select(list(HISTORY_SCHEMA))
        .cast(HISTORY_SCHEMA)
    )


def _fill_components(grid: pl.DataFrame, picked: pl.DataFrame, item: HistoryItem) -> pl.DataFrame:
    """Fill ``item``'s null years with the sum of whichever of its components were filed.

    For total debt that is the noncurrent and current portions together, or the one filed
    alone, as the screen counts it (``screen.frames._debt_near``).
    """
    parts = [
        picked.filter(pl.col("pick") == f"{item.key}#{n}")
        .drop("pick")
        .rename({"value": f"v{n}", "tag": f"t{n}", "taxonomy": f"x{n}"})
        for n in range(len(item.components))
    ]
    combined = parts[0]
    for part in parts[1:]:
        combined = combined.join(part, on="fiscal_year", how="full", coalesce=True)
    every = range(len(parts))
    filed = pl.any_horizontal([pl.col(f"v{n}").is_not_null() for n in every])
    value = pl.when(filed).then(pl.sum_horizontal([pl.col(f"v{n}").fill_null(0.0) for n in every]))
    tag = pl.concat_str([pl.col(f"t{n}") for n in every], separator=" + ", ignore_nulls=True)
    taxonomies = (
        pl.concat_list([f"x{n}" for n in every]).list.drop_nulls().list.unique(maintain_order=True)
    )
    combined = combined.select(
        "fiscal_year",
        pl.lit(item.key).alias("item"),
        value.alias("_value"),
        tag.alias("_tag"),
        taxonomies.list.join(" + ").alias("_taxonomy"),
    )
    use = (pl.col("item") == item.key) & pl.col("value").is_null() & pl.col("_value").is_not_null()
    return (
        grid.join(combined, on=["item", "fiscal_year"], how="left")
        .with_columns(
            pl.when(use).then(pl.col("_value")).otherwise(pl.col("value")).alias("value"),
            pl.when(use).then(pl.col("_tag")).otherwise(pl.col("tag")).alias("tag"),
            pl.when(use).then(pl.col("_taxonomy")).otherwise(pl.col("taxonomy")).alias("taxonomy"),
        )
        .drop("_value", "_tag", "_taxonomy")
    )


def history_ratios(history: pl.DataFrame) -> pl.DataFrame:
    """:data:`RATIO_EXPRS` by fiscal year from :func:`statement_history` output (pure).

    Returns :data:`RATIO_SCHEMA`, oldest year first. Growth and ROE need the year before;
    for the first year, or after a gap in the years, they are null. An item the history
    lacks is treated as null.
    """
    if history.is_empty():
        return pl.DataFrame(schema=RATIO_SCHEMA)
    wide = history.pivot(
        on="item", index=["fiscal_year", "period_end"], values="value", aggregate_function="first"
    )
    needed = {name for expr in RATIO_EXPRS.values() for name in expr.meta.root_names()}
    missing = [pl.lit(None, pl.Float64).alias(c) for c in sorted(needed - set(wide.columns))]
    return (
        wide.with_columns(missing)
        .sort("fiscal_year")
        .select("fiscal_year", "period_end", *[e.alias(k) for k, e in RATIO_EXPRS.items()])
        .cast(RATIO_SCHEMA)
    )


def tags_used(history: pl.DataFrame) -> pl.DataFrame:
    """[item, label, tag, source, fiscal_years]: each tag an item drew on and its years."""
    return (
        history.filter(pl.col("value").is_not_null())
        .group_by("item", "label", "tag", "source", maintain_order=True)
        .agg(pl.col("fiscal_year").sort().alias("fiscal_years"))
    )
