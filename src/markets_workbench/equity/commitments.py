"""Contractual commitments by year: a filing's schedule set beside a model's revenue (pure).

A prospectus discloses purchase and lease commitments as dollars by calendar year, most
of them off the balance sheet. ``<TICKER>_commitments.csv`` under
``workspace/research`` holds that schedule as typed from the filing, one
row per disclosed amount: a year of a bucket, a named agreement or what remains of a
bucket after its named agreements. This module validates the file (:func:`load`),
spreads each row over its years and lines them up with the model's years
(:func:`schedule`), and sets the committed dollars beside the compute a revenue path
would need (:func:`overlay`).

Conventions:

- Money in the CSV is in millions of dollars as filed; everything returned is in dollars.
- A row is spread evenly over the calendar years ``year_start`` to ``year_end``. To give
  a bucket another shape, split it into more rows.
- Model year t is calendar year ``base_year`` + t. Amounts that fall in ``base_year`` or
  earlier are a stub: reported, never placed in year 1, because the revenue of those
  months is outside the projection too.
- ``flow`` separates payments that are an operating cost when the capacity is used
  (purchase commitments, operating leases) from those that finance an asset (finance
  leases). Only operating rows enter the comparison with compute need.
- ``certainty`` is ``firm`` for a fixed, non-cancellable minimum and ``conditional`` for
  an amount the filing says is subject to termination rights or unmet conditions.
- ``timing`` says where a row's years come from: ``filed`` when the filing gives the
  amount by year, ``window`` when the filing gives the agreement's start and end and the
  amount is spread evenly inside them, and ``assumed`` when the years are a stated
  reading of its description (a commencement window and an average term, say).

The overlay itself changes no valuation. It shows where committed spend exceeds what the
revenue path uses. To put the shortfall inside the value, give
:class:`markets_workbench.equity.implied.DcfInputs` the compute ratio and the schedule's
``firm`` and ``conditional`` tuples (``implied_report.load_config`` does so for a
``[commitments]`` table unless it sets ``in_value = false``); :func:`overlay` then reads
the same split the valuation uses.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench.equity import implied as im
from markets_workbench.equity.research_csv import read_rows

CATEGORIES: tuple[str, ...] = (
    "purchase_commitment",
    "operating_lease",
    "finance_lease",
    "lease_not_commenced",
    "post_period_commitment",
    "short_term_commitment",
)
FLOWS: tuple[str, ...] = ("operating", "capital")
CERTAINTIES: tuple[str, ...] = ("firm", "conditional")
TIMINGS: tuple[str, ...] = ("filed", "window", "assumed")

#: ``<TICKER>_commitments.csv`` columns, in file order, and their types after loading.
COMMITMENTS_SCHEMA: dict[str, Any] = {
    "year_start": pl.Int64,
    "year_end": pl.Int64,
    "category": pl.String,
    "flow": pl.String,
    "certainty": pl.String,
    "timing": pl.String,
    "amount_usd_m": pl.Float64,
    "counterparty": pl.String,
    "source_id": pl.String,
    "note": pl.String,
}
_REQUIRED = (
    "year_start", "year_end", "category", "flow", "certainty", "timing", "amount_usd_m", "source_id",
)  # fmt: skip

#: Columns of :func:`overlay`.
OVERLAY_SCHEMA: dict[str, pl.DataType] = {
    "year": pl.Int64,
    "calendar_year": pl.Int64,
    "revenue": pl.Float64,
    "compute_ratio": pl.Float64,
    "compute_need": pl.Float64,
    "committed_firm": pl.Float64,
    "committed_conditional": pl.Float64,
    "committed": pl.Float64,
    "shortfall": pl.Float64,
    "fcff": pl.Float64,
    "cumulative_cash": pl.Float64,
}


def load(path: Path, *, source_ids: set[str] | None = None) -> pl.DataFrame:
    """Validate a commitments CSV and return it in file order (:data:`COMMITMENTS_SCHEMA`).

    ``year_start`` and ``year_end`` are calendar years with start no later than end;
    ``category``, ``flow``, ``certainty`` and ``timing`` take the values listed in this
    module; ``amount_usd_m`` is zero or more. With ``source_ids`` (the ids of the
    ticker's sources file) every ``source_id`` must be one of them. Raises
    FileNotFoundError when the file is missing and ValueError listing every bad line.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No commitments file at {path}")

    def check(row: dict[str, Any]) -> list[str]:
        problems = []
        if not 1990 <= row["year_start"] <= 2100 or not 1990 <= row["year_end"] <= 2100:
            problems.append("year_start and year_end must be calendar years")
        elif row["year_start"] > row["year_end"]:
            problems.append(f"year_start {row['year_start']} is after year_end {row['year_end']}")
        for column, allowed in (
            ("category", CATEGORIES),
            ("flow", FLOWS),
            ("certainty", CERTAINTIES),
            ("timing", TIMINGS),
        ):
            if row[column] not in allowed:
                problems.append(f"{column} {row[column]!r} is not one of {list(allowed)}")
        if row["amount_usd_m"] < 0:
            problems.append("amount_usd_m must be zero or more")
        if source_ids is not None and row["source_id"] not in source_ids:
            problems.append(f"source_id {row['source_id']!r} is not in the sources file")
        return problems

    rows = read_rows(path, COMMITMENTS_SCHEMA, _REQUIRED, check)
    if not rows:
        raise ValueError(f"{path.name}: no commitments below the header")
    return pl.DataFrame(rows, schema=COMMITMENTS_SCHEMA)


def reconcile(
    rows: pl.DataFrame,
    *,
    stated_total_usd_m: float,
    stated_conditional_usd_m: float | None = None,
    tolerance: float = 0.001,
    tolerance_usd_m: float | None = None,
) -> None:
    """Raise ValueError unless the rows add up to the totals the filing states.

    The filing gives its totals rounded ("approximately $12.3 billion"), so a
    difference of up to ``tolerance`` of the stated figure passes. ``tolerance_usd_m``,
    when given, replaces that share with a fixed allowance in millions of dollars for
    every check, to match the precision the filing states its totals to; it must be
    zero or more.
    """
    if tolerance_usd_m is not None and not tolerance_usd_m >= 0:
        raise ValueError(f"tolerance_usd_m must be zero or more, got {tolerance_usd_m}")

    def allowed(want: float) -> float:
        return tolerance * abs(want) if tolerance_usd_m is None else tolerance_usd_m

    checks = [("total", float(rows.get_column("amount_usd_m").sum()), stated_total_usd_m)]
    if stated_conditional_usd_m is not None:
        conditional = rows.filter(pl.col("certainty") == "conditional")
        checks.append(
            (
                "conditional",
                float(conditional.get_column("amount_usd_m").sum()),
                stated_conditional_usd_m,
            )
        )
    problems = [
        f"the {label} rows sum to {got:,.1f} against the stated {want:,.1f} "
        f"($ millions, tolerance {allowed(want):,.1f})"
        for label, got, want in checks
        if abs(got - want) > allowed(want)
    ]
    if problems:
        raise ValueError("commitments do not reconcile: " + "; ".join(problems))


def timing_totals(rows: pl.DataFrame) -> dict[str, float]:
    """Dollars by ``timing``, one key per value of :data:`TIMINGS` in that order.

    A value no row uses maps to zero, so the result always has every key.
    """
    totals = {}
    for timing in TIMINGS:
        millions = rows.filter(pl.col("timing") == timing).get_column("amount_usd_m").sum()
        totals[timing] = float(millions) * 1e6
    return totals


@dataclass(frozen=True)
class Schedule:
    """Committed dollars by model year.

    ``firm``, ``conditional`` and ``capital`` are tuples in dollars whose index 0 is
    model year 1 (calendar ``base_year`` + 1), running to the last committed year.
    ``firm`` and ``conditional`` hold operating flows only; ``capital`` holds the
    financing flows, firm and conditional together. The ``stub_*`` figures are the
    dollars that fall in ``base_year`` or earlier and are outside the projection.
    """

    base_year: int
    firm: tuple[float, ...]
    conditional: tuple[float, ...]
    capital: tuple[float, ...]
    stub_firm: float = 0.0
    stub_conditional: float = 0.0
    stub_capital: float = 0.0

    @property
    def years(self) -> int:
        """Number of model years the schedule covers."""
        return len(self.firm)

    def committed(self, conditional_weight: float = 1.0) -> tuple[float, ...]:
        """Operating commitments by model year, with conditional amounts weighted."""
        if not 0 <= conditional_weight <= 1:
            raise ValueError("conditional_weight must be between 0 and 1")
        return tuple(
            f + conditional_weight * c for f, c in zip(self.firm, self.conditional, strict=True)
        )


def schedule(rows: pl.DataFrame, *, base_year: int) -> Schedule:
    """Spread each row over its years and line the result up with the model's years."""
    last = max(int(rows.get_column("year_end").max()), base_year + 1)
    span = last - base_year
    firm, conditional, capital = [0.0] * span, [0.0] * span, [0.0] * span
    stubs = {"firm": 0.0, "conditional": 0.0, "capital": 0.0}
    for row in rows.iter_rows(named=True):
        years = range(row["year_start"], row["year_end"] + 1)
        each = row["amount_usd_m"] * 1e6 / len(years)
        if row["flow"] == "capital":
            target, key = capital, "capital"
        elif row["certainty"] == "firm":
            target, key = firm, "firm"
        else:
            target, key = conditional, "conditional"
        for year in years:
            if year <= base_year:
                stubs[key] += each
            else:
                target[year - base_year - 1] += each
    return Schedule(
        base_year=base_year,
        firm=tuple(firm),
        conditional=tuple(conditional),
        capital=tuple(capital),
        stub_firm=stubs["firm"],
        stub_conditional=stubs["conditional"],
        stub_capital=stubs["capital"],
    )


def compute_ratio_path(
    inputs: im.DcfInputs, compute_ratio: float, target_compute_ratio: float | None = None
) -> list[float]:
    """Compute cost as a share of revenue for years 1 to ``horizon``.

    Moves in a straight line from ``compute_ratio`` to ``target_compute_ratio`` over the
    model's ``margin_years`` and then holds; with no target it is flat. The path is
    :func:`markets_workbench.equity.implied.converging_path`, the one the valuation uses.
    """
    for name, value in (("compute_ratio", compute_ratio), ("target", target_compute_ratio)):
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"{name} must be between 0 and 1")
    return im.converging_path(inputs, compute_ratio, target_compute_ratio)


def overlay(
    inputs: im.DcfInputs,
    sched: Schedule,
    *,
    compute_ratio: float | None = None,
    target_compute_ratio: float | None = None,
    conditional_weight: float | None = None,
) -> pl.DataFrame:
    """Committed compute beside the compute a revenue path needs, year by year.

    ``compute_need`` is the model's revenue times the compute share of revenue.
    ``shortfall`` is committed spend above that need: capacity that is paid for under a
    take-or-pay contract and not used by the revenue path.

    Inputs without commitments (the overlay alone): ``compute_ratio`` is required and
    ``conditional_weight`` defaults to 1. ``cumulative_cash`` is the model's opening cash
    plus its free cash flow to date less the shortfall to date, before any tax effect. It
    is an indicator of the funding picture, not a valuation: the model's value is
    unchanged by this function.

    Inputs that carry commitments (``inputs.carries_commitments``): the rows are the
    valuation's own split from :func:`markets_workbench.equity.implied.statements`, with
    compute need capped at the full-use cost total, and the ratio and weight are the
    inputs'; a keyword that is given must agree with them, and ``sched`` must hold the
    inputs' schedule. ``fcff`` already carries the shortfall after tax, so
    ``cumulative_cash`` is opening cash plus free cash flow to date.

    Columns: :data:`OVERLAY_SCHEMA`, one row per model year.
    """
    if inputs.carries_commitments:
        return _overlay_in_value(
            inputs,
            sched,
            compute_ratio=compute_ratio,
            target_compute_ratio=target_compute_ratio,
            conditional_weight=conditional_weight,
        )
    if compute_ratio is None:
        raise ValueError("overlay needs compute_ratio when the inputs carry no commitments")
    conditional_weight = 1.0 if conditional_weight is None else conditional_weight
    projection = im.project(inputs)
    ratios = compute_ratio_path(inputs, compute_ratio, target_compute_ratio)
    cash = inputs.cash
    records = []
    for row, ratio in zip(projection.iter_rows(named=True), ratios, strict=True):
        t = row["year"]
        firm = sched.firm[t - 1] if t <= sched.years else 0.0
        conditional = conditional_weight * (sched.conditional[t - 1] if t <= sched.years else 0.0)
        need = row["revenue"] * ratio
        shortfall = max(0.0, firm + conditional - need)
        cash += row["fcff"] - shortfall
        records.append(
            {
                "year": t,
                "calendar_year": sched.base_year + t,
                "revenue": row["revenue"],
                "compute_ratio": ratio,
                "compute_need": need,
                "committed_firm": firm,
                "committed_conditional": conditional,
                "committed": firm + conditional,
                "shortfall": shortfall,
                "fcff": row["fcff"],
                "cumulative_cash": cash,
            }
        )
    return pl.DataFrame(records, schema=OVERLAY_SCHEMA)


def with_schedule(
    inputs: im.DcfInputs,
    sched: Schedule,
    *,
    compute_ratio: float,
    target_compute_ratio: float | None = None,
    conditional_weight: float = 1.0,
) -> im.DcfInputs:
    """``inputs`` with the schedule's operating commitments and the compute settings set,
    so the take-or-pay shortfall enters the value."""
    return replace(
        inputs,
        compute_ratio=compute_ratio,
        target_compute_ratio=target_compute_ratio,
        conditional_weight=conditional_weight,
        committed_firm=sched.firm,
        committed_conditional=sched.conditional,
    )


def _overlay_in_value(
    inputs: im.DcfInputs,
    sched: Schedule,
    *,
    compute_ratio: float | None,
    target_compute_ratio: float | None,
    conditional_weight: float | None,
) -> pl.DataFrame:
    """:func:`overlay` for inputs whose value already holds the schedule."""
    given = {
        "compute_ratio": compute_ratio,
        "target_compute_ratio": target_compute_ratio,
        "conditional_weight": conditional_weight,
    }
    differ = sorted(k for k, v in given.items() if v is not None and v != getattr(inputs, k))
    if differ:
        raise ValueError(f"the inputs already carry commitments; {differ} differ from theirs")
    if (sched.firm, sched.conditional) != (inputs.committed_firm, inputs.committed_conditional):
        raise ValueError("the schedule differs from the one the inputs carry")
    frame = im.statements(inputs)
    ratios = im.compute_ratio_path(inputs)
    cash = inputs.cash
    records = []
    for row, ratio in zip(frame.iter_rows(named=True), ratios, strict=True):
        t = row["year"]
        firm = sched.firm[t - 1] if t <= len(sched.firm) else 0.0
        conditional = inputs.conditional_weight * (
            sched.conditional[t - 1] if t <= len(sched.conditional) else 0.0
        )
        cash += row["fcff"]
        records.append(
            {
                "year": t,
                "calendar_year": sched.base_year + t,
                "revenue": row["revenue"],
                "compute_ratio": ratio,
                "compute_need": row["compute_need"],
                "committed_firm": firm,
                "committed_conditional": conditional,
                "committed": row["committed"],
                "shortfall": row["shortfall"],
                "fcff": row["fcff"],
                "cumulative_cash": cash,
            }
        )
    return pl.DataFrame(records, schema=OVERLAY_SCHEMA)
