"""Reverse DCF: what revenue path, margin, or cost of capital does a price imply? (pure)

The forward model is a ten-year free-cash-flow-to-firm valuation in the shape Aswath
Damodaran uses for young, high-growth companies: a growth phase, a fade to a terminal
growth rate, a margin that converges on a target, reinvestment set by a sales-to-capital
ratio, a cost of capital that drifts to a mature rate, and a failure haircut. This module
runs that model forward (:func:`value`) and backwards (:func:`solve`): hold every input
but one and find the value of that one input at which the model reproduces a market
equity value. :func:`implied_grid` repeats the solve across two input dimensions so the
answer is a surface rather than a point, which is the honest way to show a valuation
nobody can pin to one scenario. :func:`scenario_distribution` summarizes a weighted set of
scenarios as a discrete distribution (mean, quantiles, spread, chance of beating a price).

Conventions:

- Money is in dollars, rates are decimals, and year 0 is the base year whose revenue
  and margin come from filings. Years run 1 to ``horizon``.
- Growth equals ``high_growth`` for ``high_years`` years, then fades linearly so that
  the year after ``horizon`` grows at ``terminal_growth``.
- Margin moves linearly from the base margin to ``target_margin`` over ``margin_years``.
- Reinvestment is the change in revenue divided by ``sales_to_capital``.
- Taxes apply to positive operating income after a net operating loss shield; a loss pays
  no tax and adds to the shield.
- The terminal value reinvests ``terminal_growth / terminal_roic`` of positive after-tax
  operating income (a loss reinvests nothing); with ``terminal_roic`` equal to the mature
  cost of capital, terminal growth adds no value, Damodaran's default. The terminal year
  is taxed in full on positive income: a loss balance left at the horizon is reported
  (``unused_nol``), not valued.
- The failure haircut acts on the going-concern value of operating assets only. The
  failure branch is worth ``max(value * recovery, liquidation_value)``, and the value is
  ``value - p * max(value - failure branch, 0)``: a haircut never adds value, so a
  negative going-concern value is left as it is. Where the going-concern value is above
  the failure branch this is Damodaran's ``(1 - p) * value + p * failure branch``; at or
  below it the model departs from that average on purpose (it would let a higher
  failure probability lift the value).
- Committed compute (optional, off by default). The target-margin path describes the
  economics when committed capacity is fully used. With a ``compute_ratio`` and a
  schedule (``committed_firm`` plus ``conditional_weight`` x ``committed_conditional``,
  dollars by model year), each year's compute need is revenue x the compute ratio, the
  take-or-pay shortfall is committed spend above that need, and EBIT is revenue x margin
  less the shortfall (:func:`statements` shows the split). Need is netted across all
  counterparties: one year's committed total is set against one year's need.
  ``conditional_weight`` is the share of the conditional dollars counted inside that
  test; because the shortfall is convex in committed spend, a weight strictly between 0
  and 1 gives a lower bound on the expected cost of an all-or-nothing conditional amount.
  The terminal value stays on the full-use margin; shortfalls in committed years after
  the horizon are a finite sum deducted from operating value (``pv_tail_shortfall``).
  Without a schedule or a ratio the model is the one above, number for number.
  :func:`commitment_claim` reports what equity would be if the committed payments were
  valued as debt instead.
- Committed capital (optional, off by default). ``committed_capital`` holds capital the
  firm has contracted to pay for, such as equipment under finance leases, in dollars by
  model year. Where a year's committed capital is positive, reinvestment that year is the
  larger of the model's figure and the committed capital; where none is committed the
  model's figure stands, including a negative one when revenue falls. The rule is
  discontinuous there: in a year of falling revenue any committed capital, however small,
  replaces the release of capital with the committed amount. The floor is gross capital
  against net reinvestment, and its excess buys no revenue and is not credited against
  later years. Capital committed for years after the horizon changes nothing: the
  terminal value reinvests on its own rule. :func:`statements` shows the excess over the
  model's figure.

No I/O here. Inputs come from ``workspace/implied/*.toml`` through
:func:`inputs_from_dict`; charts live in :mod:`markets_workbench.equity.implied_charts`.
"""

from __future__ import annotations

import difflib
import math
import numbers
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import polars as pl


@dataclass(frozen=True)
class DcfInputs:
    """Inputs to the ten-year FCFF model. See the module docstring for the paths."""

    revenue: float
    operating_margin: float
    high_growth: float
    target_margin: float
    cost_of_capital: float
    cash: float = 0.0
    debt: float = 0.0
    shares: float | None = None
    high_years: int = 5
    horizon: int = 10
    margin_years: int = 10
    sales_to_capital: float = 3.0
    tax_rate: float = 0.25
    nol: float = 0.0
    mature_cost_of_capital: float | None = None
    terminal_growth: float = 0.04
    terminal_roic: float | None = None
    failure_probability: float = 0.0
    failure_recovery: float = 0.5
    # Floor on the failure branch: what the operating assets fetch in liquidation, dollars.
    liquidation_value: float = 0.0
    # A one-off shock from ``shock_year`` on: the deltas are added to that year's and every
    # later year's growth, margin (and so the terminal margin) and cost of capital (and so
    # the terminal rate). None means no shock.
    shock_year: int | None = None
    shock_growth_delta: float = 0.0
    shock_margin_delta: float = 0.0
    shock_cost_of_capital_delta: float = 0.0
    # Committed compute, all off by default. ``compute_ratio`` is compute cost as a share of
    # revenue, converging linearly on ``target_compute_ratio`` over ``margin_years`` (flat
    # when None). It splits the full-use cost total that the margin fixes: with the margin
    # held, a higher share raises compute need, shrinks the shortfall and raises value, and
    # a target below the base share lowers value. Worse unit economics belong in a lower
    # target margin. ``committed_firm`` and ``committed_conditional`` are take-or-pay
    # dollars by model year (index 0 is year 1; they may run past the horizon).
    # ``conditional_weight`` is the share of the conditional dollars counted. It acts inside
    # the take-or-pay test, so for a weight strictly between 0 and 1 the cost it gives is a
    # lower bound on the expected cost of conditional amounts that bind in full or not at all.
    compute_ratio: float | None = None
    target_compute_ratio: float | None = None
    committed_firm: tuple[float, ...] = ()
    committed_conditional: tuple[float, ...] = ()
    conditional_weight: float = 1.0
    # Committed capital, off by default: dollars by model year (index 0 is year 1) of
    # capital the firm must pay for, such as finance-leased equipment. Where positive, it
    # floors that year's reinvestment. It needs no compute ratio.
    committed_capital: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        # A schedule may arrive as a list (TOML arrays); a tuple keeps the inputs hashable.
        for name in SCHEDULE_FIELDS:
            raw = getattr(self, name)
            if not isinstance(raw, (list, tuple)):
                raise ValueError(f"{name} must be a sequence of dollar amounts by model year")
            # float() would also take "10" or True; only real numbers are dollar amounts
            if not all(isinstance(x, numbers.Real) and not isinstance(x, bool) for x in raw):
                raise ValueError(f"{name} must hold real numbers, not text or true/false")
            amounts = tuple(float(x) for x in raw)
            if not all(math.isfinite(x) and x >= 0 for x in amounts):
                raise ValueError(f"{name} must hold finite amounts of zero or more")
            object.__setattr__(self, name, amounts)
        for name in ("compute_ratio", "target_compute_ratio"):
            ratio = getattr(self, name)
            if ratio is not None and not 0 <= ratio <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.target_compute_ratio is not None and self.compute_ratio is None:
            raise ValueError("target_compute_ratio needs compute_ratio")
        if not 0 <= self.conditional_weight <= 1:
            raise ValueError("conditional_weight must be between 0 and 1")
        if (self.committed_firm or self.committed_conditional) and self.compute_ratio is None:
            raise ValueError("a commitments schedule needs compute_ratio to set compute need")
        # NaN slips through every comparison below, so the rates and amounts come first.
        for name in _FINITE_FIELDS:
            value = getattr(self, name)
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.revenue <= 0:
            raise ValueError("revenue must be positive")
        if not 0 < self.high_years <= self.horizon:
            raise ValueError("high_years must be between 1 and horizon")
        if self.shock_year is not None and not 1 <= self.shock_year <= self.horizon:
            raise ValueError("shock_year must be between 1 and horizon")
        if not 1 <= self.margin_years <= self.horizon:
            raise ValueError(
                "margin_years must be between 1 and horizon (steady state needs the target margin)"
            )
        if not 0 <= self.tax_rate <= 1:
            raise ValueError("tax_rate must be between 0 and 1")
        if self.shares is not None and self.shares <= 0:
            raise ValueError("shares must be positive when given")
        if self.sales_to_capital <= 0:
            raise ValueError("sales_to_capital must be positive")
        if not 0 <= self.failure_probability <= 1:
            raise ValueError("failure_probability must be between 0 and 1")
        if not 0 <= self.failure_recovery <= 1:
            raise ValueError("failure_recovery must be between 0 and 1")
        if not (math.isfinite(self.liquidation_value) and self.liquidation_value >= 0):
            raise ValueError("liquidation_value must be finite and zero or positive")
        if not (math.isfinite(self.nol) and self.nol >= 0):
            raise ValueError("nol must be finite and zero or positive")
        if self.terminal_cost_of_capital <= self.terminal_growth:
            raise ValueError("mature cost of capital (after any shock) must exceed terminal growth")
        if self.terminal_roic_value <= 0:
            raise ValueError("terminal_roic must be positive")
        # Growth at or below -100% flips revenue's sign, and a rate at or below -100% makes a
        # discount factor infinite or negative: refuse them, so a solver's mesh skips the point.
        if self.terminal_growth <= -1 or min(growth_path(self)) <= -1:
            raise ValueError("revenue growth must stay above -100% in every year")
        if min(cost_of_capital_path(self)) <= -1:
            raise ValueError("the cost of capital must stay above -100% in every year")

    @property
    def mature_cost_of_capital_value(self) -> float:
        if self.mature_cost_of_capital is None:
            return self.cost_of_capital
        return self.mature_cost_of_capital

    @property
    def shocked(self) -> bool:
        return self.shock_year is not None

    @property
    def terminal_cost_of_capital(self) -> float:
        """Mature cost of capital plus the shock delta when a shock is set."""
        extra = self.shock_cost_of_capital_delta if self.shocked else 0.0
        return self.mature_cost_of_capital_value + extra

    @property
    def terminal_roic_value(self) -> float:
        if self.terminal_roic is None:
            return self.terminal_cost_of_capital
        return self.terminal_roic

    def _shock(self, year: int, delta: float) -> float:
        return delta if self.shocked and year >= self.shock_year else 0.0

    @property
    def carries_commitments(self) -> bool:
        """True when a compute ratio and a schedule put committed compute in the value."""
        return self.compute_ratio is not None and bool(
            self.committed_firm or self.committed_conditional
        )

    @property
    def schedule_years(self) -> int:
        """Number of model years the commitments schedule covers (0 without one)."""
        return max(len(self.committed_firm), len(self.committed_conditional))

    def committed(self, year: int) -> float:
        """Committed dollars in model ``year``: firm + weight x conditional, zero past the end."""
        firm = self.committed_firm[year - 1] if year <= len(self.committed_firm) else 0.0
        conditional = (
            self.committed_conditional[year - 1] if year <= len(self.committed_conditional) else 0.0
        )
        return firm + self.conditional_weight * conditional

    def capital_floor(self, year: int) -> float:
        """Committed capital in model ``year``: the reinvestment floor, zero past the end."""
        return self.committed_capital[year - 1] if year <= len(self.committed_capital) else 0.0

    @property
    def capital_after_horizon(self) -> float:
        """Committed capital in the years after the horizon, which changes no value."""
        return float(sum(self.committed_capital[self.horizon :]))


#: Inputs that hold a schedule (a tuple by model year) rather than a single number.
SCHEDULE_FIELDS: tuple[str, ...] = ("committed_firm", "committed_conditional", "committed_capital")
#: Single-number inputs that must be finite (None allowed where the field is optional).
_FINITE_FIELDS: tuple[str, ...] = (
    "revenue",
    "operating_margin",
    "high_growth",
    "target_margin",
    "cost_of_capital",
    "cash",
    "debt",
    "shares",
    "sales_to_capital",
    "tax_rate",
    "mature_cost_of_capital",
    "terminal_growth",
    "terminal_roic",
    "shock_growth_delta",
    "shock_margin_delta",
    "shock_cost_of_capital_delta",
)

FIELD_NAMES: frozenset[str] = frozenset(f.name for f in fields(DcfInputs))

#: Single-number inputs: every field but the schedules. Tables keep to these, since a tuple
#: would become a nested column that a CSV cannot hold.
SCALAR_FIELDS: tuple[str, ...] = tuple(
    f.name for f in fields(DcfInputs) if f.name not in SCHEDULE_FIELDS
)
#: Single-number inputs that count whole years (the horizon and the stage lengths): a grid
#: over one of them takes whole numbers and passes them on as integers.
INTEGER_FIELDS: frozenset[str] = frozenset(
    f.name for f in fields(DcfInputs) if f.type in (int, "int", int | None, "int | None")
)


def inputs_from_dict(raw: dict[str, Any]) -> DcfInputs:
    """Build :class:`DcfInputs` from a mapping, ignoring keys that are not inputs.

    A config file's ``[base]`` table is stricter: ``load_config`` in
    :mod:`markets_workbench.equity.implied_report` stops on a key that is not an input
    (:func:`unknown_input_message`), so a misspelled input cannot keep its default.
    """
    return DcfInputs(**{k: v for k, v in raw.items() if k in FIELD_NAMES})


def unknown_input_message(key: str) -> str:
    """``'x' is not an input``, with the nearest input name when one is close."""
    close = difflib.get_close_matches(key, FIELD_NAMES, n=1)
    hint = f" (did you mean {close[0]!r}?)" if close else ""
    return f"{key!r} is not an input{hint}"


def growth_path(inputs: DcfInputs) -> list[float]:
    """Revenue growth for years 1 to ``horizon``; the year after fades to terminal growth."""
    fade_years = inputs.horizon - inputs.high_years + 1
    step = (inputs.terminal_growth - inputs.high_growth) / fade_years
    return [
        (
            inputs.high_growth
            if t <= inputs.high_years
            else inputs.high_growth + step * (t - inputs.high_years)
        )
        + inputs._shock(t, inputs.shock_growth_delta)
        for t in range(1, inputs.horizon + 1)
    ]


def margin_path(inputs: DcfInputs) -> list[float]:
    """Operating margin for years 1 to ``horizon``, linear to the target, plus any shock."""
    delta = inputs.target_margin - inputs.operating_margin
    return [
        inputs.operating_margin
        + delta * min(t, inputs.margin_years) / inputs.margin_years
        + inputs._shock(t, inputs.shock_margin_delta)
        for t in range(1, inputs.horizon + 1)
    ]


def cost_of_capital_path(inputs: DcfInputs) -> list[float]:
    """Cost of capital for years 1 to ``horizon``, drifting to the mature rate after growth."""
    mature = inputs.mature_cost_of_capital_value
    fade_years = inputs.horizon - inputs.high_years
    out = []
    for t in range(1, inputs.horizon + 1):
        if t <= inputs.high_years or fade_years == 0:
            rate = inputs.cost_of_capital
        else:
            drift = (mature - inputs.cost_of_capital) * (t - inputs.high_years) / fade_years
            rate = inputs.cost_of_capital + drift
        out.append(rate + inputs._shock(t, inputs.shock_cost_of_capital_delta))
    return out


def converging_path(inputs: DcfInputs, start: float, target: float | None) -> list[float]:
    """Years 1 to ``horizon`` moving linearly from ``start`` to ``target`` over ``margin_years``.

    The path holds at ``target`` after ``margin_years`` and is flat at ``start`` when
    ``target`` is None. The compute ratio follows it.
    """
    end = start if target is None else target
    return [
        start + (end - start) * min(t, inputs.margin_years) / inputs.margin_years
        for t in range(1, inputs.horizon + 1)
    ]


def compute_ratio_path(inputs: DcfInputs) -> list[float]:
    """Compute cost as a share of revenue for years 1 to ``horizon`` (needs ``compute_ratio``)."""
    if inputs.compute_ratio is None:
        raise ValueError("compute_ratio is not set")
    return converging_path(inputs, inputs.compute_ratio, inputs.target_compute_ratio)


def _cost_split(
    revenue: float, margin: float, ratio: float, committed: float
) -> tuple[float, float, float, float, bool]:
    """(compute need, compute cost, shortfall, other operating costs, capped) for one year.

    At full use the operating costs are revenue x (1 - margin); compute need is revenue x
    ratio, capped at that total so the other costs, the residual, never go below zero
    (``capped`` says the cap bit). Compute cost is the larger of need and the committed
    amount; the shortfall is committed spend above need. EBIT is then revenue x margin less
    the shortfall, and revenue - compute cost - other costs equals it. A margin above 100%
    leaves no room for any cost: need is then zero and the other costs carry the negative
    total, the only split that keeps the identity.
    """
    room = revenue * (1 - margin)
    need = revenue * ratio
    capped = need > room
    if capped:
        need = max(room, 0.0)
    compute_cost = max(need, committed)
    shortfall = max(0.0, committed - need)
    return need, compute_cost, shortfall, room - need, capped


#: Columns of :func:`project`, in order.
PROJECTION_COLUMNS: tuple[str, ...] = (
    "year",
    "growth",
    "revenue",
    "margin",
    "ebit",
    "nol_used",
    "tax",
    "nopat",
    "nol_balance",
    "reinvestment",
    "fcff",
    "cost_of_capital",
    "discount_factor",
    "pv_fcff",
)

#: Columns of :func:`statements` and their types.
STATEMENT_SCHEMA: dict[str, pl.DataType] = {
    "year": pl.Int64,
    "revenue": pl.Float64,
    "compute_need": pl.Float64,
    "committed": pl.Float64,
    "compute_cost": pl.Float64,
    "shortfall": pl.Float64,
    "other_costs": pl.Float64,
    "ebit": pl.Float64,
    "tax": pl.Float64,
    "nopat": pl.Float64,
    "reinvestment": pl.Float64,
    "committed_capital": pl.Float64,
    "reinvestment_floor": pl.Float64,
    "fcff": pl.Float64,
    "capped": pl.Boolean,
}


def _years(inputs: DcfInputs) -> list[dict[str, Any]]:
    """One record per year from 1 to ``horizon`` with every column of the projection and the
    statements; :func:`project` and :func:`statements` both read this loop.

    Without a compute ratio the statement columns are None. Without a schedule the
    arithmetic is the plain model's: EBIT is revenue x margin and nothing is subtracted.
    Without committed capital reinvestment is the model's figure, by the same arithmetic.
    """
    growth = growth_path(inputs)
    margins = margin_path(inputs)
    cocs = cost_of_capital_path(inputs)
    ratios = compute_ratio_path(inputs) if inputs.compute_ratio is not None else None
    in_value = inputs.carries_commitments
    revenue = inputs.revenue
    nol = float(inputs.nol)
    discount = 1.0
    rows = []
    for t in range(1, inputs.horizon + 1):
        prior = revenue
        revenue = prior * (1 + growth[t - 1])
        ebit = revenue * margins[t - 1]
        split: dict[str, Any] = dict.fromkeys(
            ("compute_need", "committed", "compute_cost", "shortfall", "other_costs", "capped")
        )
        if ratios is not None:
            committed = inputs.committed(t) if in_value else 0.0
            need, cost, shortfall, other, capped = _cost_split(
                revenue, margins[t - 1], ratios[t - 1], committed
            )
            split.update(
                compute_need=need,
                committed=committed,
                compute_cost=cost,
                shortfall=shortfall,
                other_costs=other,
                capped=capped,
            )
            if in_value:
                ebit = ebit - shortfall
        if ebit <= 0:
            nol_used, tax = 0.0, 0.0
            nol += -ebit
        else:
            nol_used = min(nol, ebit)
            nol -= nol_used
            tax = (ebit - nol_used) * inputs.tax_rate
        nopat = ebit - tax
        reinvestment = (revenue - prior) / inputs.sales_to_capital
        floor = inputs.capital_floor(t)
        excess = 0.0
        if floor > 0 and floor > reinvestment:
            excess = floor - reinvestment
            reinvestment = floor
        fcff = nopat - reinvestment
        discount /= 1 + cocs[t - 1]
        rows.append(
            {
                "year": t,
                "growth": growth[t - 1],
                "revenue": revenue,
                "margin": margins[t - 1],
                "ebit": ebit,
                "nol_used": nol_used,
                "tax": tax,
                "nopat": nopat,
                "nol_balance": nol,
                "reinvestment": reinvestment,
                "committed_capital": floor,
                "reinvestment_floor": excess,
                "fcff": fcff,
                "cost_of_capital": cocs[t - 1],
                "discount_factor": discount,
                "pv_fcff": fcff * discount,
                **split,
            }
        )
    return rows


def _projection_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame([{c: row[c] for c in PROJECTION_COLUMNS} for row in rows])


def project(inputs: DcfInputs) -> pl.DataFrame:
    """Year-by-year projection, one row per year from 1 to ``horizon``.

    Columns: year, growth, revenue, margin, ebit, nol_used, tax, nopat, nol_balance (the
    closing loss balance), reinvestment, fcff, cost_of_capital, discount_factor, pv_fcff
    (:data:`PROJECTION_COLUMNS`). ``margin`` is the full-use target-margin path; with
    commitments in the value ``ebit`` is net of the take-or-pay shortfall, and with
    committed capital ``reinvestment`` is the floored figure (see :func:`statements`).
    """
    return _projection_frame(_years(inputs))


def floor_excess(inputs: DcfInputs) -> list[float]:
    """What the committed-capital floor adds to each year's reinvestment, years 1 to
    ``horizon``: zero where it does not bind or without committed capital. Needs no
    compute ratio, unlike :func:`statements`."""
    return [row["reinvestment_floor"] for row in _years(inputs)]


def statements(inputs: DcfInputs) -> pl.DataFrame:
    """The operating lines of each year, from the same loop as :func:`project`.

    Columns (:data:`STATEMENT_SCHEMA`): year, revenue, compute_need (revenue x compute
    ratio, capped at the full-use cost total), committed (firm + weight x conditional),
    compute_cost (the larger of need and committed), shortfall (committed above need,
    before tax), other_costs (revenue x (1 - margin) - compute need, the residual), ebit,
    tax, nopat, reinvestment (after any floor), committed_capital (the floor for the year,
    zero without one), reinvestment_floor (what the floor adds to the model's figure of
    change in revenue over sales to capital, zero where it does not bind), fcff and capped
    (True where need was capped). In every year revenue - compute_cost - other_costs =
    ebit. Needs ``compute_ratio``; without a schedule nothing is committed and EBIT is the
    plain model's.
    """
    if inputs.compute_ratio is None:
        raise ValueError("statements need compute_ratio to split operating costs")
    rows = [{c: row[c] for c in STATEMENT_SCHEMA} for row in _years(inputs)]
    return pl.DataFrame(rows, schema=STATEMENT_SCHEMA)


@dataclass(frozen=True)
class Valuation:
    """Output of :func:`value`.

    ``operating_value`` is the going-concern value of operating assets and
    ``failure_value`` the failure branch, max(recovery x operating value, liquidation
    value). ``unused_nol`` is the loss balance left after year ``horizon``, which the
    terminal value does not use. ``pv_tail_shortfall`` is the present value of the
    after-tax take-or-pay shortfalls in committed years after the horizon, already
    deducted from ``operating_value``; zero without commitments in the value.
    """

    pv_fcff: float
    terminal_value: float
    pv_terminal: float
    operating_value: float
    failure_value: float
    failure_adjusted_value: float
    equity_value: float
    per_share: float | None
    terminal_revenue: float
    revenue_cagr: float
    terminal_margin: float
    unused_nol: float
    pv_tail_shortfall: float = 0.0

    def as_dict(self) -> dict[str, float | None]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def failure_adjusted(operating: float, inputs: DcfInputs) -> tuple[float, float]:
    """(failure branch value, failure-adjusted value) for a going-concern ``operating``.

    The failure branch is max(recovery x operating, liquidation value). The haircut acts
    on the going-concern value only and never adds value: adjusted = operating - p x
    max(operating - failure branch, 0). With p = 0 or a going-concern value at or below
    the failure branch (a negative one included) the value is unchanged, so a higher
    failure probability can never make a negative value less negative.
    """
    branch = max(operating * inputs.failure_recovery, inputs.liquidation_value)
    haircut = inputs.failure_probability * max(operating - branch, 0.0)
    return branch, operating - haircut


def _terminal_nopat(ebit: float, tax_rate: float) -> float:
    """After-tax operating income on the terminal year's rule: taxed in full, no refund."""
    return ebit - tax_rate * max(ebit, 0.0)


def _tail_shortfall(inputs: DcfInputs, last: dict[str, Any]) -> float:
    """Present value of the after-tax shortfalls in committed years after the horizon.

    A finite sum over years horizon + 1 to the last committed year: revenue grows at
    ``terminal_growth`` from year ``horizon``, the margin and the compute ratio hold at
    their year-``horizon`` values, the after-tax cost of a shortfall is the fall it causes
    in after-tax operating income on the terminal year's tax rule, and discounting
    continues from the year-``horizon`` factor at the terminal cost of capital. Zero when
    the schedule ends inside the horizon.
    """
    revenue = last["revenue"]
    margin = last["margin"]
    discount = last["discount_factor"]
    ratio = compute_ratio_path(inputs)[-1]
    g = inputs.terminal_growth
    rate = inputs.terminal_cost_of_capital
    total = 0.0
    for t in range(inputs.horizon + 1, inputs.schedule_years + 1):
        revenue *= 1 + g
        discount /= 1 + rate
        _, _, shortfall, _, _ = _cost_split(revenue, margin, ratio, inputs.committed(t))
        if shortfall > 0:
            full_use = revenue * margin
            cost = _terminal_nopat(full_use, inputs.tax_rate) - _terminal_nopat(
                full_use - shortfall, inputs.tax_rate
            )
            total += cost * discount
    return total


def value(inputs: DcfInputs) -> Valuation:
    """Run the model forward and return the equity value and its pieces.

    The terminal year (horizon + 1) is taxed at ``tax_rate`` on positive operating
    income with no loss shield, and a loss earns no refund. It reinvests
    terminal_growth / terminal ROIC of positive NOPAT only: a loss would otherwise
    release capital every year. Any loss balance left at the horizon is reported as
    ``unused_nol`` and not valued: the terminal value capitalizes year horizon + 1 as a
    perpetuity, so a one-time shield in that year would be counted as if it recurred
    forever. The omission understates value by at most tax_rate x unused_nol discounted
    from year horizon + 1.

    With commitments in the value the terminal value still capitalizes the full-use
    margin, so it never carries a shortfall forward; the shortfalls of committed years
    after the horizon are deducted once, as ``pv_tail_shortfall``, before the failure
    haircut.
    """
    proj = project(inputs)
    last = proj.row(-1, named=True)
    g = inputs.terminal_growth
    mature = inputs.terminal_cost_of_capital
    next_ebit = last["revenue"] * (1 + g) * last["margin"]
    next_nopat = next_ebit - inputs.tax_rate * max(next_ebit, 0.0)
    reinvestment_rate = g / inputs.terminal_roic_value
    # a terminal loss needs no capital to grow and releases none
    terminal_fcff = next_nopat - max(next_nopat, 0.0) * reinvestment_rate
    terminal_value = terminal_fcff / (mature - g)
    pv_terminal = terminal_value * last["discount_factor"]
    pv_fcff = float(proj.get_column("pv_fcff").sum())
    operating = pv_fcff + pv_terminal
    pv_tail = 0.0
    if inputs.carries_commitments and inputs.schedule_years > inputs.horizon:
        pv_tail = _tail_shortfall(inputs, last)
        operating = operating - pv_tail
    branch, adjusted = failure_adjusted(operating, inputs)
    equity = adjusted + inputs.cash - inputs.debt
    per_share = equity / inputs.shares if inputs.shares else None
    cagr = (last["revenue"] / inputs.revenue) ** (1 / inputs.horizon) - 1
    return Valuation(
        pv_fcff=pv_fcff,
        terminal_value=terminal_value,
        pv_terminal=pv_terminal,
        operating_value=operating,
        failure_value=branch,
        failure_adjusted_value=adjusted,
        equity_value=equity,
        per_share=per_share,
        terminal_revenue=last["revenue"],
        revenue_cagr=cagr,
        terminal_margin=last["margin"],
        unused_nol=last["nol_balance"],
        pv_tail_shortfall=pv_tail,
    )


@dataclass(frozen=True)
class CommitmentClaim:
    """Output of :func:`commitment_claim`, in dollars.

    ``pv_at_cost_of_capital`` and ``pv_at_discount_rate`` are the present values of the
    committed payments (firm plus weighted conditional, the whole schedule) at the model's
    cost-of-capital path and at the debt-like rate. ``equity_operating`` is the model's
    equity value, with the payments inside operating costs; ``equity_debt_like`` is equity
    with them valued as debt; ``adjustment`` is the second less the first.
    ``adjustment`` = ``rate_effect`` + ``failure_effect``: ``rate_effect`` is
    ``pv_at_cost_of_capital`` - ``pv_at_discount_rate`` (negative when the debt-like rate
    is below the model's rates), and ``failure_effect`` is what paying the claim in full
    under failure costs against letting it share the haircut. With V the model's
    operating value, PV_c ``pv_at_cost_of_capital`` and H(x) = x - failure_adjusted(x) =
    p x max(x - max(recovery x x, liquidation value), 0) the haircut, it is
    H(V) - H(V + PV_c), the extra haircut the larger value takes, as a loss. Where
    recovery x value sets the failure branch at V, and so at V + PV_c (no binding
    liquidation floor), and V is above zero, that is -p x (1 - recovery) x PV_c. Where the
    liquidation floor sets the branch at both values and V is above it, every added dollar
    takes the whole haircut and it is -p x PV_c. Otherwise (the floor binds at V but not
    at V + PV_c, or V is at or below the failure branch) only the general form holds.
    """

    pv_at_cost_of_capital: float
    pv_at_discount_rate: float
    equity_operating: float
    equity_debt_like: float
    adjustment: float
    rate_effect: float
    failure_effect: float


def commitment_claim(inputs: DcfInputs, *, discount_rate: float) -> CommitmentClaim:
    """Equity if the committed payments are valued at a debt-like rate, beside the model's.

    A reported comparison, not a mode of the model. The model values the committed
    payments as operating costs at its cost of capital. Here the pre-commitment operating
    value is the model's operating value plus the present value of every committed
    payment at the model's cost-of-capital path (the terminal rate after the horizon);
    the debt-like view applies the failure haircut to that value and then deducts the
    payments' present value at ``discount_rate`` in full, as a claim that survives
    failure. Taxes are identical in both views.

    Scope: the operating commitments the inputs carry (the schedule after the base year),
    not finance leases or other capital commitments, which at most floor reinvestment
    (``committed_capital``) and are not revalued here. It is
    not a cost of unused capacity: every committed payment is revalued, used or not, so
    the result is the same at growth rates that leave no shortfall.

    Reading it: the pre-commitment cash flows stay at the model's cost of capital, so a
    ``discount_rate`` below the model's rates lowers equity by construction
    (``rate_effect``). Under failure the claim is paid in full where the operating view
    let the payments share the haircut (``failure_effect``). If the model's cost of
    capital already reflects the fixed commitments, it is too high for the
    pre-commitment flows and ``equity_debt_like`` is a lower bound. With
    ``discount_rate`` equal to a flat cost of capital and no failure probability both
    views give the same equity.

    Limits: the payments are pre-tax and so is the rate, while the tax shield of the
    payments stays with the operating flows at the cost of capital. Valued with the
    claim, the shield would scale ``rate_effect`` by about (1 - tax rate) in years with
    taxable income, so the pre-tax view overstates its size. Payments above compute need
    and payments the revenue path uses are treated alike.
    """
    if not (math.isfinite(discount_rate) and discount_rate > -1):
        raise ValueError("discount_rate must be finite and above -100%")
    valuation = value(inputs)
    cocs = cost_of_capital_path(inputs)
    factor = 1.0
    pv_model = pv_debt = 0.0
    for t in range(1, inputs.schedule_years + 1):
        factor /= 1 + (cocs[t - 1] if t <= inputs.horizon else inputs.terminal_cost_of_capital)
        payment = inputs.committed(t)
        pv_model += payment * factor
        pv_debt += payment / (1 + discount_rate) ** t
    _, adjusted = failure_adjusted(valuation.operating_value + pv_model, inputs)
    debt_like = adjusted - pv_debt + inputs.cash - inputs.debt
    return CommitmentClaim(
        pv_at_cost_of_capital=pv_model,
        pv_at_discount_rate=pv_debt,
        equity_operating=valuation.equity_value,
        equity_debt_like=debt_like,
        adjustment=debt_like - valuation.equity_value,
        rate_effect=pv_model - pv_debt,
        # the extra haircut the larger value takes, as a loss: equal to adjusted - the
        # model's adjusted value - pv_model, and exactly zero without a failure probability
        failure_effect=(valuation.operating_value - valuation.failure_adjusted_value)
        - (valuation.operating_value + pv_model - adjusted),
    )


#: Default search brackets for the inputs a price is usually solved for. Growth starts at
#: zero: below it the model releases capital as revenue shrinks, which creates a second,
#: economically meaningless root.
SOLVE_BOUNDS: dict[str, tuple[float, float]] = {
    "high_growth": (0.0, 3.0),
    "target_margin": (-0.5, 0.9),
    "cost_of_capital": (0.045, 0.40),
    "sales_to_capital": (0.1, 20.0),
    "failure_probability": (0.0, 1.0),
}


def _bracket(field: str, bounds: tuple[float, float] | None) -> tuple[float, float]:
    """``bounds`` when given, else the field's :data:`SOLVE_BOUNDS` entry.

    A ValueError, not a KeyError, for an input without a default bracket, so a config's
    ``solve_for`` mistake reads as one.
    """
    if bounds is not None:
        return bounds
    if field not in SOLVE_BOUNDS:
        raise ValueError(
            f"no default bracket to solve for {field!r}: solve for one of "
            f"{', '.join(SOLVE_BOUNDS)}, or pass bounds"
        )
    return SOLVE_BOUNDS[field]


class NoSolutionError(ValueError):
    """Raised when no value of the solved input inside its bracket reproduces the target."""


Objective = Callable[[DcfInputs], float]


def equity_value(inputs: DcfInputs) -> float:
    """Default solver objective: the model's equity value."""
    return value(inputs).equity_value


def _equity_with(
    inputs: DcfInputs, field: str, x: float, objective: Objective = equity_value
) -> float | None:
    """``objective`` with ``field`` set to ``x``; None where the inputs are invalid."""
    try:
        return objective(replace(inputs, **{field: x}))
    except ValueError:
        return None


def _bisect(
    inputs: DcfInputs,
    field: str,
    target: float,
    lo: float,
    hi: float,
    f_lo: float,
    *,
    objective: Objective,
    tolerance: float,
    max_iter: int,
) -> float:
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        f_mid = _equity_with(inputs, field, mid, objective)
        if f_mid is None:
            raise NoSolutionError(f"{field}={mid} is not a valid input")
        f_mid -= target
        if abs(f_mid) <= tolerance * max(1.0, abs(target)) or (hi - lo) < 1e-12:
            return mid
        if (f_mid < 0) == (f_lo < 0):
            lo, f_lo = mid, f_mid
        else:
            hi = mid
    return (lo + hi) / 2


def solve(
    inputs: DcfInputs,
    *,
    target_equity: float,
    field: str = "high_growth",
    bounds: tuple[float, float] | None = None,
    objective: Objective = equity_value,
    mesh: int = 60,
    tolerance: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Value of ``field`` at which ``objective(inputs)`` equals ``target_equity``.

    ``objective`` defaults to the model's equity value; pass another callable (for
    example a probability-weighted value over an :class:`EventTree`) to back a price
    into a different quantity. The bracket ``bounds`` (default :data:`SOLVE_BOUNDS`) is
    scanned on ``mesh`` evenly spaced points for sign changes, then each crossing is
    refined by bisection. Equity is not always monotone in an input (more growth
    destroys value when the margin and sales-to-capital cannot cover the cost of
    capital), so there may be several roots; the one nearest the field's current value
    in ``inputs`` is returned. Mesh points where the inputs are invalid (for example a
    cost of capital below terminal growth) are skipped. :class:`NoSolutionError` means
    no crossing was found on the mesh, or that the objective is flat across the bracket
    (its valid mesh values span no more than ``tolerance`` x max(1, |target|)), so it
    does not depend on ``field`` there: ``failure_probability`` when the operating value
    is at or below the failure branch, for example. A flat objective raises even when it
    equals the target, since every point in the bracket would then be a root.
    """
    if field not in FIELD_NAMES:
        raise ValueError(f"unknown input {field!r}")
    lo, hi = _bracket(field, bounds)
    if mesh < 1:
        raise ValueError("mesh must be at least 1")
    xs = [lo + (hi - lo) * i / mesh for i in range(mesh + 1)]
    fs = [
        None if (e := _equity_with(inputs, field, x, objective)) is None else e - target_equity
        for x in xs
    ]
    valid = [f for f in fs if f is not None]
    if len(valid) >= 2 and max(valid) - min(valid) <= tolerance * max(1.0, abs(target_equity)):
        raise NoSolutionError(
            f"equity does not depend on {field} in [{lo}, {hi}] "
            f"(it is {valid[0] + target_equity:,.0f} on the whole mesh)"
        )
    roots: list[float] = []
    prev: tuple[float, float] | None = None
    for x, f in zip(xs, fs, strict=True):
        if f is None:
            prev = None
            continue
        if f == 0:
            roots.append(x)
        elif prev is not None and (prev[1] < 0) != (f < 0):
            roots.append(
                _bisect(
                    inputs,
                    field,
                    target_equity,
                    prev[0],
                    x,
                    prev[1],
                    objective=objective,
                    tolerance=tolerance,
                    max_iter=max_iter,
                )
            )
        prev = (x, f)
    if not roots:
        span = (
            f"(equity ranges {min(valid) + target_equity:,.0f} to "
            f"{max(valid) + target_equity:,.0f} on the mesh)"
            if valid
            else "(no valid inputs in the bracket)"
        )
        raise NoSolutionError(f"no {field} in [{lo}, {hi}] gives equity {target_equity:,.0f} {span}")
    current = getattr(inputs, field)
    anchor = float(current) if current is not None else roots[0]
    return min(roots, key=lambda r: abs(r - anchor))


_GRID_SCHEMA_TAIL = {
    "terminal_revenue": pl.Float64,
    "revenue_cagr": pl.Float64,
    "solved": pl.Boolean,
}


def _typed_axis(name: str, values: list[float]) -> list[float]:
    """Grid values as the input takes them; a count of years (:data:`INTEGER_FIELDS`) must be
    whole and becomes an integer."""
    if name not in INTEGER_FIELDS:
        return list(values)
    if not all(float(v).is_integer() for v in values):
        raise ValueError(f"{name!r} counts years, so its grid values must be whole numbers")
    return [int(v) for v in values]


def implied_grid(
    inputs: DcfInputs,
    *,
    target_equity: float,
    solve_for: str,
    rows: tuple[str, list[float]],
    cols: tuple[str, list[float]],
    bounds: tuple[float, float] | None = None,
) -> pl.DataFrame:
    """Solve for ``solve_for`` at every combination of two other inputs.

    Returns a long frame: ``[row_field, col_field, solve_for, terminal_revenue,
    revenue_cagr, solved]`` where ``solved`` is False (and the numbers null) wherever
    the bracket holds no solution or the cell's inputs are invalid together (for example
    a cost of capital at or below terminal growth).
    """
    row_field, row_values = rows
    col_field, col_values = cols
    # Checked before any cell: the per-cell ValueError below means "no solution here", so a
    # mistake in the grid itself must not reach it.
    for name in (row_field, col_field, solve_for):
        if name not in FIELD_NAMES:
            raise ValueError(unknown_input_message(name))
    for name in (row_field, col_field):
        if name not in SCALAR_FIELDS:
            raise ValueError(f"{name!r} is a schedule, not a single-number input")
    if len({row_field, col_field, solve_for}) != 3:
        raise ValueError("rows, cols and solve_for must be three different inputs")
    _bracket(solve_for, bounds)
    # A count of years goes on as an integer: the horizon reaches range(), which refuses 10.0
    # with a TypeError the per-cell handler would not catch.
    row_values, col_values = _typed_axis(row_field, row_values), _typed_axis(col_field, col_values)
    out = []
    for r in row_values:
        for c in col_values:
            record: dict[str, Any] = {row_field: r, col_field: c}
            try:
                base = replace(inputs, **{row_field: r, col_field: c})
                x = solve(base, target_equity=target_equity, field=solve_for, bounds=bounds)
            except ValueError:  # NoSolutionError or invalid inputs for this cell
                record.update(
                    {solve_for: None, "terminal_revenue": None, "revenue_cagr": None, "solved": False}
                )
            else:
                v = value(replace(base, **{solve_for: x}))
                record.update(
                    {
                        solve_for: x,
                        "terminal_revenue": v.terminal_revenue,
                        "revenue_cagr": v.revenue_cagr,
                        "solved": True,
                    }
                )
            out.append(record)
    schema = {row_field: pl.Float64, col_field: pl.Float64, solve_for: pl.Float64}
    schema.update(_GRID_SCHEMA_TAIL)
    return pl.DataFrame(out, schema=schema)


def scenario_table(inputs: DcfInputs, scenarios: dict[str, dict[str, Any]]) -> pl.DataFrame:
    """Forward values for named scenarios, each a dict of input overrides on ``inputs``.

    Columns: scenario, every single-number :class:`DcfInputs` field
    (:data:`SCALAR_FIELDS`; the commitments schedules are left out so the table stays
    flat enough for a CSV), and every :class:`Valuation` field. ``compute_ratio`` and
    ``target_compute_ratio`` are Float64 even when no case sets them.
    """
    rows = []
    for name, overrides in scenarios.items():
        unknown = set(overrides) - FIELD_NAMES
        if unknown:
            raise ValueError(f"scenario {name!r} overrides unknown inputs: {sorted(unknown)}")
        case = replace(inputs, **overrides)
        row: dict[str, Any] = {"scenario": name}
        row.update({field: getattr(case, field) for field in SCALAR_FIELDS})
        row.update(value(case).as_dict())
        rows.append(row)
    if not rows:
        # typed empty frame with the same columns a populated table would have
        template: dict[str, Any] = {"scenario": ""}
        template.update({field: getattr(inputs, field) for field in SCALAR_FIELDS})
        template.update(value(inputs).as_dict())
        return pl.DataFrame([template], schema_overrides=_RATIO_SCHEMA).clear()
    return pl.DataFrame(rows, schema_overrides=_RATIO_SCHEMA)


#: Optional ratio inputs that would otherwise come out as a Null column when unset.
_RATIO_SCHEMA: dict[str, pl.DataType] = {
    "compute_ratio": pl.Float64,
    "target_compute_ratio": pl.Float64,
}


@dataclass(frozen=True)
class EventTree:
    """A one-off event at ``event_year`` with named branches, for scenario analysis.

    ``probability`` is the chance the event happens at all; ``branches`` maps a branch
    name to its conditional probability (the branch probabilities sum to one) and the
    input overrides that describe it. Each branch runs with ``shock_year`` set to
    ``event_year``, so its ``shock_*`` deltas apply from that year on. The no-event
    branch is the unchanged inputs.
    """

    event_year: int
    probability: float
    branches: dict[str, tuple[float, dict[str, Any]]]

    #: Outcome labels the tree writes itself; a branch may not reuse them.
    RESERVED_NAMES = frozenset({"no event", "probability weighted"})

    def __post_init__(self) -> None:
        if not 0 <= self.probability <= 1:
            raise ValueError("event probability must be between 0 and 1")
        if not self.branches:
            raise ValueError("an event tree needs at least one branch")
        clash = sorted(set(self.branches) & self.RESERVED_NAMES)
        if clash:
            raise ValueError(f"branch names {clash} are reserved for the tree's own outcomes")
        total = sum(p for p, _ in self.branches.values())
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"branch probabilities must sum to 1, got {total}")
        for name, (p, overrides) in self.branches.items():
            if not 0 <= p <= 1:
                raise ValueError(f"branch {name!r} probability must be between 0 and 1")
            unknown = set(overrides) - FIELD_NAMES
            if unknown:
                raise ValueError(f"branch {name!r} overrides unknown inputs: {sorted(unknown)}")

    def branch_inputs(self, inputs: DcfInputs) -> dict[str, tuple[float, DcfInputs]]:
        """Unconditional probability and inputs for the no-event case and every branch."""
        out = {"no event": (1 - self.probability, inputs)}
        for name, (p, overrides) in self.branches.items():
            out[name] = (
                self.probability * p,
                replace(inputs, shock_year=self.event_year, **overrides),
            )
        return out


def event_tree_table(inputs: DcfInputs, tree: EventTree) -> pl.DataFrame:
    """One row per outcome with its probability and valuation, plus a weighted row.

    Columns: scenario, probability, equity_value, per_share, terminal_revenue,
    revenue_cagr, terminal_margin, target_margin. The last row, ``probability
    weighted``, carries the expected equity value and the probability-weighted
    terminal revenue and CAGR.
    """
    rows = []
    for name, (p, case) in tree.branch_inputs(inputs).items():
        v = value(case)
        rows.append(
            {
                "scenario": name,
                "probability": p,
                "equity_value": v.equity_value,
                "per_share": v.per_share,
                "terminal_revenue": v.terminal_revenue,
                "revenue_cagr": v.revenue_cagr,
                "terminal_margin": v.terminal_margin,
                "target_margin": case.target_margin
                + case._shock(case.horizon, case.shock_margin_delta),
            }
        )
    weighted = {
        "scenario": "probability weighted",
        "probability": 1.0,
        "equity_value": sum(r["probability"] * r["equity_value"] for r in rows),
        "per_share": None
        if inputs.shares is None
        else sum(r["probability"] * r["per_share"] for r in rows),
        "terminal_revenue": sum(r["probability"] * r["terminal_revenue"] for r in rows),
        "revenue_cagr": sum(r["probability"] * r["revenue_cagr"] for r in rows),
        "terminal_margin": sum(r["probability"] * r["terminal_margin"] for r in rows),
        "target_margin": sum(r["probability"] * r["target_margin"] for r in rows),
    }
    rows.append(weighted)
    return pl.DataFrame(rows)


def weighted_equity(inputs: DcfInputs, tree: EventTree) -> float:
    """Probability-weighted equity value over the tree (a solver objective)."""
    return sum(p * value(case).equity_value for p, case in tree.branch_inputs(inputs).values())


#: Label of the weighted-average row that :func:`weighted_scenarios` appends.
EXPECTED_VALUE = "expected value"


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Weights scaled to sum to one; negative or all-zero weights are errors."""
    if any(w < 0 for w in weights.values()):
        raise ValueError("scenario weights must be non-negative")
    total = sum(weights.values())
    if total <= 0:
        raise ValueError("scenario weights must sum to more than zero")
    return {k: w / total for k, w in weights.items()}


def weighted_scenarios(
    inputs: DcfInputs, scenarios: dict[str, dict[str, Any]], weights: dict[str, float]
) -> pl.DataFrame:
    """Scenario values with normalized weights and an ``expected value`` row.

    ``weights`` names scenarios in ``scenarios``; a scenario missing from ``weights``
    weighs zero and an unknown name is an error. Columns match
    :func:`event_tree_table`: scenario, probability (the weight), equity_value,
    per_share, terminal_revenue, revenue_cagr, terminal_margin, target_margin.
    """
    unknown = set(weights) - set(scenarios)
    if unknown:
        raise ValueError(f"weights name unknown scenarios: {sorted(unknown)}")
    norm = normalize_weights(weights)
    rows = []
    for name, overrides in scenarios.items():
        case = replace(inputs, **overrides)
        v = value(case)
        rows.append(
            {
                "scenario": name,
                "probability": norm.get(name, 0.0),
                "equity_value": v.equity_value,
                "per_share": v.per_share,
                "terminal_revenue": v.terminal_revenue,
                "revenue_cagr": v.revenue_cagr,
                "terminal_margin": v.terminal_margin,
                "target_margin": case.target_margin,
            }
        )
    expected: dict[str, Any] = {"scenario": EXPECTED_VALUE, "probability": 1.0}
    for col in (
        "equity_value",
        "per_share",
        "terminal_revenue",
        "revenue_cagr",
        "terminal_margin",
        "target_margin",
    ):
        vals = [(r["probability"], r[col]) for r in rows]
        expected[col] = None if any(x is None for _, x in vals) else sum(p * x for p, x in vals)
    rows.append(expected)
    return pl.DataFrame(rows)


#: Quantile rows of :func:`scenario_distribution`, in order, with their probability level.
DISTRIBUTION_QUANTILES: tuple[tuple[str, float], ...] = (
    ("p10", 0.10),
    ("median", 0.50),
    ("p90", 0.90),
)


def _lower_quantile(pairs: list[tuple[float, float]], q: float) -> float:
    """Smallest value at which the cumulative weight reaches ``q``.

    ``pairs`` holds (value, weight) with weights that sum to one. The comparison allows
    1e-12 of rounding so weights such as 0.2 + 0.3 still reach 0.5.
    """
    ordered = sorted(pairs)
    cumulative = 0.0
    for x, w in ordered:
        cumulative += w
        if cumulative >= q - 1e-12:
            return x
    return ordered[-1][0]


def _distribution_stats(pairs: list[tuple[float, float]]) -> dict[str, float]:
    """Mean, the :data:`DISTRIBUTION_QUANTILES` and the standard deviation of ``pairs``."""
    mean = sum(w * x for x, w in pairs)
    variance = sum(w * (x - mean) ** 2 for x, w in pairs)
    stats = {"mean": mean}
    stats.update({label: _lower_quantile(pairs, q) for label, q in DISTRIBUTION_QUANTILES})
    stats["std"] = math.sqrt(variance)
    return stats


def scenario_distribution(
    weighted: pl.DataFrame, *, market: Mapping[str, float] | None = None
) -> pl.DataFrame:
    """Summary statistics of the weighted scenario values, treated as a discrete distribution.

    ``weighted`` is :func:`weighted_scenarios` output. The ``expected value`` row is
    dropped and the remaining weights are renormalized, w_i = p_i / sum_j p_j; scenarios
    with zero weight carry no probability and are left out. With x_i a scenario's
    equity value (or value per share):

    - mean = sum_i w_i x_i, the expected value;
    - std = sqrt(sum_i w_i (x_i - mean)^2), the population standard deviation around
      the weighted mean;
    - p10, median, p90: the lower quantile, the smallest x_k whose cumulative weight
      sum_{i: x_i <= x_k} w_i reaches q (0.10, 0.50, 0.90). No interpolation: every
      quantile is one of the scenario values;
    - ``P(above <label>)``, one row per ``market`` value m: sum_{i: x_i > m} w_i, the
      weight of the scenarios whose equity value is strictly above m.

    Columns: statistic, equity_value, per_share, probability. The money rows (mean to
    std) leave ``probability`` null and the ``P(above ...)`` rows leave the money columns
    null. ``per_share`` is null throughout when any weighted scenario has no value per
    share (no share count). The regulation event tree is not part of this set; see
    :func:`event_tree_table`.
    """
    rows = weighted.filter(pl.col("scenario") != EXPECTED_VALUE)
    raw = rows.get_column("probability").to_list()
    if any(p is None or p < 0 for p in raw):
        raise ValueError("scenario weights must be non-negative")
    total = sum(raw)
    if total <= 0:
        raise ValueError("scenario weights must sum to more than zero")
    equity = rows.get_column("equity_value").to_list()
    per_share = (
        rows.get_column("per_share").to_list()
        if "per_share" in rows.columns
        else [None] * rows.height
    )
    kept = [(e, s, p / total) for e, s, p in zip(equity, per_share, raw, strict=True) if p > 0]
    equity_stats = _distribution_stats([(e, w) for e, _, w in kept])
    share_stats = (
        None
        if any(s is None for _, s, _ in kept)
        else _distribution_stats([(s, w) for _, s, w in kept])
    )
    out: list[dict[str, Any]] = [
        {
            "statistic": label,
            "equity_value": x,
            "per_share": None if share_stats is None else share_stats[label],
            "probability": None,
        }
        for label, x in equity_stats.items()
    ]
    for label, m in (market or {}).items():
        out.append(
            {
                "statistic": f"P(above {label})",
                "equity_value": None,
                "per_share": None,
                "probability": float(sum(w for e, _, w in kept if e > m)),
            }
        )
    schema = {
        "statistic": pl.String,
        "equity_value": pl.Float64,
        "per_share": pl.Float64,
        "probability": pl.Float64,
    }
    return pl.DataFrame(out, schema=schema)


def weighted_scenario_equity(
    inputs: DcfInputs,
    scenarios: dict[str, dict[str, Any]],
    weights: dict[str, float],
    *,
    shift_from: DcfInputs | None = None,
    shift_field: str = "high_growth",
) -> float:
    """Weight-averaged equity value over the scenarios (a solver objective).

    When solving for ``shift_field`` against this objective, pass the unsolved inputs
    as ``shift_from``: a scenario that pins ``shift_field`` in its overrides is then
    moved by the same amount as ``inputs`` moved from ``shift_from``, so every scenario
    shifts together and the solve has something to move. Without ``shift_from`` the
    overrides apply as written.
    """
    norm = normalize_weights(weights)
    delta = 0.0
    if shift_from is not None:
        delta = getattr(inputs, shift_field) - getattr(shift_from, shift_field)
    total = 0.0
    for name, w in norm.items():
        overrides = dict(scenarios[name])
        if delta and shift_field in overrides:
            overrides[shift_field] = overrides[shift_field] + delta
        total += w * value(replace(inputs, **overrides)).equity_value
    return total
