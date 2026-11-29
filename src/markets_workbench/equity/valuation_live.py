"""What-if overrides on a valuation file for the workbench Valuation page.

The page moves the FCFF inputs without editing the file. Each per-year input
(:data:`PATH_FIELDS`: revenue growth, EBIT margin, tax rate, capex, D&A and working
capital as shares of revenue) can be replaced by a full path built from a shape of
:mod:`markets_workbench.equity.paths`, and the number of explicit years by ``horizon``; a
path the file lists is resampled to a new horizon. A scenario that sets its own path
keeps its spread over the base year by year, so the bull and bear cases move with the
base. A plain number for a per-year input is still read as a year-1 value and applied as
a shift to the whole path. WACC, terminal growth and the exit EV/EBITDA multiple replace
the ``[dcf]`` value, as does sales to capital when the file reinvests by it; a scenario
that sets its own keeps it. :func:`cautions` names a result that must not be read as a
price target (:func:`is_price`). :func:`defaults` gives the
file's values for the sliders, :func:`path_defaults` the shape of each path,
:func:`changes` keeps the moved inputs, :func:`apply` returns the config to run, and
:func:`headline` picks the page's target by lens. A rate change dated to a calendar year
(the page's tax rate increase) travels as its own input, :data:`STEP_FIELD`, because a
date is not a shape: :func:`apply` lays it over ``[dcf]`` and over each scenario by that
scenario's own model years (:func:`step_up`, with each year's share from
:func:`year_shares`). Pure; no I/O.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

import polars as pl

from markets_workbench.equity import paths as ps
from markets_workbench.equity import valuation as v
from markets_workbench.equity import valuation_config as vc

#: The per-year FCFF inputs, each replaceable by a full path.
PATH_FIELDS: tuple[str, ...] = tuple(v._FCFF_PATHS)
#: The live input for a tax rate rise dated to a calendar day: ``(rise, effective date)``.
STEP_FIELD = "tax_rate_step"
#: The inputs the page can move.
LIVE_FIELDS: tuple[str, ...] = (
    *PATH_FIELDS,
    "horizon",
    "sales_to_capital",
    "wacc",
    "terminal_growth",
    "exit_ev_ebitda",
    STEP_FIELD,
)
#: Models read as cross-checks under an insurer lens, where residual income leads.
FCFF_MODELS: tuple[str, ...] = ("fcff_gordon", "fcff_exit", "scenario_target")
#: The page's target, first model present wins.
_PRIMARY: dict[str, tuple[str, ...]] = {
    "corporate": ("scenario_target", "fcff_gordon"),
    "insurer": ("residual_income", "scenario_target", "fcff_gordon"),
}
#: Rounding of the exit multiple the Gordon value implies, when it seeds the slider.
EXIT_DIGITS = 1
#: Lowest exit multiple the slider is seeded at. The model needs a positive multiple, and
#: an implied multiple near zero (a terminal cash flow near zero) would round to 0.0x.
EXIT_FLOOR = 0.5
#: Most calendar years :func:`step_years` offers for the start of a dated rate change.
STEP_YEAR_LIMIT = 10
_TOLERANCE = 1e-12


def _is_scalar(value: Any) -> bool:
    return isinstance(value, int | float)


def first_year(value: Any) -> float:
    """The year-1 value of a per-year input: the scalar, or the first item of the path."""
    if _is_scalar(value):
        return float(value)
    return float(value[0])


def _shift(value: Any, shift: float) -> Any:
    """``value`` moved by ``shift``: a scalar plus the shift, or every year of a path."""
    if _is_scalar(value):
        return float(value) + shift
    return tuple(float(x) + shift for x in value)


def _at(value: Any, years: int) -> Any:
    """A per-year input at ``years`` explicit years: a scalar as it is, a path resampled."""
    return float(value) if _is_scalar(value) else ps.resample(value, years)


def _path(value: Any, years: int) -> tuple[float, ...]:
    """A per-year input as one value per year: a scalar repeated, a path resampled."""
    return (float(value),) * years if _is_scalar(value) else ps.resample(value, years)


def is_insurer(config: vc.ValuationConfig) -> bool:
    return config.company.lens in vc.INSURER_LENSES


def exit_available(config: vc.ValuationConfig) -> bool:
    """An exit multiple needs EBITDA, so ``[dcf]`` must set ``da_pct_revenue``."""
    return "da_pct_revenue" in config.dcf


def file_horizon(config: vc.ValuationConfig) -> int:
    """The explicit years of the file's ``[dcf]``: its horizon, else the length of its paths."""
    return config.fcff_inputs().years


def file_values(config: vc.ValuationConfig, base: vc.ValuationRun) -> dict[str, float | None]:
    """The file's value for each slider, as run (``base`` is ``run(config)``).

    Revenue growth and EBIT margin are the year-1 values. WACC is the ``[dcf]`` value
    when set, else the ``[wacc]`` result. The exit multiple is None when the file sets
    none. ``horizon`` is the number of explicit years. ``sales_to_capital`` is None
    when the file reinvests by ``capex_pct_revenue`` instead.
    """
    exit_multiple = config.dcf.get("exit_ev_ebitda")
    return {
        "revenue_growth": first_year(config.dcf["revenue_growth"]),
        "ebit_margin": first_year(config.dcf["ebit_margin"]),
        "horizon": base.inputs.years,
        "sales_to_capital": (
            float(config.dcf["sales_to_capital"]) if "sales_to_capital" in config.dcf else None
        ),
        "wacc": base.inputs.wacc,
        "terminal_growth": float(config.dcf["terminal_growth"]),
        "exit_ev_ebitda": None if exit_multiple is None else float(exit_multiple),
    }


def implied_exit(base: vc.ValuationRun) -> float | None:
    """The exit multiple the Gordon value implies, rounded to :data:`EXIT_DIGITS`.

    None when the run has no finite implied multiple.
    """
    implied = base.fcff.implied_exit_multiple
    if implied is None or not math.isfinite(implied):
        return None
    return round(implied, EXIT_DIGITS)


def defaults(config: vc.ValuationConfig, base: vc.ValuationRun) -> dict[str, float | None]:
    """Slider starting values: :func:`file_values`, with an exit multiple filled in.

    When the file sets no exit multiple but has ``da_pct_revenue``, the slider starts at
    :func:`implied_exit`, where the two terminal methods agree, or at :data:`EXIT_FLOOR`
    when that is lower. None when no exit multiple can be used.
    """
    out = file_values(config, base)
    if out["exit_ev_ebitda"] is None and exit_available(config):
        implied = implied_exit(base)
        if implied is not None:
            out["exit_ev_ebitda"] = max(implied, EXIT_FLOOR)
    return out


def path_defaults(config: vc.ValuationConfig) -> dict[str, ps.PathSpec | None]:
    """The shape of each of :data:`PATH_FIELDS` as the file holds it.

    The shape table the file wrote (``config.dcf_shapes``) when it used one, else
    :func:`markets_workbench.equity.paths.describe` of the number or list; None for a field
    ``[dcf]`` does not set (capex in sales-to-capital mode, for example).
    """
    out: dict[str, ps.PathSpec | None] = {}
    for name in PATH_FIELDS:
        if name in config.dcf_shapes:
            out[name] = config.dcf_shapes[name]
        elif name in config.dcf:
            out[name] = ps.describe(config.dcf[name])
        else:
            out[name] = None
    return out


def file_path(config: vc.ValuationConfig, name: str, years: int) -> tuple[float, ...] | None:
    """The file's ``[dcf]`` path for ``name`` over ``years`` explicit years.

    A number repeats and a listed path is resampled; None when ``[dcf]`` does not set
    the field.
    """
    value = config.dcf.get(name)
    return None if value is None else _path(value, years)


def valuation_date(config: vc.ValuationConfig) -> date | None:
    """The date the model years count from: ``[company]`` as_of, else the price date.

    None when the file gives neither as an ISO date (YYYY-MM-DD).
    """
    for text in (config.company.as_of, config.market.price_date):
        if not text:
            continue
        try:
            return date.fromisoformat(str(text))
        except ValueError:
            continue
    return None


def _plus_years(day: date, years: int) -> date:
    """``day`` moved on by whole years; 29 February lands on 28 February off a leap year."""
    try:
        return day.replace(year=day.year + years)
    except ValueError:
        return day.replace(year=day.year + years, day=28)


def year_shares(start: date, effective: date, years: int) -> tuple[float, ...]:
    """The share of each model year that falls on or after ``effective``.

    Model year t (1 to ``years``) is the twelve months from ``start`` plus t - 1 years:
    the periods the discounting counts from the valuation date. A year that ends on or
    before ``effective`` is 0, one that opens on or after it is 1, and the year that
    straddles it takes its days from ``effective`` on over the days in the year. US tax
    law prorates a rate change inside a tax year by days in the same way (Internal
    Revenue Code section 15).
    """
    out = []
    for t in range(years):
        opens, closes = _plus_years(start, t), _plus_years(start, t + 1)
        share = (closes - effective).days / (closes - opens).days
        out.append(min(max(share, 0.0), 1.0))
    return tuple(out)


def step_years(start: date, years: int) -> tuple[int, ...]:
    """Calendar years a rate change can start in, on 1 January, and reach the final year whole.

    From the year after ``start`` through the year the final model year opens in, capped
    at :data:`STEP_YEAR_LIMIT` years. The final model year then carries the full change,
    so the terminal value, which reads the final year's rate, carries it too. Empty for
    a one-year horizon.
    """
    last = _plus_years(start, years - 1).year
    return tuple(range(start.year + 1, min(last, start.year + STEP_YEAR_LIMIT) + 1))


def step_up(path: Sequence[float], rise: float, shares: Sequence[float]) -> tuple[float, ...]:
    """``path`` with ``rise`` added to each year in proportion to that year's share.

    ``shares`` comes from :func:`year_shares`, one per year of ``path``; a different
    length is a ValueError. A rate of 21% with a rise of 0.03 and shares (0, 0.5, 1)
    becomes (21%, 22.5%, 24%).
    """
    return tuple(float(x) + rise * s for x, s in zip(path, shares, strict=True))


def _step(value: Any) -> tuple[float, date]:
    """A :data:`STEP_FIELD` value as ``(rise, effective date)``; the date may be ISO text."""
    try:
        rise, effective = value
        day = effective if isinstance(effective, date) else date.fromisoformat(str(effective))
        return float(rise), day
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{STEP_FIELD} must be (rise, date), got {value!r}") from exc


def _lay_step(
    config: vc.ValuationConfig,
    dcf: dict[str, Any],
    moved: dict[str, dict[str, Any]],
    own: Mapping[str, int],
    years: int,
    value: Any,
) -> None:
    """Add a dated tax rate rise to ``dcf`` and the scenario tables, in place.

    The rise is a calendar event, so each table takes it over its own model years:
    ``[dcf]`` over ``years``, a scenario over ``own[key]``. A scenario that inherits the
    rate but runs its own horizon gets an explicit path, because the ``[dcf]`` path is
    the wrong length for it; one on the base horizon keeps inheriting.
    """
    rise, effective = _step(value)
    start = valuation_date(config)
    if start is None:
        raise ValueError(
            f"{STEP_FIELD} needs a dated file: set as_of in [company] or price_date in [market]"
        )
    if "tax_rate" not in dcf:
        raise ValueError(f"{STEP_FIELD} needs tax_rate in [dcf]")
    before = dcf["tax_rate"]

    def stepped(rate: Any, n: int) -> tuple[float, ...]:
        return step_up(_path(rate, n), rise, year_shares(start, effective, n))

    dcf["tax_rate"] = stepped(before, years)
    for key, table in moved.items():
        if "tax_rate" in table:
            table["tax_rate"] = stepped(table["tax_rate"], own[key])
        elif own[key] != years:
            table["tax_rate"] = stepped(before, own[key])


def _horizon(value: Any) -> int:
    if isinstance(value, bool) or not _is_scalar(value) or int(value) != value or value < 1:
        raise ValueError("horizon must be a whole number of at least 1")
    return int(value)


def changes(
    config: vc.ValuationConfig, base: vc.ValuationRun, values: Mapping[str, Any]
) -> tuple[tuple[str, Any], ...]:
    """The live values that differ from the file, as sorted ``(field, value)`` pairs.

    Hashable, so it can key a cache. A per-year input given as a path counts when it
    differs from the file's path at the live horizon (the file's own path resampled is
    no change); given as a number it counts when it differs from the file's year-1
    value. ``horizon`` counts when it differs from the file's. An exit multiple counts
    only when :func:`exit_available`; with no exit multiple in the file any value is a
    change. Sales to capital counts only when the file sets it. A dated rise
    (:data:`STEP_FIELD`) counts when it is not zero and is kept as ``(rise, ISO date)``.
    A value of None is skipped.
    """
    unknown = sorted(set(values) - set(LIVE_FIELDS))
    if unknown:
        raise ValueError(f"unknown live inputs {unknown}; allowed: {list(LIVE_FIELDS)}")
    file = file_values(config, base)
    years = _horizon(values["horizon"]) if values.get("horizon") is not None else file["horizon"]
    out: list[tuple[str, Any]] = []
    for name, value in values.items():
        if value is None or (name == "exit_ev_ebitda" and not exit_available(config)):
            continue
        if name == "sales_to_capital" and name not in config.dcf:
            continue
        if name == STEP_FIELD:
            rise, effective = _step(value)
            if abs(rise) > _TOLERANCE:
                out.append((name, (rise, effective.isoformat())))
        elif name == "horizon":
            if years != file["horizon"]:
                out.append((name, years))
        elif name in PATH_FIELDS and not _is_scalar(value):
            new = tuple(float(x) for x in value)
            old = config.dcf.get(name)
            same = (
                old is not None
                and len(new) == years
                and all(abs(a - b) <= _TOLERANCE for a, b in zip(new, _path(old, years), strict=True))
            )
            if not same:
                out.append((name, new))
        else:
            before = first_year(config.dcf[name]) if name in PATH_FIELDS else file[name]
            if before is None or abs(float(value) - before) > _TOLERANCE:
                out.append((name, float(value)))
    return tuple(sorted(out, key=lambda pair: pair[0]))


def apply(config: vc.ValuationConfig, overrides: Mapping[str, Any]) -> vc.ValuationConfig:
    """``config`` with live ``overrides`` (field to value) applied.

    ``horizon`` sets the explicit years; every path the file lists, in ``[dcf]`` and in
    the scenarios, is resampled to it (:func:`markets_workbench.equity.paths.resample`); a
    scenario that sets its own horizon keeps it. A per-year input given as a path (one
    value per live year) replaces the ``[dcf]`` path; given as a number it shifts the
    path by (number - file year-1 value). Either way each scenario that sets the same
    input keeps its spread: new scenario value = new base + (old scenario - old base),
    year by year. The other fields replace the ``[dcf]`` value. A dated rise
    (:data:`STEP_FIELD`, ``(rise, effective date)``) is added last, to the ``[dcf]`` tax
    path and to every scenario over that scenario's own model years, so it lands on the
    same calendar date whatever the horizon; it needs a dated file
    (:func:`valuation_date`). Inputs are validated when
    :func:`markets_workbench.equity.valuation_config.run` builds them, so an impossible
    combination (terminal growth at or above WACC) raises ValueError there.
    """
    unknown = sorted(set(overrides) - set(LIVE_FIELDS))
    if unknown:
        raise ValueError(f"unknown live inputs {unknown}; allowed: {list(LIVE_FIELDS)}")
    file_years = file_horizon(config)
    years = _horizon(overrides["horizon"]) if "horizon" in overrides else file_years
    dcf = {k: (_at(val, years) if k in PATH_FIELDS else val) for k, val in config.dcf.items()}
    if years != file_years:
        dcf["horizon"] = years
    own = {key: int(s.overrides.get("horizon", years)) for key, s in config.scenarios.items()}
    moved = {
        key: {k: (_at(val, own[key]) if k in PATH_FIELDS else val) for k, val in s.overrides.items()}
        for key, s in config.scenarios.items()
    }
    for name, value in overrides.items():
        if name in ("horizon", STEP_FIELD):
            continue
        if name not in PATH_FIELDS:
            if name == "sales_to_capital" and name not in config.dcf:
                raise ValueError(
                    "sales_to_capital is not set in [dcf]; the file reinvests by capex_pct_revenue"
                )
            dcf[name] = float(value)
            continue
        old = config.dcf.get(name)
        if _is_scalar(value):
            if old is None:
                raise ValueError(f"{name} is not set in [dcf]; give a path, not a year-1 value")
            new: Any = _shift(_at(old, years), float(value) - first_year(old))
        else:
            new = tuple(float(x) for x in value)
            if len(new) != years:
                raise ValueError(f"{name} has {len(new)} values but the horizon is {years} years")
        dcf[name] = new
        if old is None:
            continue
        for key, table in moved.items():
            if name not in table:
                continue
            n = own[key]
            delta = [b - a for a, b in zip(_path(old, n), _path(new, n), strict=True)]
            current = table[name]
            if _is_scalar(current) and max(delta) - min(delta) <= _TOLERANCE:
                table[name] = float(current) + delta[0]
            else:
                table[name] = tuple(c + d for c, d in zip(_path(current, n), delta, strict=True))
    if STEP_FIELD in overrides:
        _lay_step(config, dcf, moved, own, years, overrides[STEP_FIELD])
    scenarios = {key: replace(s, overrides=moved[key]) for key, s in config.scenarios.items()}
    return replace(config, dcf=dcf, scenarios=scenarios)


def grid_base(inputs: Any, field: str) -> float | None:
    """The point on a grid axis that matches ``inputs``: the value, or a path's mean.

    A grid sets a flat rate every year, and the scaffold centers its revenue growth axis
    on the mean of the seeded path, so a per-year path compares by its mean. None when
    the input is not set.
    """
    value = getattr(inputs, field)
    if value is None:
        return None
    if isinstance(value, int | float):
        return float(value)
    return sum(value) / len(value)


def run_live(
    config: vc.ValuationConfig,
    overrides: Mapping[str, float] | tuple[tuple[str, float], ...] = (),
    peers: pl.DataFrame | None = None,
) -> vc.ValuationRun:
    """:func:`~markets_workbench.equity.valuation_config.run` on ``apply(config, overrides)``."""
    return vc.run(apply(config, dict(overrides)), peers)


@dataclass(frozen=True)
class Headline:
    """The page's target: the model it comes from, dollars per share, and upside."""

    model: str
    value: float
    upside: float


def ordered_summary(result: vc.ValuationRun) -> pl.DataFrame:
    """``result.summary()`` with the lens's primary model first.

    Under an insurer lens residual income leads and the FCFF rows follow the other
    models; a corporate summary keeps the library order.
    """
    summary = result.summary()
    if not is_insurer(result.config):
        return summary
    rank = {"residual_income": 0, **{m: 2 for m in FCFF_MODELS}}
    return (
        summary.with_columns(
            pl.col("model").replace_strict(rank, default=1, return_dtype=pl.Int64).alias("_rank")
        )
        .sort("_rank", maintain_order=True)
        .drop("_rank")
    )


def headline(result: vc.ValuationRun) -> Headline | None:
    """The target the page leads with.

    Corporate lens: the probability-weighted scenario target, else the FCFF Gordon value
    per share. Insurer lenses: residual income per share first, since FCFF is only a
    cross-check for an insurer. None when no model has a value.
    """
    summary = result.summary()
    present = {
        model: (value, upside)
        for model, value, upside in summary.select(
            "model", "value_per_share", "upside_vs_price"
        ).rows()
    }
    for model in _PRIMARY["insurer" if is_insurer(result.config) else "corporate"]:
        if model in present:
            value, upside = present[model]
            return Headline(model=model, value=value, upside=upside)
    return None


def price_to_book(result: vc.ValuationRun) -> float | None:
    """Market price to book: price x shares / ``[residual_income]`` book value.

    None without a residual income table.
    """
    if result.residual_income is None:
        return None
    market = result.config.market
    return market.price * market.shares / result.residual_income.book_value


def is_price(top: Headline | None) -> bool:
    """True when the headline can be read as a price target: a value above zero."""
    return top is not None and top.value > 0


def _dollars(value: float) -> str:
    return f"{'-' if value < 0 else ''}${abs(value):,.2f}"


def cautions(result: vc.ValuationRun) -> tuple[str, ...]:
    """Plain warnings about a result that must not be read at face value.

    - The headline value is at or below zero (:func:`is_price` is false): an equity value
      below zero is not a price a share can trade at, so the exports print "n/m" for the
      target and the upside.
    - Outside the insurer lenses, the terminal-year free cash flow is at or below zero:
      the Gordon terminal value is then negative and no exit multiple is implied.

    Empty when neither holds.
    """
    out: list[str] = []
    top = headline(result)
    if top is not None and not is_price(top):
        out.append(
            f"The model value is {_dollars(top.value)} a share, at or below zero. That is "
            "not a price target: on these assumptions the cash the business consumes "
            "outweighs the present value of what it later returns. Review the margin path, "
            "the reinvestment input and the horizon before reading the upside."
        )
    terminal = result.fcff.terminal_fcff
    if not is_insurer(result.config) and terminal is not None and terminal <= 0:
        out.append(
            "Free cash flow in the terminal year is at or below zero, so the Gordon terminal "
            "value is negative and no exit multiple is implied."
        )
    return tuple(out)
