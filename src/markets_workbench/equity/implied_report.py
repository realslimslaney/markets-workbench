"""Run a reverse-DCF config end to end: TOML in, tables and an HTML report out.

``workspace/implied/<name>.toml`` holds the inputs (see
``examples/workspace/implied/`` for the layout). :func:`load_config` parses it, :func:`run` produces the grids, scenario
table, the price-implied cases and, when the file sets weights, the weighted scenarios
and their distribution (with a ``[commitments]`` table also the overlay, the operating
statements and the debt-like comparison), and :func:`write_report` saves CSVs plus a
single HTML file under ``.data/equity/implied/`` (tables inline; the charts load
plotly.js from the CDN, so they need a connection).
"""

from __future__ import annotations

import dataclasses
import html
import math
import numbers
import tomllib
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import plotly.io as pio
import polars as pl

from markets_workbench.equity import commitments as cm
from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity.filenames import file_stem

_MARKET_META = {"price", "price_date", "label"}

#: Keys a ``[commitments]`` table may hold; anything else is an error.
_COMMITMENTS_KEYS = frozenset(
    {
        "file",
        "compute_ratio",
        "target_compute_ratio",
        "conditional_weight",
        "stated_total_usd_m",
        "stated_conditional_usd_m",
        "tolerance_usd_m",
        "in_value",
        "discount_rate",
        "capital_floor",
    }
)

#: Model inputs a ``[commitments]`` table sets on the ``[base]`` inputs (the first five
#: unless it says ``in_value = false``, ``committed_capital`` when it says
#: ``capital_floor = true``); ``[base]`` may not set them as well.
LIFTED_INPUTS: tuple[str, ...] = (
    "compute_ratio",
    "target_compute_ratio",
    "conditional_weight",
    "committed_firm",
    "committed_conditional",
    "committed_capital",
)

#: Keys a ``[funding]`` table may hold, and keys of each ``[[funding.offerings]]`` entry.
_FUNDING_KEYS = frozenset(
    {
        "minimum_cash",
        "cash_yield",
        "cost_of_debt",
        "debt_share",
        "debt_cap",
        "auto_fund",
        "auto_discount",
        "issue_cost",
        "offerings",
    }
)
_OFFERING_KEYS = frozenset({"year", "amount", "basis", "discount", "price", "label"})

#: Label of the price x shares target when ``[market]`` sets no ``label``.
DEFAULT_MARKET_LABEL = "Market cap"

#: Optional string keys of a ``[scenarios.<name>]`` table that annotate it and are not
#: model inputs: a one-sentence ``description`` and a ``source`` (a filing or article).
SCENARIO_META = frozenset({"description", "source"})

#: Scenario names the outputs write themselves: the weighted-average row, and the
#: price-implied cases, named "implied at <market label>".
RESERVED_SCENARIO_NAME = im.EXPECTED_VALUE
RESERVED_SCENARIO_PREFIX = "implied at"


@dataclass(frozen=True)
class CommitmentsConfig:
    """A config's ``[commitments]`` table with its schedule loaded.

    ``rows`` is the validated research CSV, ``schedule`` the same dollars by model year,
    and the three ratios are the config's compute settings. With ``in_value`` (the
    default) :func:`load_config` sets them and the schedule on the ``[base]`` inputs, so
    the take-or-pay shortfall is inside every value; without it they feed
    :func:`markets_workbench.equity.commitments.overlay` only. ``discount_rate`` is the
    debt-like rate of :func:`markets_workbench.equity.implied.commitment_claim`, or None.
    With ``capital_floor`` :func:`load_config` sets the schedule's ``capital`` tuple on the
    ``[base]`` inputs as ``committed_capital``, so each year's reinvestment is at least the
    committed capital; it does not depend on ``in_value``.
    """

    path: Path
    rows: pl.DataFrame
    schedule: cm.Schedule
    compute_ratio: float
    target_compute_ratio: float | None = None
    conditional_weight: float = 1.0
    in_value: bool = True
    discount_rate: float | None = None
    capital_floor: bool = False


#: A config's ``[funding]`` table, parsed by :func:`funding_from_dict` straight into
#: :class:`markets_workbench.equity.funding.FundingInputs`, which validates every value.
FundingConfig = fd.FundingInputs


@dataclass(frozen=True)
class ImpliedConfig:
    """Parsed reverse-DCF config.

    ``market_label`` names the price x shares target in ``market`` (``[market] label``,
    default "Market cap"); a ``price`` override appends " at $<price>" to it.
    ``scenarios`` holds each scenario's input overrides only; ``scenario_notes`` maps a
    scenario name to the :data:`SCENARIO_META` keys its table sets (``description``,
    ``source``), and leaves out scenarios that set neither. ``funding`` is the
    ``[funding]`` table, or None without one.
    """

    ticker: str
    name: str
    as_of: str
    source: str
    base: im.DcfInputs
    market: dict[str, float]
    price: float | None
    price_date: str | None
    grids: list[dict[str, Any]]
    scenarios: dict[str, dict[str, Any]]
    tree: im.EventTree | None = None
    weights: dict[str, float] | None = None
    market_label: str = DEFAULT_MARKET_LABEL
    scenario_notes: dict[str, dict[str, str]] = dataclasses.field(default_factory=dict)
    commitments: CommitmentsConfig | None = None
    funding: FundingConfig | None = None

    @property
    def base_year(self) -> int | None:
        """Calendar year of the base period, from ``as_of``; None if it is not a date."""
        try:
            return int(self.as_of[:4])
        except (TypeError, ValueError):
            return None


#: Damodaran's post; the model structure follows it and every output credits it.
DAMODARAN_URL = "https://pages.stern.nyu.edu/~adamodar/"
DAMODARAN_CITATION = (
    "Model structure after Aswath Damodaran's approach to valuing young, high-growth "
    "companies. Implementation, inversion and scenario extensions are the author's; not "
    "reviewed or endorsed by Professor Damodaran."
)
METHODOLOGY_PATH = Path(__file__).resolve().parents[3] / "docs/explanation/methodology.md"


def tree_from_dict(raw: dict[str, Any]) -> im.EventTree:
    """Build an :class:`EventTree` from a ``[regulation]`` table.

    Layout: ``event_year``, ``probability``, and ``branches.<name>`` tables each holding a
    conditional ``probability`` plus input overrides.
    """
    branches = {}
    for name, spec in raw.get("branches", {}).items():
        spec = dict(spec)
        p = float(spec.pop("probability"))
        branches[name] = (p, spec)
    return im.EventTree(
        event_year=int(raw["event_year"]), probability=float(raw["probability"]), branches=branches
    )


#: Keys of a ``[commitments]`` table that hold numbers (:func:`_commitments_number`).
_COMMITMENTS_NUMBERS: tuple[str, ...] = (
    "compute_ratio",
    "target_compute_ratio",
    "conditional_weight",
    "stated_total_usd_m",
    "stated_conditional_usd_m",
    "tolerance_usd_m",
    "discount_rate",
)


def _commitments_number(path: Path, raw: dict[str, Any], key: str) -> float | None:
    """``raw[key]`` as a float, or None when the table leaves the key out.

    Only a TOML integer or float is a number here. ``float()`` would take ``true`` as 1,
    ``false`` as 0 and ``"0.5"`` as 0.5, and would reject ``"abc"`` with no file named,
    so a bool, a string or anything else raises ValueError naming the file, the table and
    the key. ``inf`` and ``nan`` are rejected too.
    """
    if key not in raw:
        return None
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(
            f"{path}: [commitments] {key} must be a number, not {type(value).__name__} {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{path}: [commitments] {key} must be finite, not {value!r}")
    return number


def commitments_from_dict(
    path: Path, raw: dict[str, Any], *, ticker: str, base_year: int | None
) -> CommitmentsConfig:
    """Build a :class:`CommitmentsConfig` from a ``[commitments]`` table.

    ``file`` names a CSV in the ``research`` folder beside the config's folder
    (``<config dir>/../research/<file>``). ``compute_ratio`` is compute cost as a share of
    revenue in the base period, ``target_compute_ratio`` (optional) where it converges
    over the margin years, both in [0, 1], and ``conditional_weight`` (default 1, in
    [0, 1]) the share of the conditional rows' dollars counted (inside the take-or-pay
    test, so a weight strictly between 0 and 1 gives a lower bound on their expected
    cost). ``stated_total_usd_m`` and ``stated_conditional_usd_m`` are the totals the
    filing states; the rows must add up to them, within ``tolerance_usd_m`` (optional,
    millions of dollars) when it is set and within 0.1% of each stated total when it is
    not. ``in_value`` (default true) puts the take-or-pay shortfall inside the value;
    false keeps the overlay beside it. ``discount_rate`` (optional) is the debt-like rate
    for :func:`markets_workbench.equity.implied.commitment_claim`, above 0 and below 1.
    Leaving it out is the way to have no comparison: a rate of zero or below is an error
    rather than a silent switch-off, because it is not a borrowing rate and is far more
    likely a slip (``false`` written for "off" reads as 0) than an intended input.
    ``capital_floor`` (default false) floors each year's reinvestment at the capital rows
    (finance leases).

    Every key in :data:`_COMMITMENTS_NUMBERS` must be a TOML number (integer or float):
    ``true``, ``false`` and strings, numeric or not, raise ValueError naming the file, the
    table and the key. ``in_value`` and ``capital_floor`` must be TOML booleans (``1``,
    ``0`` and ``"true"`` are errors, named the same way). Unknown keys are an error. When
    ``<TICKER>_sources.csv`` sits in the same folder, every ``source_id`` must be in it.
    """
    unknown = sorted(set(raw) - _COMMITMENTS_KEYS)
    if unknown:
        raise ValueError(f"{path}: [commitments] has unknown keys {unknown}")
    for key in ("file", "compute_ratio", "stated_total_usd_m"):
        if key not in raw:
            raise ValueError(f"{path}: [commitments] needs {key}")
    if base_year is None:
        raise ValueError(f"{path}: [commitments] needs [company] as_of to be a date")
    number = {key: _commitments_number(path, raw, key) for key in _COMMITMENTS_NUMBERS}
    for key in ("compute_ratio", "target_compute_ratio"):
        if number[key] is not None and not 0 <= number[key] <= 1:
            raise ValueError(f"{path}: [commitments] {key} must be between 0 and 1")
    weight = 1.0 if number["conditional_weight"] is None else number["conditional_weight"]
    if not 0 <= weight <= 1:
        raise ValueError(f"{path}: [commitments] conditional_weight must be between 0 and 1")
    in_value = raw.get("in_value", True)
    if not isinstance(in_value, bool):
        raise ValueError(f"{path}: [commitments] in_value must be true or false")
    capital_floor = raw.get("capital_floor", False)
    if not isinstance(capital_floor, bool):
        raise ValueError(f"{path}: [commitments] capital_floor must be true or false")
    rate = number["discount_rate"]
    if rate is not None and not 0 < rate < 1:
        raise ValueError(
            f"{path}: [commitments] discount_rate must be above 0 and below 1, not {rate!r}; "
            "leave the key out for no debt-like comparison"
        )
    research = path.resolve().parent.parent / "research"
    csv_path = research / str(raw["file"])
    sources_path = research / f"{ticker.upper()}_sources.csv"
    source_ids = None
    if sources_path.exists():
        ids = pl.read_csv(sources_path, infer_schema=False).get_column("source_id")
        source_ids = set(ids.drop_nulls().to_list())
    try:
        rows = cm.load(csv_path, source_ids=source_ids)
        cm.reconcile(
            rows,
            stated_total_usd_m=number["stated_total_usd_m"],
            stated_conditional_usd_m=number["stated_conditional_usd_m"],
            tolerance_usd_m=number["tolerance_usd_m"],
        )
    except (FileNotFoundError, ValueError) as exc:
        raise ValueError(f"{path}: [commitments] {exc}") from exc
    return CommitmentsConfig(
        path=csv_path,
        rows=rows,
        schedule=cm.schedule(rows, base_year=base_year),
        compute_ratio=number["compute_ratio"],
        target_compute_ratio=number["target_compute_ratio"],
        conditional_weight=weight,
        in_value=in_value,
        discount_rate=rate,
        capital_floor=capital_floor,
    )


def funding_from_dict(path: Path, raw: dict[str, Any]) -> FundingConfig:
    """Build the :class:`markets_workbench.equity.funding.FundingInputs` of a ``[funding]``
    table.

    Keys: ``minimum_cash``, ``debt_cap`` (dollars), ``cash_yield``, ``cost_of_debt``,
    ``debt_share``, ``auto_discount``, ``issue_cost`` (decimals), ``auto_fund`` (true or
    false) and ``[[funding.offerings]]`` entries with ``year`` (calendar), ``amount``
    (dollars), ``basis`` (``model`` or ``fixed``), ``discount``, ``price`` and ``label``.
    Every key is optional and defaults to the placeholder value of ``FundingInputs`` and
    ``Offering``. Unknown keys are an error, as is any value those classes reject: as in
    ``[commitments]``, a number must be a finite TOML integer or float (``true``,
    ``false`` and strings are errors, not read as 1, 0 or a number), ``auto_fund`` a TOML
    boolean and an offering's ``year`` a TOML integer. The message names the file, the
    table (or the offering entry) and the key.
    """
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: [funding] must be a table")
    unknown = sorted(set(raw) - _FUNDING_KEYS)
    if unknown:
        raise ValueError(f"{path}: [funding] has unknown keys {unknown}")
    settings = {k: v for k, v in raw.items() if k != "offerings"}
    entries = raw.get("offerings", [])
    if not isinstance(entries, list):
        raise ValueError(f"{path}: [funding] offerings must be [[funding.offerings]] tables")
    offerings = []
    for i, entry in enumerate(entries, start=1):
        if not isinstance(entry, dict):
            raise ValueError(f"{path}: [[funding.offerings]] entry {i} must be a table")
        bad = sorted(set(entry) - _OFFERING_KEYS)
        if bad:
            raise ValueError(f"{path}: [[funding.offerings]] entry {i} has unknown keys {bad}")
        for key in ("year", "amount"):
            if key not in entry:
                raise ValueError(f"{path}: [[funding.offerings]] entry {i} needs {key}")
        try:
            offerings.append(fd.Offering(**entry))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{path}: [[funding.offerings]] entry {i}: {exc}") from exc
    try:
        return fd.FundingInputs(**settings, offerings=tuple(offerings))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: [funding] {exc}") from exc


def _scenarios_from_dict(
    path: Path, raw: dict[str, Any]
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, str]]]:
    """Split ``[scenarios.<name>]`` tables into input overrides and their notes.

    The :data:`SCENARIO_META` keys come out here, before anything applies the overrides
    (``dataclasses.replace`` and :func:`~markets_workbench.equity.implied.scenario_table`
    reject keys that are not inputs). A blank note is dropped. Names the outputs write
    themselves (``expected value``, ``implied at ...``) are rejected.
    """
    scenarios: dict[str, dict[str, Any]] = {}
    notes: dict[str, dict[str, str]] = {}
    for name, spec in raw.items():
        if name == RESERVED_SCENARIO_NAME or name.startswith(RESERVED_SCENARIO_PREFIX):
            raise ValueError(
                f"{path}: scenario name {name!r} is reserved: {RESERVED_SCENARIO_NAME!r} and "
                f"names starting {RESERVED_SCENARIO_PREFIX!r} label rows the report adds itself"
            )
        if not isinstance(spec, dict):
            raise ValueError(f"{path}: [scenarios.{name}] must be a table of input overrides")
        overrides = dict(spec)
        meta: dict[str, str] = {}
        for key in ("description", "source"):
            if key not in overrides:
                continue
            text = overrides.pop(key)
            if not isinstance(text, str):
                raise ValueError(f"{path}: [scenarios.{name}] {key} must be a string")
            if text.strip():
                meta[key] = text.strip()
        scenarios[name] = overrides
        if meta:
            notes[name] = meta
    return scenarios, notes


def _grids_from_list(path: Path, raw: Any) -> list[dict[str, Any]]:
    """``[[grids]]`` checked the way the report solves them, so a mistake names itself.

    Each grid solves for one of :data:`implied.SOLVE_BOUNDS` across two other single-number
    inputs, each ``{ field = "...", values = [...] }`` with at least one number.
    """
    if not isinstance(raw, list) or not all(isinstance(spec, dict) for spec in raw):
        raise ValueError(f"{path}: grids must be an array of tables ([[grids]])")
    for i, spec in enumerate(raw, start=1):
        where = f"{path}: [[grids]] entry {i}"
        solve_for = spec.get("solve_for")
        if solve_for not in im.SOLVE_BOUNDS:
            raise ValueError(
                f"{where}: solve_for must be one of {', '.join(im.SOLVE_BOUNDS)}, not {solve_for!r}"
            )
        used = [solve_for]
        for axis in ("rows", "cols"):
            table = spec.get(axis)
            if not isinstance(table, dict) or "field" not in table or "values" not in table:
                raise ValueError(f'{where}: {axis} must be {{ field = "...", values = [...] }}')
            field, values = table["field"], table["values"]
            if field not in im.FIELD_NAMES:
                raise ValueError(f"{where}: {axis} field {im.unknown_input_message(field)}")
            if field not in im.SCALAR_FIELDS:
                raise ValueError(f"{where}: {axis} field {field!r} is a schedule, not a number")
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(v, numbers.Real) and not isinstance(v, bool) for v in values)
            ):
                raise ValueError(f"{where}: {axis} values must be a list of at least one number")
            if field in im.INTEGER_FIELDS and not all(float(v).is_integer() for v in values):
                raise ValueError(f"{where}: {axis} field {field!r} counts years, so whole numbers")
            used.append(field)
        if len(set(used)) != 3:
            raise ValueError(f"{where}: rows, cols and solve_for must be three different inputs")
    return list(raw)


def load_config(path: Path, *, price: float | None = None) -> ImpliedConfig:
    """Parse a config file. ``price`` overrides the file's price (and the target it implies).

    ``[market]`` holds ``label = equity value`` pairs plus optional ``price``,
    ``price_date`` and ``label``. With a price and ``[base] shares`` the price x shares
    target comes first, named by ``label`` (default "Market cap"), so a target built from
    a share count of another date can say so. Each ``[scenarios.<name>]`` table holds
    input overrides plus the optional ``description`` and ``source`` strings, which go to
    :attr:`ImpliedConfig.scenario_notes`. A ``[commitments]`` table sets
    :data:`LIFTED_INPUTS` on the ``[base]`` inputs (the compute settings and the operating
    schedule unless it says ``in_value = false``, the capital rows as ``committed_capital``
    when it says ``capital_floor = true``), so ``[base]`` may not set any of them too. A
    ``[funding]`` table (:func:`funding_from_dict`) needs ``[base] shares``. A ``[base]``
    key that is not an input stops the load, naming the nearest input, and so does a
    ``[[grids]]`` entry the report could not solve (:func:`_grids_from_list`).
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    company = raw["company"]
    unknown = [key for key in raw["base"] if key not in im.FIELD_NAMES]
    if unknown:
        raise ValueError(
            f"{path}: [base] " + "; ".join(im.unknown_input_message(key) for key in unknown)
        )
    if "commitments" in raw:
        clash = sorted(set(raw["base"]) & set(LIFTED_INPUTS))
        if clash:
            raise ValueError(
                f"{path}: [base] sets {clash}, which the [commitments] table sets; "
                "keep them in [commitments] only"
            )
    base = im.inputs_from_dict(raw["base"])
    tree = tree_from_dict(raw["regulation"]) if "regulation" in raw else None
    weights = {k: float(v) for k, v in raw.get("weights", {}).items()} or None
    market_raw = dict(raw.get("market", {}))
    file_price = market_raw.pop("price", None)
    price_date = market_raw.pop("price_date", None)
    market_label = str(market_raw.pop("label", DEFAULT_MARKET_LABEL)).strip()
    if not market_label:
        raise ValueError(f"{path}: [market] label must not be empty")
    market = {k: float(v) for k, v in market_raw.items() if k not in _MARKET_META}
    use_price = price if price is not None else file_price
    if use_price is not None and base.shares:
        label = market_label if price is None else f"{market_label} at ${price:,.2f}"
        if label in market:
            raise ValueError(f"{path}: [market] label {label!r} repeats a [market] entry")
        market = {label: float(use_price) * base.shares, **market}
    scenarios, scenario_notes = _scenarios_from_dict(path, raw.get("scenarios", {}))
    as_of = str(company.get("as_of", ""))
    commitments = None
    if "commitments" in raw:
        try:
            base_year = int(as_of[:4])
        except ValueError:
            base_year = None
        commitments = commitments_from_dict(
            path, raw["commitments"], ticker=company["ticker"], base_year=base_year
        )
        if commitments.in_value:
            try:
                base = cm.with_schedule(
                    base,
                    commitments.schedule,
                    compute_ratio=commitments.compute_ratio,
                    target_compute_ratio=commitments.target_compute_ratio,
                    conditional_weight=commitments.conditional_weight,
                )
            except ValueError as exc:
                raise ValueError(f"{path}: [commitments] {exc}") from exc
        if commitments.capital_floor:
            base = replace(base, committed_capital=commitments.schedule.capital)
    funding = None
    if "funding" in raw:
        funding = funding_from_dict(path, raw["funding"])
        if not base.shares:
            raise ValueError(f"{path}: [funding] needs [base] shares to count new shares")
        if not as_of[:4].isdigit():
            raise ValueError(f"{path}: [funding] needs [company] as_of to be a date")
        first, last = int(as_of[:4]) + 1, int(as_of[:4]) + base.horizon
        outside = sorted({o.year for o in funding.offerings if not first <= o.year <= last})
        if outside:
            raise ValueError(
                f"{path}: [[funding.offerings]] years {outside} are outside the projection "
                f"({first} to {last})"
            )
    return ImpliedConfig(
        ticker=company["ticker"],
        name=company.get("name", company["ticker"]),
        as_of=as_of,
        source=company.get("source", "user"),
        base=base,
        market=market,
        price=use_price,
        price_date=None if price is not None else price_date,
        grids=_grids_from_list(path, raw.get("grids", [])),
        scenarios=scenarios,
        tree=tree,
        weights=weights,
        market_label=market_label,
        scenario_notes=scenario_notes,
        commitments=commitments,
        funding=funding,
    )


@dataclass(frozen=True)
class ImpliedResult:
    """Everything :func:`run` produces.

    ``distribution`` is :func:`~markets_workbench.equity.implied.scenario_distribution` of
    ``weighted`` against the market values; both are None when the config sets no weights.
    ``commitments`` is :func:`commitments_table`, or None without a ``[commitments]`` table.
    ``statements`` is :func:`statements_table` and ``claim`` the debt-like comparison of
    the ``[base]`` inputs; both need the commitments in the value, and ``claim`` a
    ``discount_rate``. ``funding`` is :func:`funding_table` and ``funding_summary`` the
    summary of the ``[base]`` inputs' plan; both need a ``[funding]`` table.
    """

    config: ImpliedConfig
    implied: pl.DataFrame
    grids: list[tuple[dict[str, Any], str, pl.DataFrame]]
    scenarios: pl.DataFrame
    scenario_inputs: dict[str, dict[str, Any]]
    projections: pl.DataFrame
    tree: pl.DataFrame | None = None
    tree_implied: pl.DataFrame | None = None
    weighted: pl.DataFrame | None = None
    weighted_implied: pl.DataFrame | None = None
    distribution: pl.DataFrame | None = None
    commitments: pl.DataFrame | None = None
    statements: pl.DataFrame | None = None
    claim: im.CommitmentClaim | None = None
    funding: pl.DataFrame | None = None
    funding_summary: fd.FundingSummary | None = None


def tree_implied_table(
    base: im.DcfInputs, tree: im.EventTree, market: dict[str, float]
) -> pl.DataFrame:
    """Growth that each market value implies once the event tree is counted.

    Columns: market, equity_value, implied_high_growth, weighted_equity_at_base.
    """
    rows = []
    for label, equity in market.items():
        try:
            g = im.solve(
                base,
                target_equity=equity,
                field="high_growth",
                objective=lambda i: im.weighted_equity(i, tree),
            )
        except im.NoSolutionError:
            g = None
        rows.append(
            {
                "market": label,
                "equity_value": equity,
                "implied_high_growth": g,
                "weighted_equity_at_base": im.weighted_equity(base, tree),
            }
        )
    return pl.DataFrame(rows)


def _implied_against(
    base: im.DcfInputs, market: dict[str, float], objective: im.Objective
) -> pl.DataFrame:
    """Growth each market value implies against ``objective`` (a weighted value).

    Columns: market, equity_value, implied_high_growth, objective_at_base.
    """
    rows = []
    at_base = objective(base)
    for label, equity in market.items():
        try:
            g = im.solve(base, target_equity=equity, field="high_growth", objective=objective)
        except im.NoSolutionError:
            g = None
        rows.append(
            {
                "market": label,
                "equity_value": equity,
                "implied_high_growth": g,
                "objective_at_base": at_base,
            }
        )
    return pl.DataFrame(rows)


#: The case :func:`commitments_table` adds for the ``[base]`` inputs of the file.
BASE_INPUTS = "base inputs"


def commitments_table(
    base: im.DcfInputs, commitments: CommitmentsConfig, scenarios: dict[str, dict[str, Any]]
) -> pl.DataFrame:
    """The commitments overlay for the ``[base]`` inputs and for every scenario.

    Columns: scenario, then :data:`markets_workbench.equity.commitments.OVERLAY_SCHEMA`. The
    first case is the ``[base]`` table as written, named :data:`BASE_INPUTS`; each
    scenario follows on its own revenue path. The committed dollars are the same in
    every case unless a scenario sets its own ``conditional_weight``. A case whose inputs
    carry the commitments reads the valuation's own split. Otherwise (``in_value =
    false``) each of ``compute_ratio``, ``target_compute_ratio`` and
    ``conditional_weight`` is the scenario's override when it sets one and the table's
    when it does not; the inputs' own defaults are never read, because nothing was lifted
    onto them.
    """
    frames = []
    for name, overrides in {BASE_INPUTS: {}, **scenarios}.items():
        case = replace(base, **overrides)
        if case.carries_commitments:
            frame = cm.overlay(case, commitments.schedule)
        else:
            settings = {
                key: overrides.get(key, getattr(commitments, key))
                for key in ("compute_ratio", "target_compute_ratio", "conditional_weight")
            }
            frame = cm.overlay(case, commitments.schedule, **settings)
        frames.append(frame.with_columns(pl.lit(name).alias("scenario")))
    return pl.concat(frames).select("scenario", pl.exclude("scenario"))


def statements_table(base: im.DcfInputs, scenarios: dict[str, dict[str, Any]]) -> pl.DataFrame:
    """:func:`markets_workbench.equity.implied.statements` for the ``[base]`` inputs and every
    scenario.

    Columns: scenario, then :data:`markets_workbench.equity.implied.STATEMENT_SCHEMA`. The
    first case is named :data:`BASE_INPUTS`, as in :func:`commitments_table`.
    """
    frames = [
        im.statements(replace(base, **overrides)).with_columns(pl.lit(name).alias("scenario"))
        for name, overrides in {BASE_INPUTS: {}, **scenarios}.items()
    ]
    return pl.concat(frames).select("scenario", pl.exclude("scenario"))


def funding_table(
    base: im.DcfInputs,
    funding: FundingConfig,
    scenarios: dict[str, dict[str, Any]],
    *,
    base_year: int,
    price: float | None = None,
) -> pl.DataFrame:
    """:func:`markets_workbench.equity.funding.funding_plan` for the ``[base]`` inputs and every
    scenario, each on its own cash flows with the same funding settings.

    Columns: scenario, then :data:`markets_workbench.equity.funding.FUNDING_SCHEMA`. The first
    case is named :data:`BASE_INPUTS`, as in :func:`commitments_table`.
    """
    frames = [
        fd.funding_plan(
            replace(base, **overrides), funding, base_year=base_year, price=price
        ).frame.with_columns(pl.lit(name).alias("scenario"))
        for name, overrides in {BASE_INPUTS: {}, **scenarios}.items()
    ]
    return pl.concat(frames).select("scenario", pl.exclude("scenario"))


def claim_table(
    claim: im.CommitmentClaim, *, discount_rate: float, shares: float | None
) -> pl.DataFrame:
    """The debt-like comparison as two rows: commitments inside operating costs, then as debt.

    Columns: treatment, discounted_at, pv_committed, equity_value, per_share (null
    without a share count), then on the debt row only (null on the first) equity_change
    (the claim's ``adjustment``) and its split, rate_effect and failure_effect.
    """
    rows = [
        ("inside operating costs", "model cost of capital", claim.pv_at_cost_of_capital,
         claim.equity_operating, None, None, None),
        ("as debt", f"{discount_rate:.2%}", claim.pv_at_discount_rate, claim.equity_debt_like,
         claim.adjustment, claim.rate_effect, claim.failure_effect),
    ]  # fmt: skip
    return pl.DataFrame(
        [
            {
                "treatment": treatment,
                "discounted_at": rate,
                "pv_committed": pv,
                "equity_value": equity,
                "per_share": None if not shares else equity / shares,
                "equity_change": change,
                "rate_effect": from_rate,
                "failure_effect": from_failure,
            }
            for treatment, rate, pv, equity, change, from_rate, from_failure in rows
        ],
        schema={
            "treatment": pl.String,
            "discounted_at": pl.String,
            "pv_committed": pl.Float64,
            "equity_value": pl.Float64,
            "per_share": pl.Float64,
            "equity_change": pl.Float64,
            "rate_effect": pl.Float64,
            "failure_effect": pl.Float64,
        },
    )


def claim_scope(inputs: im.DcfInputs, commitments: CommitmentsConfig) -> dict[str, float]:
    """Undiscounted dollar totals that say what the debt-like comparison covers.

    ``claimed``: the operating commitments ``inputs`` carry, firm plus weighted
    conditional over every model year, which is what
    :func:`markets_workbench.equity.implied.commitment_claim` revalues. ``aggregate``: every
    row of the research file, the filing's total. ``capital``: the finance-lease and
    other capital rows after the base year, which the comparison does not revalue (with
    ``capital_floor`` they floor reinvestment instead).
    """
    return {
        "claimed": sum(inputs.committed(t) for t in range(1, inputs.schedule_years + 1)),
        "aggregate": float(commitments.rows.get_column("amount_usd_m").sum()) * 1e6,
        "capital": float(sum(commitments.schedule.capital)),
    }


def run(config: ImpliedConfig) -> ImpliedResult:
    """Solve the implied inputs for each market value, the grids, and the scenarios."""
    base = config.base
    implied_rows = []
    implied_cases: dict[str, dict[str, Any]] = {}
    for label, equity in config.market.items():
        row: dict[str, Any] = {"market": label, "equity_value": equity}
        for field in ("high_growth", "target_margin", "cost_of_capital"):
            try:
                x = im.solve(base, target_equity=equity, field=field)
            except im.NoSolutionError:
                x = None
            row[f"implied_{field}"] = x
        if row["implied_high_growth"] is not None:
            v = im.value(replace(base, high_growth=row["implied_high_growth"]))
            row["implied_revenue_cagr"] = v.revenue_cagr
            row["implied_terminal_revenue"] = v.terminal_revenue
            implied_cases[f"implied at {label}"] = {"high_growth": row["implied_high_growth"]}
        else:
            row["implied_revenue_cagr"] = None
            row["implied_terminal_revenue"] = None
        implied_rows.append(row)
    implied = pl.DataFrame(implied_rows)

    grids = []
    for spec in config.grids:
        for label, equity in config.market.items():
            frame = im.implied_grid(
                base,
                target_equity=equity,
                solve_for=spec["solve_for"],
                rows=(spec["rows"]["field"], [float(v) for v in spec["rows"]["values"]]),
                cols=(spec["cols"]["field"], [float(v) for v in spec["cols"]["values"]]),
            )
            grids.append((spec, label, frame))

    scenario_inputs = {**config.scenarios, **implied_cases}
    scenarios = im.scenario_table(base, scenario_inputs)
    frames = [
        im.project(replace(base, **overrides)).with_columns(pl.lit(name).alias("scenario"))
        for name, overrides in scenario_inputs.items()
    ]
    if frames:
        projections = pl.concat(frames).select("scenario", pl.exclude("scenario"))
    else:
        projections = im.project(base).clear().with_columns(pl.lit("").alias("scenario"))
        projections = projections.select("scenario", pl.exclude("scenario"))
    weighted = weighted_implied = distribution = None
    if config.weights:
        weighted = im.weighted_scenarios(base, config.scenarios, config.weights)
        distribution = im.scenario_distribution(weighted, market=config.market)
        weighted_implied = _implied_against(
            base,
            config.market,
            lambda i: im.weighted_scenario_equity(
                i, config.scenarios, config.weights, shift_from=base
            ),
        )
    tree = tree_implied = None
    if config.tree is not None:
        tree = im.event_tree_table(base, config.tree)
        tree_implied = tree_implied_table(base, config.tree, config.market)
    commitments = statements = claim = None
    if config.commitments is not None:
        if BASE_INPUTS in scenario_inputs:
            raise ValueError(f"scenario name {BASE_INPUTS!r} is reserved for the commitments table")
        commitments = commitments_table(base, config.commitments, scenario_inputs)
        if config.commitments.in_value:
            statements = statements_table(base, scenario_inputs)
            if config.commitments.discount_rate is not None:
                claim = im.commitment_claim(base, discount_rate=config.commitments.discount_rate)
    funding = funding_summary = None
    if config.funding is not None and config.base_year is not None:
        if BASE_INPUTS in scenario_inputs:
            raise ValueError(f"scenario name {BASE_INPUTS!r} is reserved for the funding table")
        funding = funding_table(
            base,
            config.funding,
            scenario_inputs,
            base_year=config.base_year,
            price=config.price,
        )
        funding_summary = fd.funding_plan(
            base, config.funding, base_year=config.base_year, price=config.price
        ).summary
    return ImpliedResult(
        config,
        implied,
        grids,
        scenarios,
        scenario_inputs,
        projections,
        tree,
        tree_implied,
        weighted,
        weighted_implied,
        distribution,
        commitments,
        statements,
        claim,
        funding,
        funding_summary,
    )


def _distribution_line(row: dict[str, Any]) -> str:
    """One distribution row as text: a money statistic or a probability."""
    if row["probability"] is not None:
        return f"{row['statistic']}: {row['probability']:.0%}"
    text = f"{row['statistic']}: {charts.money(row['equity_value'])}"
    if row["per_share"] is not None:
        text += f" (${row['per_share']:,.2f} per share)"
    return text


def summary_lines(result: ImpliedResult) -> list[str]:
    """Plain-text summary for the terminal."""
    cfg = result.config
    lines = [f"{cfg.name} ({cfg.ticker}), base revenue {charts.money(cfg.base.revenue)}"]
    for row in result.implied.iter_rows(named=True):
        g = row["implied_high_growth"]
        if g is None:
            lines.append(f"  {row['market']} {charts.money(row['equity_value'])}: no solution")
            continue
        lines.append(
            f"  {row['market']} {charts.money(row['equity_value'])}: {g:.1%} growth for "
            f"{cfg.base.high_years} years, {row['implied_revenue_cagr']:.1%} 10-year CAGR, "
            f"year-10 revenue {charts.money(row['implied_terminal_revenue'])}"
        )
    lines.append("  scenarios:")
    for row in result.scenarios.iter_rows(named=True):
        lines.append(
            f"    {row['scenario']}: {charts.money(row['equity_value'])} "
            f"(year-10 revenue {charts.money(row['terminal_revenue'])}, "
            f"margin {row['terminal_margin']:.0%})"
        )
    if result.weighted is not None:
        lines.append("  weighted scenarios:")
        for row in result.weighted.iter_rows(named=True):
            lines.append(
                f"    {row['scenario']} (w={row['probability']:.0%}): "
                f"{charts.money(row['equity_value'])}"
            )
        weighted_implied = (
            result.weighted_implied if result.weighted_implied is not None else pl.DataFrame()
        )
        for row in weighted_implied.iter_rows(named=True):
            g = row["implied_high_growth"]
            lines.append(
                f"    growth implied by {row['market']} against the expected value: "
                + ("no solution" if g is None else f"{g:.1%}")
            )
        if result.distribution is not None:
            lines.append("  distribution of the weighted scenarios:")
            for row in result.distribution.iter_rows(named=True):
                lines.append(f"    {_distribution_line(row)}")
    if result.tree is not None and cfg.tree is not None:
        lines.append(f"  regulation shock in year {cfg.tree.event_year}:")
        for row in result.tree.iter_rows(named=True):
            lines.append(
                f"    {row['scenario']} (p={row['probability']:.0%}): "
                f"{charts.money(row['equity_value'])}"
            )
        tree_implied = result.tree_implied if result.tree_implied is not None else pl.DataFrame()
        for row in tree_implied.iter_rows(named=True):
            g = row["implied_high_growth"]
            lines.append(
                f"    growth implied by {row['market']} with the tree counted: "
                + ("no solution" if g is None else f"{g:.1%}")
            )
    notes = commitment_lines(result)
    if notes:
        lines.append("  compute commitments:")
        lines.extend(f"    {note}" for note in notes)
    notes = funding_lines(result)
    if notes:
        lines.append("  funding and dilution:")
        lines.extend(f"    {note}" for note in notes)
    return lines


def _md_to_html(text: str) -> str:
    """Minimal Markdown (headings, paragraphs, bullets, links, bold, italics) to HTML."""
    import re

    def inline(s: str) -> str:
        s = html.escape(s)
        s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
        # The note escapes dollar signs (\$) so Streamlit does not read them as LaTeX.
        return s.replace("\\$", "$")

    out: list[str] = []
    para: list[str] = []
    in_list = False

    def flush() -> None:
        nonlocal para
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para = []

    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            if in_list:
                out.append("</ul>")
                in_list = False
            continue
        if stripped.startswith("#"):
            flush()
            level = len(stripped) - len(stripped.lstrip("#"))
            out.append(f"<h{level}>{inline(stripped[level:].strip())}</h{level}>")
        elif stripped.startswith("- "):
            flush()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(stripped[2:])}</li>")
        elif re.match(r"^\d+\. ", stripped):
            flush()
            if not in_list:
                out.append("<ol>")
                in_list = True
            out.append(f"<li>{inline(re.sub(r'^\d+\. ', '', stripped))}</li>")
        else:
            para.append(stripped)
    flush()
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def methodology_html() -> str:
    """The methodology note as HTML, or an empty string if the file is missing."""
    if not METHODOLOGY_PATH.exists():
        return ""
    return _md_to_html(METHODOLOGY_PATH.read_text(encoding="utf-8"))


def _figures(result: ImpliedResult) -> list[tuple[str, Any]]:
    cfg = result.config
    figs: list[tuple[str, Any]] = []
    figs.append(
        (
            "Scenarios",
            charts.scenario_ladder_figure(
                result.scenarios,
                market=cfg.market,
                title=f"{cfg.ticker}: scenario equity values against the market",
            ),
        )
    )
    # One chart draws eight paths in solid colors; past that, split the named scenarios
    # from the price-implied paths (each group keeps the base scenario for reference). A
    # group of more than eight named scenarios repeats the colors in dashed lines.
    if len(result.scenario_inputs) <= charts.MAX_SERIES:
        groups = [("Revenue paths", result.scenario_inputs)]
    else:
        named = {k: v for k, v in result.scenario_inputs.items() if k in cfg.scenarios}
        implied = {k: v for k, v in result.scenario_inputs.items() if k not in cfg.scenarios}
        first = next(iter(named), None)
        if first is not None:
            implied = {first: named[first], **implied}
        groups = [("Scenario revenue paths", named), ("Price-implied revenue paths", implied)]
    for heading, group in groups:
        figs.append(
            (
                heading,
                charts.revenue_path_figure(cfg.base, group, title=f"{cfg.ticker}: {heading.lower()}"),
            )
        )
    for spec, label, frame in result.grids:
        rf, cf = spec["rows"]["field"], spec["cols"]["field"]
        figs.append(
            (
                f"{label}: {rf} x {cf}",
                charts.implied_growth_heatmap(
                    frame,
                    row_field=rf,
                    col_field=cf,
                    base=(getattr(cfg.base, rf), getattr(cfg.base, cf)),
                    title=(
                        f"{cfg.ticker}: revenue growth implied by {label} "
                        f"({charts.money(cfg.market[label])})"
                    ),
                ),
            )
        )
    return figs


def report_html(result: ImpliedResult) -> str:
    """One HTML page: inputs, implied table, charts, scenario table.

    Tables and text are inline; the charts load plotly.js from the CDN.
    """
    cfg = result.config
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>{html.escape(cfg.ticker)} reverse DCF</title>",
        "<style>body{font-family:system-ui,sans-serif;max-width:1100px;margin:2rem auto;"
        "color:#0b0b0b;background:#fcfcfb}table{border-collapse:collapse;font-size:13px}"
        "td,th{border-bottom:1px solid #e6e5e1;padding:4px 10px;text-align:right}"
        "th:first-child,td:first-child{text-align:left}h2{margin-top:2.5rem}</style></head><body>",
        f"<h1>{html.escape(cfg.name)} ({html.escape(cfg.ticker)}): what the price implies</h1>",
        f"<p>Filing data as of {html.escape(cfg.as_of)}; source {html.escape(cfg.source)}."
        + (
            f" Price ${cfg.price:,.2f}"
            + (f" on {html.escape(cfg.price_date)}" if cfg.price_date else "")
            + "."
            if cfg.price is not None
            else ""
        )
        + "</p>",
        f"<p><i>{html.escape(DAMODARAN_CITATION)} Read his analysis at "
        f"<a href='{DAMODARAN_URL}'>{DAMODARAN_URL}</a>. The methodology and limitations are "
        "at the end of this page.</i></p>",
        "<h2>Implied inputs, one at a time</h2>",
        "<p>Each column holds every other input at its base value and solves for the one named.</p>",
        _table(
            result.implied,
            {
                "market": str,
                "equity_value": charts.money,
                "implied_high_growth": lambda v: _pct(v, 1),
                "implied_revenue_cagr": lambda v: _pct(v, 1),
                "implied_terminal_revenue": charts.money,
                "implied_target_margin": lambda v: _pct(v, 1),
                "implied_cost_of_capital": lambda v: _pct(v, 2),
            },
        ),
    ]
    plotly_loaded = False

    def plot(fig: Any) -> str:
        # The first chart on the page loads plotly.js from the CDN; the rest reuse it.
        nonlocal plotly_loaded
        out = pio.to_html(fig, full_html=False, include_plotlyjs=False if plotly_loaded else "cdn")
        plotly_loaded = True
        return out

    for heading, fig in _figures(result):
        parts.append(f"<h2>{html.escape(heading)}</h2>")
        parts.append(plot(fig))
    if result.commitments is not None and cfg.commitments is not None:
        parts.append("<h2>Compute commitments</h2>")
        parts.extend(_commitments_html(result, plot))
    if result.funding is not None and cfg.funding is not None:
        parts.append("<h2>Funding and dilution</h2>")
        parts.extend(_funding_html(result, plot))
    if result.tree is not None and cfg.tree is not None:
        year = cfg.tree.event_year
        when = f"year {year}" + (f" ({cfg.base_year + year})" if cfg.base_year else "")
        parts.append("<h2>Regulation shock</h2>")
        parts.append(
            f"<p>One event in {when} with probability {cfg.tree.probability:.0%}; branch "
            "probabilities are conditional on the event. The last row is the probability-weighted "
            "value across all outcomes.</p>"
        )
        parts.append(
            _table(
                result.tree,
                {
                    "scenario": str,
                    "probability": lambda v: _pct(v, 0),
                    "equity_value": charts.money,
                    "per_share": lambda v: "n/a" if v is None else f"${v:,.2f}",
                    "terminal_revenue": charts.money,
                    "revenue_cagr": lambda v: _pct(v, 1),
                    "terminal_margin": lambda v: _pct(v, 1),
                },
            )
        )
        if result.tree_implied is not None:
            parts.append(
                "<p>Growth in the high-growth phase that each market value implies once the tree "
                "is counted:</p>"
            )
            parts.append(
                _table(
                    result.tree_implied,
                    {
                        "market": str,
                        "equity_value": charts.money,
                        "implied_high_growth": lambda v: _pct(v, 1),
                        "weighted_equity_at_base": charts.money,
                    },
                )
            )
    if result.weighted is not None:
        parts.append("<h2>Weighted scenarios: expected value</h2>")
        parts.append(
            "<p>Weights are the author's judgment, normalized to 100%. The last row is the "
            "weighted average. Each scenario carries its own failure probability, so no "
            "separate failure scenario is weighted.</p>"
        )
        parts.append(
            _table(
                result.weighted,
                {
                    "scenario": str,
                    "probability": lambda v: _pct(v, 0),
                    "equity_value": charts.money,
                    "per_share": lambda v: "n/a" if v is None else f"${v:,.2f}",
                    "terminal_revenue": charts.money,
                    "revenue_cagr": lambda v: _pct(v, 1),
                    "terminal_margin": lambda v: _pct(v, 1),
                },
            )
        )
        if result.weighted_implied is not None:
            parts.append(
                "<p>Growth in the high-growth phase that each market value implies against the "
                "weighted scenarios:</p>"
            )
            parts.append(
                _table(
                    result.weighted_implied,
                    {
                        "market": str,
                        "equity_value": charts.money,
                        "implied_high_growth": lambda v: _pct(v, 1),
                        "objective_at_base": charts.money,
                    },
                )
            )
        if cfg.scenario_notes:
            parts.append("<h3>Scenario definitions</h3>")
            parts.append(_notes_html(cfg))
        if result.distribution is not None:
            parts.append("<h3>Distribution</h3>")
            parts.append(
                "<p>The weighted scenarios read as a discrete distribution: the mean is the "
                "expected value, the quantiles are the lower quantiles (the smallest scenario "
                "value whose cumulative weight reaches 10%, 50% or 90%), the standard deviation "
                "is taken around the weighted mean, and each P(above) row is the weight of the "
                "scenarios worth more than that market value. The regulation tree is not part "
                "of this set.</p>"
            )
            parts.append(
                plot(
                    charts.scenario_distribution_figure(
                        result.weighted,
                        market=cfg.market,
                        title=f"{cfg.ticker}: weight by scenario equity value",
                    )
                )
            )
            parts.append(
                _table(
                    result.distribution,
                    {
                        "statistic": str,
                        "equity_value": lambda v: "" if v is None else charts.money(v),
                        "per_share": lambda v: "" if v is None else f"${v:,.2f}",
                        "probability": lambda v: "" if v is None else _pct(v, 0),
                    },
                )
            )
    parts.append("<h2>Scenario table</h2>")
    parts.append(
        _table(
            result.scenarios,
            {
                "scenario": str,
                "high_growth": lambda v: _pct(v, 0),
                "high_years": str,
                "target_margin": lambda v: _pct(v, 1),
                "sales_to_capital": lambda v: f"{v:.1f}",
                "cost_of_capital": lambda v: _pct(v, 2),
                "failure_probability": lambda v: _pct(v, 0),
                "terminal_revenue": charts.money,
                "revenue_cagr": lambda v: _pct(v, 1),
                "operating_value": charts.money,
                "equity_value": charts.money,
                "per_share": lambda v: "n/a" if v is None else f"${v:,.2f}",
            },
        )
    )
    parts.append("<h2>Base inputs</h2>")
    parts.append(
        "<table><tbody>"
        + "".join(
            f"<tr><td>{html.escape(k)}</td><td>{html.escape(_input_text(v))}</td></tr>"
            for k, v in vars(cfg.base).items()
        )
        + "</tbody></table>"
    )
    method = methodology_html()
    if method:
        parts.append("<hr>")
        parts.append(method)
    parts.append("</body></html>")
    return "\n".join(parts)


#: How :func:`commitment_lines` describes each value of
#: :data:`markets_workbench.equity.commitments.TIMINGS`; every value needs a phrase.
_TIMING_PHRASES: dict[str, str] = {
    "filed": "has the years the filing gives",
    "window": "is spread evenly over an agreement window the filing gives",
    "assumed": "is placed by a stated reading of the filing",
}


def _and(parts: list[str]) -> str:
    """``a``, ``a and b`` or ``a, b and c``."""
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def commitment_lines(result: ImpliedResult) -> list[str]:
    """Plain sentences on the commitments schedule, for the terminal and the report.

    The first sentence gives the total, the conditional part and the dollars of each
    ``timing`` value that the file uses. With the commitments in the value the later
    sentences give the shortfall, the tail after the horizon, equity with and without
    the commitments, and, when the table sets a discount rate, the debt-like comparison
    with its split and its scope (:func:`claim_lines`); with ``in_value = false`` they
    say the overlay changes no value.
    """
    cfg = result.config
    if result.commitments is None or cfg.commitments is None:
        return []
    c = cfg.commitments
    sched = c.schedule

    def dollars(mask: pl.Expr | None = None) -> float:
        rows = c.rows if mask is None else c.rows.filter(mask)
        return float(rows.get_column("amount_usd_m").sum()) * 1e6

    stub = sched.stub_firm + sched.stub_conditional + sched.stub_capital
    first = result.commitments.filter(pl.col("scenario") == BASE_INPUTS)
    shortfall = float(first.get_column("shortfall").sum())
    low = first.sort("cumulative_cash").row(0, named=True)
    timing = [
        f"{charts.money(amount)} {_TIMING_PHRASES[key]}"
        for key, amount in cm.timing_totals(c.rows).items()
        if amount
    ]
    lines = [
        f"Commitments in the schedule: {charts.money(dollars())}, of which "
        f"{charts.money(dollars(pl.col('certainty') == 'conditional'))} is conditional."
        + (f" By timing, {_and(timing)}." if timing else ""),
        f"{charts.money(stub)} falls in {sched.base_year} or earlier and is outside the "
        f"projection. Conditional amounts are counted at {c.conditional_weight:.0%}.",
    ]
    lines.extend(floor_lines(cfg.base, base_year=sched.base_year))
    if not c.in_value:
        lines.append(
            "On the base inputs, committed spend exceeds the compute the revenue path needs by "
            f"{charts.money(shortfall)} over the projection, and cash after that shortfall is "
            f"lowest in {low['calendar_year']} at {charts.money(low['cumulative_cash'])}."
        )
        lines.append(
            "The overlay changes no value: with in_value = false the commitments stay inside "
            "the target margin."
            + (" The reinvestment floor above is separate and does." if c.capital_floor else "")
        )
        if c.discount_rate is not None:
            lines.append("The debt-like comparison needs the commitments in the value.")
        return lines
    base = cfg.base
    valued = im.value(base)
    without = im.value(replace(base, committed_firm=(), committed_conditional=()))
    lines.append(
        "On the base inputs, committed spend exceeds the compute the revenue path needs by "
        f"{charts.money(shortfall)} before tax over the projection. The shortfall is inside "
        "the value: operating income is revenue times the target margin less the shortfall. "
        "Cash after free cash flow, which carries the shortfall after tax, is lowest in "
        f"{low['calendar_year']} at {charts.money(low['cumulative_cash'])}."
    )
    tail = ""
    if sched.years > base.horizon:
        span = f"{sched.base_year + base.horizon + 1} to {sched.base_year + sched.years}"
        tail = (
            f"Shortfalls in the committed years after year {base.horizon} ({span}) take "
            f"{charts.money(valued.pv_tail_shortfall)} off operating value in present value"
            if valued.pv_tail_shortfall > 0
            else f"The revenue path uses all the capacity committed for {span}, so nothing is "
            "deducted after the horizon"
        ) + "; the terminal value stays on the full-use margin. "
    lines.append(
        tail + f"Equity on the base inputs is {charts.money(valued.equity_value)}, "
        f"{charts.money(without.equity_value - valued.equity_value)} less than with the "
        "commitments left out of the value."
    )
    if result.claim is not None and c.discount_rate is not None:
        lines.extend(claim_lines(result.claim, base, c))
    return lines


#: The reinvestment floor's limits, which :func:`floor_lines` and the workbench show.
FLOOR_LIMITS = (
    "Limits: the rows are gross rent excluding interest, while the model's reinvestment is "
    "net of depreciation and the GAAP operating margin already charges depreciation on the "
    "leased equipment, so the floor and the margin overlap; the excess over the model's "
    "figure earns no revenue and does not reduce later reinvestment; the lease interest is "
    "in no line of the model; the leased capacity is not netted against compute need; and "
    "the cost moves with the assumed years of the lease rows."
)


def floor_lines(inputs: im.DcfInputs, *, base_year: int) -> list[str]:
    """Three sentences on the reinvestment floor of ``inputs``: where it binds, what it adds
    and what it takes off equity; where the committed capital ends; and its limits
    (:data:`FLOOR_LIMITS`). Empty without committed capital."""
    if not inputs.committed_capital:
        return []
    excess = im.floor_excess(inputs)
    binding = [str(base_year + t) for t, x in enumerate(excess, start=1) if x > 0]
    without = im.value(replace(inputs, committed_capital=()))
    change = im.value(inputs).equity_value - without.equity_value
    if binding:
        first = (
            "Reinvestment is floored at the committed capital rows (equipment finance leases): "
            f"the floor binds in {_and(binding)}, adds {charts.money(sum(excess))} of "
            f"reinvestment over the projection and changes equity on these inputs by "
            f"{charts.money(change)}."
        )
    else:
        first = (
            "Reinvestment is floored at the committed capital rows (equipment finance leases), "
            "but the model's reinvestment is above them in every year, so the floor changes "
            "no value on these inputs."
        )
    after = inputs.capital_after_horizon
    last = base_year + inputs.horizon
    positive = [t for t, x in enumerate(inputs.committed_capital, start=1) if x > 0]
    if after > 0:
        tail = (
            f"{charts.money(after)} of capital committed after {last} changes no value: the "
            "terminal value reinvests on its own rule."
        )
    elif positive:
        tail = f"The committed capital ends in {base_year + positive[-1]}, inside the horizon."
    else:
        tail = "No capital is committed in any year."
    return [first, tail, FLOOR_LIMITS]


def _count(shares: float) -> str:
    """A share count in words: 2.35 billion, or the whole number below a billion."""
    return f"{shares / 1e9:,.2f} billion" if shares >= 1e9 else f"{shares:,.0f}"


#: Sentence on the share count that :func:`funding_lines` and the workbench both show.
NO_COMPENSATION_LEVER = (
    "No lever dilutes for stock-based compensation: the GAAP margin already charges future "
    "grants, and existing options, restricted stock units and note conversions are in the "
    "opening fully diluted share count."
)

#: Why the burn itself does not dilute value, shown by :func:`funding_lines` and the page.
BURN_IN_VALUE = (
    "The cash burn being funded is already in today's value as negative free cash flow, so "
    "funding it lowers value per share only through the issue terms and fees."
)

#: Why year-end values are not comparable across funding choices.
BORROWING_NOTE = (
    "Borrowing changes neither the cost of capital nor the failure probability, so the value "
    "per share at the horizon and the return from the price rise with the debt share at no "
    "modeled risk: they are not comparable across funding choices."
)


def funding_settings_line(funding: FundingConfig, inputs: im.DcfInputs) -> str:
    """One sentence on the cash yield and cost of debt: their values, that the defaults
    are placeholders rather than neutral settings, and the pre-tax cash yield at which the
    plan is value-consistent with the model at its initial cost of capital. At a 100% tax
    rate no pre-tax yield is, and the sentence says so."""
    r = inputs.cost_of_capital
    where = (
        f"a pre-tax yield of {r / (1 - inputs.tax_rate):.2%} at the initial {r:.2%}."
        if inputs.tax_rate < 1
        else "which no pre-tax yield does at a 100% tax rate."
    )
    return (
        f"Cash earns {funding.cash_yield:.2%} before tax and debt costs "
        f"{funding.cost_of_debt:.2%}. These are placeholders, not neutral settings: a zero "
        "cash yield is the conservative end, and the plan values cash consistently with the "
        f"model only where cash earns the cost of capital after tax, {where}"
    )


def _per_share(x: float) -> str:
    """A value per share in dollars with its sign in front: $42.10, -$1.00."""
    return f"{'-' if x < 0 else ''}${abs(x):,.2f}"


def missing_terms_line(s: fd.FundingSummary) -> str:
    """Why a funding summary gives no value after the issuance terms and no cost to today's
    holders (``value_per_share_after_terms`` None), which the report and the workbench
    both show."""
    today = s.value_per_share_today
    if today > 0:
        why = (
            "An offering at a fixed price was made while fair value was not positive, and the "
            "reference run cannot make it at fair value"
        )
    else:
        why = (
            "It is not positive, and the value after the terms scales it by the share of the "
            "firm today's holders keep, which would show a discount, a fee or a fixed price "
            "away from fair value as a gain to them"
        )
    return (
        f"Value per share today is {_per_share(today)}. {why}, so neither a value after the "
        "issuance terms nor a cost to today's holders is given."
    )


def _terms_line(s: fd.FundingSummary) -> str:
    """Value per share today against after the terms, the cost to today's holders and the
    gain or loss of new investors, each labeled; the summary must give a value after the
    terms that differs from today's."""
    today, after = s.value_per_share_today, s.value_per_share_after_terms
    cost = s.cost_to_holders_today
    holders = (
        f"a cost to today's holders of {charts.money(cost)}"
        if cost >= 0
        else f"a gain to today's holders of {charts.money(-cost)}"
    )
    gain = s.value_transferred
    return (
        f"Value per share today is ${today:,.2f}; after the issuance terms it is ${after:,.2f} "
        f"({after / today - 1:+.1%}), {holders} in today's dollars. At the offering dates new "
        f"investors {'gain' if gain >= 0 else 'lose'} {charts.money(abs(gain))}, in dollars of "
        "each year and after their share of the fees, which cost "
        f"{charts.money(s.issue_costs)} in all; the two measures are not added."
    )


def funding_lines(result: ImpliedResult) -> list[str]:
    """Plain sentences on the funding plan, for the terminal and the report.

    The base inputs' cash path against the minimum, that the burn is already in the value,
    the cash yield and cost of debt (with :data:`markets_workbench.equity.funding.FREE_DEBT_NOTE`
    when borrowing is free), what is raised and borrowed and what it does to the share
    count, value per share today and after the issuance terms with the cost to today's
    holders and the gain to new investors, any year left below the minimum, offering left
    unpriced or priced on thin equity, the scenarios whose cash would fall below the
    minimum, the secondary return from the price with :data:`BORROWING_NOTE`, and the note
    on stock compensation. Empty without a ``[funding]`` table.
    """
    cfg, s, frame = result.config, result.funding_summary, result.funding
    if cfg.funding is None or s is None or frame is None:
        return []
    f = cfg.funding
    minimum = charts.money(f.minimum_cash)
    first = (
        f"On the base inputs cash starts at {charts.money(cfg.base.cash)}, the [base] balance, "
        "so proceeds already in it are not counted again, and is lowest in "
        f"{s.lowest_cash_year} at {charts.money(s.lowest_cash)} after any funding. "
        + (
            f"Before funding it never falls below the {minimum} minimum."
            if s.first_shortfall_year is None
            else f"Before funding it would first fall below the {minimum} minimum in "
            f"{s.first_shortfall_year}."
        )
    )
    lines = [first, BURN_IN_VALUE, funding_settings_line(f, cfg.base)]
    if f.borrows_free:
        lines.append(fd.FREE_DEBT_NOTE)
    if s.equity_raised or s.debt_issued:
        lines.append(
            f"Offerings raise {charts.money(s.equity_raised)} gross, of which "
            f"{charts.money(s.issue_costs)} goes in fees, and borrowing is "
            f"{charts.money(s.debt_issued)}. Shares rise from {_count(s.shares_today)} to "
            f"{_count(s.shares_at_horizon)}, so a holder today keeps "
            f"{s.ownership_retained:.1%} of the firm."
        )
    else:
        lines.append(
            f"Nothing is raised or borrowed: the share count stays at {_count(s.shares_today)}."
        )
    today, after = s.value_per_share_today, s.value_per_share_after_terms
    if after is None:
        lines.append(missing_terms_line(s))
    elif math.isclose(after, today, rel_tol=1e-9):
        lines.append(
            f"Value per share today is {_per_share(today)}, and the same after the issuance "
            "terms: an offering at fair value with no fee changes ownership, not value per share."
        )
    else:
        lines.append(_terms_line(s))
    if s.unfunded_years:
        lines.append(
            f"Cash ends below the minimum after funding in {_and([str(y) for y in s.unfunded_years])}, "
            f"by up to {charts.money(s.largest_unfunded)}"
            + ("; automatic funding is off." if not f.auto_fund else ".")
        )
    if s.unpriced:
        lines.append(unpriced_line(s))
    if s.thin_equity_years:
        lines.append(thin_equity_line(s))
    short = (
        frame.filter(pl.col("scenario") != BASE_INPUTS)
        .group_by("scenario", maintain_order=True)
        .agg(
            pl.col("calendar_year").filter(pl.col("funding_gap") > 0).min().alias("first"),
            pl.col("equity_raised").sum().alias("raised"),
            pl.col("debt_issued").sum().alias("borrowed"),
        )
        .filter(pl.col("first").is_not_null())
    )
    if short.is_empty():
        lines.append("In no scenario does cash before funding fall below the minimum.")
    else:
        cases = [
            f"{r['scenario']} (first in {r['first']}; {charts.money(r['raised'])} raised"
            + (f", {charts.money(r['borrowed'])} borrowed)" if r["borrowed"] else ")")
            for r in short.iter_rows(named=True)
        ]
        lines.append(f"Cash before funding falls below the minimum in {_and(cases)}.")
    if s.return_from_price is not None and s.price is not None:
        lines.append(return_line(s, horizon=cfg.base.horizon, cash_yield=f.cash_yield))
    lines.append(BORROWING_NOTE)
    lines.append(NO_COMPENSATION_LEVER)
    return lines


def unpriced_line(s: fd.FundingSummary) -> str:
    """The years with offerings at the model's value that could not be priced, and the
    largest amount in one year (``FundingSummary.unpriced``), which the report and the
    workbench both show."""
    return (
        f"Offerings at the model's value could not be priced in "
        f"{_and([str(y) for y in s.unpriced_years])}, because equity before them was not "
        f"positive: up to {charts.money(s.unpriced)} in a single year. An automatic offering "
        "left unpriced leaves its gap unfunded and in the next year's amount again, so the "
        "years are not added."
    )


def thin_equity_line(s: fd.FundingSummary) -> str:
    """The years with an offering priced on equity before it below
    :data:`markets_workbench.equity.funding.THIN_EQUITY` of its amount."""
    return (
        f"In {_and([str(y) for y in s.thin_equity_years])} an offering at the model's value "
        f"was priced on equity before it of less than {fd.THIN_EQUITY:.0%} of its amount: "
        "existing holders keep little of the firm, and the share count moves almost one for "
        "one with any error in the value."
    )


def return_line(s: fd.FundingSummary, *, horizon: int, cash_yield: float) -> str:
    """The secondary return from the price, labeled for what it is: convergence to the
    model's value on a surviving path, haircut applied, cash at the chosen yield. Needs
    ``s.price`` and ``s.return_from_price``."""
    return (
        f"Secondary measure: from the ${s.price:,.2f} price, the year-{horizon} value per "
        f"share of ${s.horizon_value_per_share:,.2f} is a return of "
        f"{s.return_from_price:.1%} a year. It is convergence to the model's value on a path "
        f"where the firm survives to year {horizon}, with the failure haircut still applied "
        f"then and cash earning {cash_yield:.2%} before tax; it rests on every input of the "
        "model and is not a forecast of the share price."
    )


def claim_lines(
    claim: im.CommitmentClaim, inputs: im.DcfInputs, commitments: CommitmentsConfig
) -> list[str]:
    """Two sentences on the debt-like comparison: the result with its split, then its scope
    and limits. ``inputs`` are the inputs the claim was valued on; the table must set
    ``discount_rate``."""
    rate = commitments.discount_rate
    if rate is None:
        raise ValueError("the [commitments] table sets no discount_rate")
    scope = claim_scope(inputs, commitments)
    split = (
        f"{charts.money(claim.rate_effect)} from discounting at {rate:.1%} rather than the "
        "model's cost of capital"
    )
    if claim.failure_effect:
        split += (
            f" and {charts.money(claim.failure_effect)} from paying the claim in full under "
            "failure where the payments otherwise share the failure haircut"
        )
    return [
        f"Valued as debt at {rate:.1%}, the committed payments are worth "
        f"{charts.money(claim.pv_at_discount_rate)} against "
        f"{charts.money(claim.pv_at_cost_of_capital)} at the model's cost of capital, and "
        f"equity would be {charts.money(claim.equity_debt_like)}, a change of "
        f"{charts.money(claim.adjustment)}: {split}.",
        f"The comparison covers the {charts.money(scope['claimed'])} of operating commitments "
        f"after {commitments.schedule.base_year} that the value carries, not the "
        f"{charts.money(scope['aggregate'])} aggregate and not the "
        f"{charts.money(scope['capital'])} of finance leases. It is not a cost of unused "
        "capacity: it is the same at growth rates that leave no shortfall. The cash flows "
        "before the commitments stay at the model's cost of capital, so a debt-like rate "
        "below it lowers equity by construction, and if that cost of capital already reflects "
        "the fixed commitments the debt-like equity is a lower bound. The payments' tax "
        "shield also stays at the cost of capital; valued with the claim, the rate effect "
        f"would be about {charts.money((1 - inputs.tax_rate) * claim.rate_effect)} rather "
        f"than {charts.money(claim.rate_effect)}.",
    ]


#: Display formats of :func:`markets_workbench.equity.implied.statements` columns.
_STATEMENT_FORMATS: dict[str, Any] = {
    "calendar_year": str,
    "revenue": charts.money,
    "compute_need": charts.money,
    "committed": charts.money,
    "compute_cost": charts.money,
    "shortfall": charts.money,
    "other_costs": charts.money,
    "ebit": charts.money,
    "tax": charts.money,
    "nopat": charts.money,
    "reinvestment": charts.money,
    "committed_capital": charts.money,
    "reinvestment_floor": charts.money,
    "fcff": charts.money,
    "capped": lambda v: "yes" if v else "",
}

#: Display formats of the funding frame's columns in the HTML report.
_FUNDING_FORMATS: dict[str, Any] = {
    "calendar_year": str,
    "fcff": charts.money,
    "interest_income": charts.money,
    "interest_expense": charts.money,
    "funding_gap": charts.money,
    "debt_issued": charts.money,
    "equity_raised": charts.money,
    "issue_costs": charts.money,
    "cash": charts.money,
    "debt": charts.money,
    "unfunded": charts.money,
    "equity_before_issue": charts.money,
    "fair_value_per_share": lambda v: f"${v:,.2f}",
    "issue_price": lambda v: "" if v is None else f"${v:,.2f}",
    "shares": _count,
    "value_per_share": lambda v: f"${v:,.2f}",
    "ownership_retained": lambda v: _pct(v, 1),
}


def _funding_html(result: ImpliedResult, plot: Any) -> list[str]:
    """The funding sentences, the two charts and the table for the base inputs."""
    cfg = result.config
    frame = result.funding.filter(pl.col("scenario") == BASE_INPUTS)
    minimum = None if cfg.funding is None else cfg.funding.minimum_cash
    parts = [f"<p>{html.escape(line)}</p>" for line in funding_lines(result)]
    parts.append(
        "<p>A layer outside the valuation: operating value rolls forward at the model's cost "
        "of capital, equity before an offering is that value after the model's failure rule "
        "at the date, plus cash less debt, and an offering is priced at that equity per share "
        "less any discount, or at a fixed price set by hand. "
        "Interest and financing move the cash and debt balances, never the operating value. "
        "Funding happens at year end; debt is not repaid and surplus cash is not paid out. "
        "The CSV holds the same table for every scenario.</p>"
    )
    parts.append(plot(charts.funding_figure(frame, minimum_cash=minimum)))
    parts.append(plot(charts.shares_figure(frame)))
    parts.append(_table(frame, _FUNDING_FORMATS))
    return parts


def _commitments_html(result: ImpliedResult, plot: Any) -> list[str]:
    """Paragraphs, the chart for the base inputs, the overlay table and, with the
    commitments in the value, the statement table and the debt-like comparison."""
    cfg = result.config
    frame = result.commitments.filter(pl.col("scenario") == BASE_INPUTS)
    parts = [f"<p>{html.escape(line)}</p>" for line in commitment_lines(result)]
    if result.statements is None:
        parts.append(
            "<p>The overlay changes no value in this report. Compute need is revenue times the "
            "compute share of revenue; the shortfall is committed spend above that need, before "
            "tax.</p>"
        )
    else:
        parts.append(
            "<p>The take-or-pay shortfall is inside every value in this report. Compute need is "
            "revenue times the compute share of revenue, capped at the full-use cost total; the "
            "shortfall is committed spend above that need, shown before tax and charged against "
            "operating income.</p>"
        )
    parts.append(plot(charts.commitments_figure(frame)))
    parts.append(
        _table(
            frame,
            {
                "calendar_year": str,
                "revenue": charts.money,
                "compute_ratio": lambda v: _pct(v, 1),
                "compute_need": charts.money,
                "committed_firm": charts.money,
                "committed_conditional": charts.money,
                "shortfall": charts.money,
                "fcff": charts.money,
                "cumulative_cash": charts.money,
            },
        )
    )
    if result.statements is not None and cfg.base_year is not None:
        statement = result.statements.filter(pl.col("scenario") == BASE_INPUTS).with_columns(
            (pl.col("year") + cfg.base_year).alias("calendar_year")
        )
        parts.append("<h3>Operating statement, base inputs</h3>")
        parts.append(
            "<p>Revenue less compute cost (the larger of need and the committed amount) less "
            "other operating costs equals operating income in every year. Capped marks a year "
            "whose compute need was cut to the cost total the target margin leaves.</p>"
        )
        parts.append(_table(statement, _STATEMENT_FORMATS))
    rate = None if cfg.commitments is None else cfg.commitments.discount_rate
    if result.claim is not None and rate is not None:
        parts.append("<h3>Commitments as debt</h3>")
        parts.append(
            "<p>The committed operating payments, firm plus weighted conditional over the whole "
            "schedule, valued at the model's cost of capital inside operating costs and at a "
            "debt-like rate as a claim ahead of equity. Taxes are the same in both rows. The "
            "debt row applies the failure haircut before deducting the claim, so it pays the "
            "claim in full under failure. The change in equity splits into the effect of the "
            "rate and the effect of failure; the sentences above give the scope and the "
            "limits.</p>"
        )
        parts.append(
            _table(
                claim_table(result.claim, discount_rate=rate, shares=cfg.base.shares),
                {
                    "treatment": str,
                    "discounted_at": str,
                    "pv_committed": charts.money,
                    "equity_value": charts.money,
                    "per_share": lambda v: "n/a" if v is None else f"${v:,.2f}",
                    "equity_change": _money_or_blank,
                    "rate_effect": _money_or_blank,
                    "failure_effect": _money_or_blank,
                },
            )
        )
    return parts


def _money_or_blank(v: float | None) -> str:
    return "" if v is None else charts.money(v)


def _pct(v: float | None, digits: int) -> str:
    return "n/a" if v is None else f"{v * 100:.{digits}f}%"


def _input_text(v: Any) -> str:
    """An input as text; a schedule tuple as its length and total rather than every year."""
    if isinstance(v, tuple):
        return f"{len(v)} years, {charts.money(sum(v))} in total" if v else "none"
    return str(v)


def _notes_html(cfg: ImpliedConfig) -> str:
    """Definition list of each scenario's description and source, in config order."""
    items = []
    for name in cfg.scenarios:
        note = cfg.scenario_notes.get(name)
        if not note:
            continue
        items.append(f"<dt><b>{html.escape(name)}</b></dt>")
        if "description" in note:
            items.append(f"<dd>{html.escape(note['description'])}</dd>")
        if "source" in note:
            source = note["source"]
            text = html.escape(source)
            if source.startswith(("http://", "https://")):
                text = f"<a href='{html.escape(source, quote=True)}'>{text}</a>"
            items.append(f"<dd>Source: {text}</dd>")
    return f"<dl>{''.join(items)}</dl>"


def _table(frame: pl.DataFrame, formats: dict[str, Any]) -> str:
    cols = [c for c in formats if c in frame.columns]
    head = "".join(f"<th>{html.escape(c.replace('_', ' '))}</th>" for c in cols)
    body = []
    for row in frame.select(cols).iter_rows(named=True):
        cells = "".join(f"<td>{html.escape(formats[c](row[c]))}</td>" for c in cols)
        body.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def write_report(result: ImpliedResult, out_dir: Path) -> list[Path]:
    """Write CSVs and the HTML report into ``out_dir``; returns the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = result.config
    # The ticker and date come from the config file: one file name each, inside out_dir.
    stem = file_stem(f"{cfg.ticker.lower()}_implied_{cfg.as_of or 'latest'}")
    written = []
    result.implied.write_csv(out_dir / f"{stem}.csv")
    written.append(out_dir / f"{stem}.csv")
    result.scenarios.write_csv(out_dir / f"{stem}_scenarios.csv")
    written.append(out_dir / f"{stem}_scenarios.csv")
    result.projections.write_csv(out_dir / f"{stem}_projections.csv")
    written.append(out_dir / f"{stem}_projections.csv")
    if result.grids:
        grid_frames = []
        for spec, label, frame in result.grids:
            rf, cf = spec["rows"]["field"], spec["cols"]["field"]
            grid_frames.append(
                frame.select(
                    pl.lit(label).alias("market"),
                    pl.lit(rf).alias("row_field"),
                    pl.col(rf).alias("row_value"),
                    pl.lit(cf).alias("col_field"),
                    pl.col(cf).alias("col_value"),
                    pl.lit(spec["solve_for"]).alias("solve_for"),
                    pl.col(spec["solve_for"]).alias("solved_value"),
                    "terminal_revenue",
                    "revenue_cagr",
                    "solved",
                )
            )
        pl.concat(grid_frames).write_csv(out_dir / f"{stem}_grids.csv")
        written.append(out_dir / f"{stem}_grids.csv")
    for suffix, frame in (
        ("weighted", result.weighted),
        ("distribution", result.distribution),
        ("tree", result.tree),
        ("commitments", result.commitments),
        ("statements", result.statements),
        ("funding", result.funding),
    ):
        if frame is not None:
            frame.write_csv(out_dir / f"{stem}_{suffix}.csv")
            written.append(out_dir / f"{stem}_{suffix}.csv")
    html_path = out_dir / f"{stem}.html"
    html_path.write_text(report_html(result), encoding="utf-8")
    written.append(html_path)
    return written
