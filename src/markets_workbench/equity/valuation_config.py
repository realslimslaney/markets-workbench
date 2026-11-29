"""Per-ticker valuation assumptions: seed from the screen, load, run.

``workspace/valuation/<TICKER>.toml`` holds one company's assumptions.
:func:`scaffold` seeds them from the company's row in ``workspace/screen.csv``
and :func:`write_scaffold` writes the file with a comment beside every value naming the
screen column it came from; you edit the file from there. :func:`load_config` parses
and validates it into :class:`ValuationConfig`, and :func:`run` passes it through the
models in :mod:`markets_workbench.equity.valuation`: WACC, the two-stage FCFF DCF, residual
income and the dividend discount model when their tables are present, peer multiples
against the screen (:func:`peers_for`), probability-weighted scenarios, sensitivity grids,
and the optional Beneish M-score, paper LBO and all-stock merger grid
(:mod:`markets_workbench.equity.merger`). :func:`write_outputs` saves the tables.

File tables: ``[company]``, ``[market]``, ``[wacc]``, ``[dcf]``, ``[multiples]``, and
optionally ``[residual_income]``, ``[ddm]``, ``[lbo]``, ``[beneish.current]`` with
``[beneish.prior]``, ``[scenarios.<name>]``, ``[[grids]]`` and ``[merger]``. Money is in
dollars (totals, not per share, except ``ddm.last_dividend`` and ``merger.target_price``),
rates are annual decimals. A per-year field of ``[dcf]`` or a scenario takes a number, a
list with one value per year, or a shape table such as ``{ shape = "linear", start =
-0.02, end = 0.22 }`` (:mod:`markets_workbench.equity.paths`), expanded over the horizon when
the file loads. The layout and the seeding rules are in
``docs/explanation/methodology.md`` section on valuation files, the merger grid in the section on the merger grid.
No network; the only I/O is the TOML file and the CSVs.
"""

from __future__ import annotations

import json
import math
import re
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench.equity import merger as mg
from markets_workbench.equity import paths as ps
from markets_workbench.equity import valuation as v
from markets_workbench.equity.filenames import file_stem
from markets_workbench.equity.lenses import blume_adjusted_beta
from markets_workbench.equity.peer_groups import LENS_CORPORATE, LENS_HEALTH, LENS_LIFE, PEER_GROUP

#: Lenses a config may name; the insurer lenses are seeded with a residual income table.
LENSES: tuple[str, ...] = (LENS_CORPORATE, LENS_LIFE, LENS_HEALTH)
INSURER_LENSES: tuple[str, ...] = (LENS_LIFE, LENS_HEALTH)

#: FcffInputs field -> the [market] key that fills it.
_CLAIMS: dict[str, str] = {
    "net_debt": "net_debt",
    "minority_interest": "minority_interest",
    "preferred_stock": "preferred",
    "non_operating_assets": "non_operating_assets",
    "shares": "shares",
}
#: Fields a [dcf] table or a scenario may set: the FcffInputs fields less the market claims.
DCF_FIELDS: tuple[str, ...] = tuple(f.name for f in fields(v.FcffInputs) if f.name not in _CLAIMS)
#: Fields a grid may vary: the numeric [dcf] fields.
GRID_FIELDS: tuple[str, ...] = tuple(f for f in DCF_FIELDS if f not in ("horizon", "mid_year"))
_DCF_REQUIRED = ("revenue", "revenue_growth", "ebit_margin", "terminal_growth")
_TABLES = (
    "company",
    "market",
    "wacc",
    "dcf",
    "multiples",
    "residual_income",
    "ddm",
    "lbo",
    "beneish",
    "scenarios",
    "grids",
    "merger",
)
#: Per-year fields that may be lists, by table; every other number is a single value.
_DCF_PATHS: tuple[str, ...] = v._FCFF_PATHS
_RI_PATHS: tuple[str, ...] = v._RI_PATHS
_LBO_PATHS: tuple[str, ...] = v._LBO_PATHS
_INT_FIELDS = frozenset({"horizon", "high_years"})
_BOOL_FIELDS = frozenset({"mid_year", "h_model"})
_TEXT_FIELDS = frozenset({"ticker", "name", "lens", "as_of", "price_source", "price_date"})
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")

# Seeding defaults (methodology section on valuation files).
TERMINAL_GROWTH = 0.025
FADE_YEARS = 5
#: Bounds on the starting growth rate, so one outlier year does not compound for five.
GROWTH_SEED_BOUNDS = (-0.50, 1.00)
DEFAULT_TAX_RATE = 0.21
TAX_RATE_BOUNDS = (0.0, 0.35)
DEFAULT_SALES_TO_CAPITAL = 2.0
COST_OF_DEBT_BOUNDS = (0.02, 0.12)
COST_OF_DEBT_SPREAD = 0.02
#: An insurer row's debt item (company facts coalesced over five debt
#: concepts) at the latest balance sheet, then at fiscal year end when the latest is null.
#: It seeds the debt of an insurer whose frames ``total_debt`` is null, or zero with no
#: frames debt reported (``debt_source`` none_reported). A reported zero is kept, whether
#: the frames report it or the latest balance sheet does.
INSURER_DEBT_COLUMNS: tuple[str, ...] = ("debt_used_q", "debt_used_fy")
#: ``screen.frames`` debt sources that mean the frames found a debt total, zero included.
FRAMES_DEBT_REPORTED: tuple[str, ...] = ("combined", "components", "current_only")
RI_PAYOUT = 0.4
RI_PERSISTENCE = 0.6
SCENARIO_SHIFT = 0.02
SCENARIO_PROBABILITIES: dict[str, float] = {"bull": 0.25, "base": 0.50, "bear": 0.25}
WACC_STEPS = (-0.02, -0.01, 0.0, 0.01, 0.02)
TERMINAL_GROWTH_STEPS = (-0.01, -0.005, 0.0, 0.005, 0.01)
MARGIN_STEPS = (-0.04, -0.02, 0.0, 0.02, 0.04)
GROWTH_STEPS = (-0.04, -0.02, 0.0, 0.02, 0.04)
#: Seeded rates are rounded to this many decimals (0.01 basis point).
DIGITS = 4
#: Floor on the seeded raw beta. A regression beta can come out at or below zero for a
#: company that moves little with the market. A beta at or below zero in CAPM gives a
#: cost of equity at or below the risk-free rate, and below a raw -0.49 even the Blume
#: beta is negative. A lower raw beta is seeded at this floor, with a note giving the
#: raw value, so the file starts from a usable discount rate.
MIN_SEED_BETA = 0.2


# ------------------------------------------------------------------ config sections


@dataclass(frozen=True)
class Company:
    """``[company]``: who is valued and under which lens."""

    ticker: str
    name: str
    lens: str
    as_of: str = ""
    price_source: str = "user"


@dataclass(frozen=True)
class Market:
    """``[market]``: the price and the claims between enterprise and equity value.

    ``price`` in dollars per share, ``shares`` the current count plus in-the-money
    dilution (the count every per-share value divides by), every claim in dollars;
    ``net_debt`` is negative for net cash. ``target_years`` dates the scenario target:
    0 (the default) is a value today; 1 is a 12-month price target, each scenario's
    value grown one year at the CAPM cost of equity with no dividends, as sell-side
    targets are quoted.
    """

    price: float
    shares: float
    price_date: str | None = None
    net_debt: float = 0.0
    minority_interest: float = 0.0
    preferred: float = 0.0
    non_operating_assets: float = 0.0
    target_years: float = 0.0

    def __post_init__(self) -> None:
        if self.price <= 0:
            raise ValueError("price must be positive")
        if self.shares <= 0:
            raise ValueError("shares must be positive")
        if not 0 <= self.target_years <= 5:
            raise ValueError("target_years must be between 0 and 5")

    @property
    def other_claims(self) -> float:
        """Minorities plus preferred less non-operating assets, dollars."""
        return self.minority_interest + self.preferred - self.non_operating_assets


@dataclass(frozen=True)
class WaccAssumptions:
    """``[wacc]``: the inputs to :func:`markets_workbench.equity.valuation.wacc`.

    ``beta`` is the raw regression beta; ``wacc`` applies the Blume adjustment.
    """

    risk_free: float
    equity_risk_premium: float
    beta: float
    pretax_cost_of_debt: float
    tax_rate: float
    debt_weight: float
    size_premium: float = 0.0

    def result(self) -> v.WaccResult:
        return v.wacc(**{f.name: getattr(self, f.name) for f in fields(self)})


@dataclass(frozen=True)
class Multiples:
    """``[multiples]``: trailing company metrics for the peer multiples, dollars.

    ``revenue`` defaults to ``[dcf]`` revenue. A missing or non-positive metric skips
    its multiple.
    """

    revenue: float | None = None
    ebitda: float | None = None
    earnings: float | None = None
    book_value: float | None = None


@dataclass(frozen=True)
class Scenario:
    """``[scenarios.<name>]``: a probability and overrides on ``[dcf]`` fields."""

    probability: float
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Grid:
    """``[[grids]]``: one sensitivity grid over two ``[dcf]`` fields."""

    name: str
    rows: tuple[str, tuple[float, ...]]
    cols: tuple[str, tuple[float, ...]]


@dataclass(frozen=True)
class MergerAssumptions:
    """``[merger]``: an all-stock deal in which this company acquires ``target_name``.

    The acquirer is the file's own ``[market]`` price and shares. ``target_price`` in
    dollars per share and ``target_shares`` the target's share count; ``premiums`` the
    offer premiums over ``target_price`` (decimals, at least -1), ``synergies`` the
    present value of synergies in dollars (default zero only) and ``probabilities`` the
    deal probabilities (0 to 1) the weighted table runs. The TOML lists are tuples here.
    ``source`` is free text naming where the target's price, shares and the premium range
    came from.
    """

    target_name: str
    target_price: float
    target_shares: float
    premiums: tuple[float, ...]
    probabilities: tuple[float, ...]
    synergies: tuple[float, ...] = (0.0,)
    target_price_date: str | None = None
    source: str = ""

    def __post_init__(self) -> None:
        if self.target_price <= 0:
            raise ValueError("target_price must be positive")
        if self.target_shares <= 0:
            raise ValueError("target_shares must be positive")
        for name in ("premiums", "probabilities", "synergies"):
            if not getattr(self, name):
                raise ValueError(f"{name} must be a non-empty list")
        if any(p < -1 for p in self.premiums):
            raise ValueError("premiums must be at least -1")
        if any(not 0 <= p <= 1 for p in self.probabilities):
            raise ValueError("probabilities must be between 0 and 1")


@dataclass(frozen=True)
class ValuationConfig:
    """A parsed and validated valuation file.

    ``dcf``, ``residual_income``, ``ddm`` and ``lbo`` hold keyword arguments for
    :class:`~markets_workbench.equity.valuation.FcffInputs`,
    :class:`~markets_workbench.equity.valuation.ResidualIncomeInputs`,
    :class:`~markets_workbench.equity.valuation.DdmInputs` and
    :class:`~markets_workbench.equity.valuation.LboInputs` (per-year lists as tuples).
    ``beneish`` holds ``current`` and ``prior`` item tables and ``zero_change_as_one``.
    ``merger`` is the optional ``[merger]`` table. ``dcf_shapes`` maps a ``[dcf]``
    per-year field to the :class:`~markets_workbench.equity.paths.PathSpec` the file wrote it
    as, when it used a shape table; ``dcf`` already holds that path expanded to a tuple.
    """

    company: Company
    market: Market
    wacc: WaccAssumptions
    dcf: dict[str, Any]
    multiples: Multiples = field(default_factory=Multiples)
    residual_income: dict[str, Any] | None = None
    ddm: dict[str, Any] | None = None
    lbo: dict[str, Any] | None = None
    beneish: dict[str, Any] | None = None
    scenarios: dict[str, Scenario] = field(default_factory=dict)
    grids: tuple[Grid, ...] = ()
    merger: MergerAssumptions | None = None
    dcf_shapes: Mapping[str, ps.PathSpec] = field(default_factory=dict)

    def wacc_result(self) -> v.WaccResult:
        """The ``[wacc]`` table through :func:`~markets_workbench.equity.valuation.wacc`."""
        return self.wacc.result()

    def cost_of_equity(self) -> float:
        """CAPM cost of equity from ``[wacc]``: rf + Blume beta x ERP + size premium."""
        return self.wacc_result().cost_of_equity

    def fcff_inputs(self, **overrides: Any) -> v.FcffInputs:
        """FCFF inputs: ``[dcf]`` with ``overrides`` on top, claims and shares from ``[market]``.

        ``wacc`` is the ``[wacc]`` result unless ``[dcf]`` or an override sets it.
        """
        kwargs: dict[str, Any] = {"wacc": self.wacc_result().wacc, **self.dcf, **overrides}
        claims = {name: getattr(self.market, key) for name, key in _CLAIMS.items()}
        return v.FcffInputs(**kwargs, **claims)

    def residual_income_inputs(self) -> v.ResidualIncomeInputs | None:
        """``[residual_income]``; ``cost_of_equity`` defaults to the CAPM from ``[wacc]``."""
        if self.residual_income is None:
            return None
        return v.ResidualIncomeInputs(
            **{"cost_of_equity": self.cost_of_equity(), **self.residual_income}
        )

    def ddm_inputs(self) -> v.DdmInputs | None:
        """``[ddm]``; ``required_return`` defaults to the CAPM from ``[wacc]``."""
        if self.ddm is None:
            return None
        return v.DdmInputs(**{"required_return": self.cost_of_equity(), **self.ddm})

    def lbo_inputs(self) -> v.LboInputs | None:
        """``[lbo]`` as :class:`~markets_workbench.equity.valuation.LboInputs`."""
        return None if self.lbo is None else v.LboInputs(**self.lbo)

    def beneish_years(self) -> tuple[v.BeneishYear, v.BeneishYear] | None:
        """``(current, prior)`` from ``[beneish.current]`` and ``[beneish.prior]``."""
        if self.beneish is None:
            return None
        return v.BeneishYear(**self.beneish["current"]), v.BeneishYear(**self.beneish["prior"])

    def merger_inputs(self, premium: float = 0.0, synergies: float = 0.0) -> mg.AllStockInputs | None:
        """``[merger]`` as :class:`~markets_workbench.equity.merger.AllStockInputs`, with the
        ``[market]`` price and shares as the acquirer; None without the table."""
        if self.merger is None:
            return None
        return mg.AllStockInputs(
            acquirer_price=self.market.price,
            acquirer_shares=self.market.shares,
            target_price=self.merger.target_price,
            target_shares=self.merger.target_shares,
            premium=premium,
            synergies=synergies,
        )


# ------------------------------------------------------------------ parsing


def _number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{where} must be a number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{where} must be finite")
    return out


def _field_value(
    key: str, value: Any, where: str, paths: Sequence[str] = (), shapes: bool = False
) -> Any:
    """A TOML value as the models take it: floats, ints, bools, text, tuples for paths.

    Only the keys in ``paths`` (the table's per-year fields) may be lists. With
    ``shapes`` such a key may also be a shape table, returned as a
    :class:`~markets_workbench.equity.paths.PathSpec` for :func:`_expand_shapes`.
    """
    if key in _TEXT_FIELDS:
        return str(value)
    if key in _BOOL_FIELDS:
        if not isinstance(value, bool):
            raise ValueError(f"{where} must be true or false")
        return value
    if key in _INT_FIELDS:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where} must be a whole number")
        return value
    if isinstance(value, list):
        if key not in paths:
            raise ValueError(f"{where} takes a single number, not a list")
        if not value:
            raise ValueError(f"{where} is an empty list")
        return tuple(_number(x, f"{where}[{i}]") for i, x in enumerate(value))
    if isinstance(value, Mapping) and key in paths:
        if not shapes:
            raise ValueError(
                f"{where} takes a number or a list; shape tables are for [dcf] and the scenarios"
            )
        return ps.from_toml(value, where)
    return _number(value, where)


def _table(table: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(table, Mapping):
        raise ValueError(f"[{name}] must be a table")
    return table


def _section(
    table: Any,
    name: str,
    allowed: Sequence[str],
    required: Sequence[str] = (),
    paths: Sequence[str] = (),
    shapes: bool = False,
) -> dict[str, Any]:
    """Validate one table's keys and convert its values; only ``paths`` may be lists
    (or, with ``shapes``, shape tables)."""
    table = _table(table, name)
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ValueError(f"[{name}] has unknown keys {unknown}; allowed: {sorted(allowed)}")
    missing = [k for k in required if k not in table]
    if missing:
        raise ValueError(
            f"[{name}] is missing {missing}; the scaffold comments out values the screen "
            "could not seed, so fill them in"
        )
    return {k: _field_value(k, val, f"{name}.{k}", paths, shapes) for k, val in table.items()}


def _listed_horizon(table: Mapping[str, Any]) -> int | None:
    """The explicit years a table fixes: its ``horizon``, else the length its lists share.

    None when it sets neither, or when its lists differ in length (the model reports that).
    """
    if "horizon" in table:
        return table["horizon"]
    lengths = {len(val) for val in table.values() if isinstance(val, tuple)}
    return lengths.pop() if len(lengths) == 1 else None


def _expand_shapes(table: dict[str, Any], where: str, horizon: int | None) -> dict[str, ps.PathSpec]:
    """Replace each shape in ``table`` by its path over ``horizon`` years, in place.

    Returns the shapes it expanded, by field. Raises ValueError when a shape is present
    and no horizon is known, or a table shape lists another number of years.
    """
    found = {k: val for k, val in table.items() if isinstance(val, ps.PathSpec)}
    if found and horizon is None:
        raise ValueError(
            f"[dcf] needs horizon when a per-year field uses a shape ({where}.{next(iter(found))})"
        )
    for key, spec in found.items():
        try:
            table[key] = ps.expand(spec, horizon)  # type: ignore[arg-type]
        except ValueError as exc:
            raise ValueError(f"{where}.{key}: {exc}") from None
    return found


def _names(cls: type) -> list[str]:
    return [f.name for f in fields(cls)]


def _checked(build: Callable[[], Any], where: str) -> Any:
    """Call ``build()``; a ValueError or TypeError comes back prefixed with its table."""
    try:
        return build()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"[{where}] {exc}") from exc


def _beneish(table: Any) -> dict[str, Any]:
    raw = dict(_table(table, "beneish"))
    flag = raw.pop("zero_change_as_one", False)
    if not isinstance(flag, bool):
        raise ValueError("beneish.zero_change_as_one must be true or false")
    if set(raw) != {"current", "prior"}:
        raise ValueError("[beneish] needs exactly the tables [beneish.current] and [beneish.prior]")
    items = _names(v.BeneishYear)
    prior_items = [k for k in items if k not in ("income_continuing", "cfo")]
    out: dict[str, Any] = {"zero_change_as_one": flag}
    for year, required in (("current", items), ("prior", prior_items)):
        values = _section(raw[year], f"beneish.{year}", items, required)
        _checked(lambda values=values: v.BeneishYear(**values), f"beneish.{year}")
        out[year] = values
    return out


def _scenarios(raw: Any) -> dict[str, Scenario]:
    out: dict[str, Scenario] = {}
    for name, spec in _table(raw, "scenarios").items():
        where = f"scenarios.{name}"
        spec = _table(spec, where)
        if "probability" not in spec:
            raise ValueError(f"[{where}] needs a probability")
        probability = _number(spec["probability"], f"{where}.probability")
        if probability < 0:
            raise ValueError(f"{where}.probability must be non-negative")
        rest = {k: val for k, val in spec.items() if k != "probability"}
        out[str(name)] = Scenario(
            probability, _section(rest, where, DCF_FIELDS, paths=_DCF_PATHS, shapes=True)
        )
    if out:
        total = sum(s.probability for s in out.values())
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"scenario probabilities must sum to 1, got {total:.6f}")
    return out


def _grids(raw: Any) -> tuple[Grid, ...]:
    if not isinstance(raw, list):
        raise ValueError("grids must be an array of tables ([[grids]])")
    out: list[Grid] = []
    for i, spec in enumerate(raw):
        where = f"grids[{i}]"
        spec = _table(spec, where)
        unknown = sorted(set(spec) - {"name", "rows", "cols"})
        if unknown:
            raise ValueError(f"{where} has unknown keys {unknown}")
        axes: dict[str, tuple[str, tuple[float, ...]]] = {}
        for axis in ("rows", "cols"):
            a = spec.get(axis)
            if not isinstance(a, Mapping) or set(a) != {"field", "values"}:
                raise ValueError(f"{where}.{axis} must be {{ field = ..., values = [...] }}")
            name = str(a["field"])
            if name not in GRID_FIELDS:
                raise ValueError(
                    f"{where}.{axis}.field {name!r} is not a [dcf] field; use one of {GRID_FIELDS}"
                )
            values = a["values"]
            if not isinstance(values, list) or not values:
                raise ValueError(f"{where}.{axis}.values must be a non-empty list")
            axes[axis] = (name, tuple(_number(x, f"{where}.{axis}.values") for x in values))
        if axes["rows"][0] == axes["cols"][0]:
            raise ValueError(f"{where}: rows and cols must vary different fields")
        name = str(spec.get("name") or f"{axes['rows'][0]}_by_{axes['cols'][0]}")
        if not _BARE_KEY.fullmatch(name):
            raise ValueError(f"{where}.name {name!r} may use only letters, digits, _ and -")
        if any(g.name == name for g in out):
            raise ValueError(f"{where}.name {name!r} repeats an earlier grid")
        out.append(Grid(name, axes["rows"], axes["cols"]))
    return tuple(out)


_MERGER_TEXT = frozenset({"target_name", "target_price_date", "source"})
_MERGER_LISTS = frozenset({"premiums", "probabilities", "synergies"})
_MERGER_REQUIRED = ("target_name", "target_price", "target_shares", "premiums", "probabilities")


def _merger(raw: Any) -> MergerAssumptions:
    """``[merger]``: text, single numbers and the three non-empty lists of numbers."""
    table = _table(raw, "merger")
    allowed = _names(MergerAssumptions)
    unknown = sorted(set(table) - set(allowed))
    if unknown:
        raise ValueError(f"[merger] has unknown keys {unknown}; allowed: {sorted(allowed)}")
    missing = [k for k in _MERGER_REQUIRED if k not in table]
    if missing:
        raise ValueError(f"[merger] is missing {missing}")
    values: dict[str, Any] = {}
    for key, value in table.items():
        where = f"merger.{key}"
        if key in _MERGER_TEXT:
            values[key] = str(value)
        elif key in _MERGER_LISTS:
            if not isinstance(value, list) or not value:
                raise ValueError(f"{where} must be a non-empty list of numbers")
            values[key] = tuple(_number(x, f"{where}[{i}]") for i, x in enumerate(value))
        else:
            values[key] = _number(value, where)
    return _checked(lambda: MergerAssumptions(**values), "merger")


def config_from_dict(raw: Mapping[str, Any]) -> ValuationConfig:
    """Validate a parsed valuation file (the :func:`tomllib.loads` dict) into a config.

    Raises ValueError naming the table at fault: an unknown table or key, a missing
    required value, a list where a single number belongs (only the per-year fields of
    ``[dcf]``, the scenarios, ``[residual_income]`` and ``[lbo]`` take lists), a shape
    table outside the per-year fields of ``[dcf]`` and the scenarios or one that
    :func:`markets_workbench.equity.paths.from_toml` rejects, a shape with no horizon to
    expand over (``[dcf]`` sets none and lists no path), a lens
    outside :data:`LENSES`, both or neither of ``sales_to_capital`` and
    ``capex_pct_revenue``, scenario probabilities that do not sum to 1 within 1e-6, a
    grid on a field outside ``[dcf]``, a ``[merger]`` list that is empty or holds a
    premium below -1 or a probability outside 0 to 1, or inputs a model rejects.
    """
    unknown = sorted(set(raw) - set(_TABLES))
    if unknown:
        raise ValueError(f"unknown tables {unknown}; allowed: {list(_TABLES)}")
    for name in ("company", "market", "wacc", "dcf"):
        if name not in raw:
            raise ValueError(f"[{name}] is required")

    company_raw = _section(raw["company"], "company", _names(Company), ("ticker", "lens"))
    if company_raw["lens"] not in LENSES:
        raise ValueError(f"company.lens must be one of {LENSES}, got {company_raw['lens']!r}")
    ticker = company_raw["ticker"].upper()
    company = Company(
        ticker=ticker,
        name=company_raw.get("name", ticker),
        lens=company_raw["lens"],
        as_of=company_raw.get("as_of", ""),
        price_source=company_raw.get("price_source", "user"),
    )
    market_raw = _section(raw["market"], "market", _names(Market), ("price", "shares"))
    market = _checked(lambda: Market(**market_raw), "market")
    wacc_names = _names(WaccAssumptions)
    wacc = WaccAssumptions(**_section(raw["wacc"], "wacc", wacc_names, wacc_names[:6]))
    _checked(wacc.result, "wacc")

    dcf = _section(raw["dcf"], "dcf", DCF_FIELDS, _DCF_REQUIRED, paths=_DCF_PATHS, shapes=True)
    horizon = _listed_horizon(dcf)
    dcf_shapes = _expand_shapes(dcf, "dcf", horizon)
    scenarios = _scenarios(raw.get("scenarios", {}))
    for name, scenario in scenarios.items():
        own = scenario.overrides.get("horizon", horizon)
        _expand_shapes(scenario.overrides, f"scenarios.{name}", own)
    if ("sales_to_capital" in dcf) == ("capex_pct_revenue" in dcf):
        raise ValueError("[dcf] needs exactly one of sales_to_capital or capex_pct_revenue")
    multiples = Multiples(**_section(raw.get("multiples", {}), "multiples", _names(Multiples)))
    ri = ddm = lbo = beneish = None
    if "residual_income" in raw:
        ri = _section(
            raw["residual_income"],
            "residual_income",
            _names(v.ResidualIncomeInputs),
            ("book_value",),
            paths=_RI_PATHS,
        )
    if "ddm" in raw:
        ddm = _section(raw["ddm"], "ddm", _names(v.DdmInputs), ("last_dividend", "terminal_growth"))
    if "lbo" in raw:
        lbo = _section(
            raw["lbo"],
            "lbo",
            _names(v.LboInputs),
            ("ebitda", "entry_multiple", "exit_multiple", "debt_pct"),
            paths=_LBO_PATHS,
        )
    if "beneish" in raw:
        beneish = _beneish(raw["beneish"])
    config = ValuationConfig(
        company=company,
        market=market,
        wacc=wacc,
        dcf=dcf,
        multiples=multiples,
        residual_income=ri,
        ddm=ddm,
        lbo=lbo,
        beneish=beneish,
        scenarios=scenarios,
        grids=_grids(raw.get("grids", [])),
        merger=_merger(raw["merger"]) if "merger" in raw else None,
        dcf_shapes=dcf_shapes,
    )
    _checked(config.fcff_inputs, "dcf")
    _checked(config.merger_inputs, "merger")
    _checked(config.residual_income_inputs, "residual_income")
    _checked(config.ddm_inputs, "ddm")
    _checked(config.lbo_inputs, "lbo")
    for name, scenario in config.scenarios.items():
        _checked(lambda s=scenario: config.fcff_inputs(**s.overrides), f"scenarios.{name}")
    return config


def load_config(path: Path) -> ValuationConfig:
    """Read and validate a valuation file (see :func:`config_from_dict` for the checks)."""
    raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    return config_from_dict(raw)


# ------------------------------------------------------------------ scaffold


def _num(row: Mapping[str, Any], column: str) -> float | None:
    """A finite number from the screen row, else None."""
    value = row.get(column)
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _positive(value: float | None) -> float | None:
    return value if value is not None and value > 0 else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DIGITS)


def _clip(value: float, bounds: tuple[float, float]) -> float:
    return min(max(value, bounds[0]), bounds[1])


def _centered(steps: Sequence[float]) -> str:
    """Opening of a grid axis comment: ``5 values, -0.02 to +0.02 by 0.01, centered on``
    for :data:`WACC_STEPS`."""
    span = f"{steps[0]:+g} to {steps[-1]:+g} by {steps[1] - steps[0]:g}"
    return f"{len(steps)} values, {span}, centered on"


def growth_fade(
    start: float, *, terminal: float = TERMINAL_GROWTH, years: int = FADE_YEARS
) -> list[float]:
    """Linear fade from ``start`` in year 1 to ``terminal`` in year ``years``, rounded.

    Year t growth = start + (terminal - start) x (t - 1) / (years - 1). The last explicit
    year grows at the terminal rate, so its reinvestment already suits the Gordon value.
    """
    if years == 1:
        return [round(terminal, DIGITS)]
    return [
        round(start + (terminal - start) * (t - 1) / (years - 1), DIGITS) for t in range(1, years + 1)
    ]


def scaffold(
    row: Mapping[str, Any],
    *,
    risk_free: float,
    equity_risk_premium: float,
    as_of: str | date | None = None,
) -> dict[str, Any]:
    """Assumptions in the valuation-file shape, seeded from one screen row.

    ``row`` is a ``screen_scores.csv`` row as a dict; ``risk_free`` and
    ``equity_risk_premium`` are the screen run's rates (annual decimals); ``as_of`` is
    the screen run date (default: the row's ``as_of``). Returns ``company``, ``market``,
    ``wacc``, ``dcf``, ``multiples``, ``residual_income`` (insurer lenses), ``ddm``
    (dividend payers), ``scenarios`` and ``grids`` in the file layout, plus ``sources``
    (``"table.key"``, or ``"grids[i].key"`` for a grid, -> the comment
    :func:`write_scaffold` writes beside the value),
    ``derived`` (``"table.key"`` -> the seed-time CAPM for ``residual_income.cost_of_equity``
    and ``ddm.required_return``, written commented out so both follow ``[wacc]``) and
    ``notes`` (what was not seeded or fell back to a default, and why). A value the row
    cannot supply is None. The rules are in methodology section on valuation files.
    """
    ticker = str(row.get("ticker") or "").strip().upper()
    if not ticker:
        raise ValueError("the screen row has no ticker")
    run_date = str(as_of or row.get("as_of") or "")
    stamp = f"run {run_date}" if run_date else "run date unknown"
    notes: list[str] = []
    sources: dict[str, str] = {}
    data: dict[str, Any] = {k: {} for k in ("company", "market", "wacc", "dcf", "multiples")}

    def put(table: str, key: str, value: Any, source: str) -> None:
        data.setdefault(table, {})[key] = value
        sources[f"{table}.{key}"] = source

    def screen(expr: str) -> str:
        return f"screen {expr}, {stamp}"

    def first(*columns: str, positive: bool = False) -> tuple[float | None, str]:
        for column in columns:
            value = _num(row, column)
            if value is not None and (value > 0 or not positive):
                return value, column
        return None, columns[0]

    # company
    lens = str(row.get("theme") or row.get("lens") or "")
    if lens not in LENSES:
        notes.append(f"company.lens: screen lens {lens!r} has no valuation lens; set to corporate")
        lens = LENS_CORPORATE
    put("company", "ticker", ticker, screen("ticker"))
    put("company", "name", str(row.get("company_name") or ticker), screen("company_name"))
    put("company", "lens", lens, screen("theme"))
    put("company", "as_of", run_date, "screen run date")
    put(
        "company",
        "price_source",
        str(row.get("source") or "yfinance"),
        "the price backend of the screen row (yfinance unless it says otherwise)",
    )

    # market
    price = _positive(_num(row, "close"))
    if price is None:
        notes.append("market.price: close is null or not positive")
    put("market", "price", price, screen("close"))
    if run_date:
        put("market", "price_date", run_date, "screen run date")
    # The current count, the one market_cap uses; the fiscal-year average is the fallback.
    shares, shares_col = first("shares", "diluted_shares_fy", positive=True)
    if shares is None:
        notes.append("market.shares: shares and diluted_shares_fy are null")
    elif shares_col == "diluted_shares_fy":
        notes.append(
            "market.shares: shares (the current count market_cap uses) is null; seeded from "
            "diluted_shares_fy, the fiscal-year weighted average, so replace it with the "
            "latest count"
        )
    shares_src = (
        "shares, the count market_cap uses; add in-the-money dilution from the latest filing"
        if shares_col == "shares"
        else "diluted_shares_fy, the fiscal-year weighted average (shares is null)"
    )
    put("market", "shares", shares, screen(shares_src))
    # Debt is the frames total, except for an insurer whose frames report none: then the
    # insurer debt item, which reads the debt concepts the frames miss. A zero the frames
    # report stands, and so does a zero at the latest balance sheet (the fiscal-year item
    # is read only when the latest is null).
    debt, debt_col = _num(row, "total_debt"), "total_debt"
    unreported = debt is None or (debt == 0 and row.get("debt_source") not in FRAMES_DEBT_REPORTED)
    if lens in INSURER_LENSES and unreported:
        insurer_debt, insurer_col = first(*INSURER_DEBT_COLUMNS)
        if insurer_debt is not None and insurer_debt > 0:
            notes.append(
                "market.net_debt, wacc.pretax_cost_of_debt, wacc.debt_weight: total_debt is "
                f"{'null' if debt is None else 0} in the frames; seeded from {insurer_col}, "
                "the insurer debt item"
            )
            debt, debt_col = insurer_debt, insurer_col
    net_cash = _num(row, "net_cash")
    if debt_col != "total_debt" and net_cash is None:
        notes.append(f"market.net_debt: net_cash is null; set to {debt_col} with no cash offset")
        put("market", "net_debt", debt, screen(f"{debt_col} (net_cash is null)"))
    elif debt_col != "total_debt":
        # net_cash nets a null or zero frames debt, so it is cash and short-term investments
        put(
            "market",
            "net_debt",
            debt - net_cash,
            screen(f"{debt_col} - net_cash (cash and short-term investments)"),
        )
    elif net_cash is None:
        notes.append("market.net_debt: net_cash is null; set to 0")
        put("market", "net_debt", 0.0, "default 0 (net_cash is null)")
    else:
        put("market", "net_debt", 0.0 - net_cash, screen("-net_cash"))
    claim_default = "default 0; take it from the latest balance sheet"
    put("market", "minority_interest", 0.0, claim_default)
    preferred = _num(row, "preferred_used_q")
    if preferred is not None and preferred >= 0:
        put("market", "preferred", preferred, screen("preferred_used_q (latest balance sheet)"))
    else:
        put("market", "preferred", 0.0, claim_default)
    put("market", "non_operating_assets", 0.0, claim_default)

    # wacc
    put("wacc", "risk_free", risk_free, f"risk-free rate of the screen, {stamp}")
    put(
        "wacc",
        "equity_risk_premium",
        equity_risk_premium,
        "screen_config.toml [cost_of_equity] equity_risk_premium",
    )
    raw_beta = beta = _round(_num(row, "beta"))
    beta_src = screen("beta (raw; wacc applies the Blume adjustment)")
    if raw_beta is None:
        notes.append("wacc.beta: beta is null")
    elif raw_beta < MIN_SEED_BETA:
        beta = MIN_SEED_BETA
        beta_src = f"floor {MIN_SEED_BETA}; screen beta {raw_beta} is below it, {stamp}"
        raw_cost = risk_free + blume_adjusted_beta(raw_beta) * equity_risk_premium
        notes.append(
            f"wacc.beta: raw beta {raw_beta} is below the {MIN_SEED_BETA} floor and was raised "
            f"to it; the raw beta gives a CAPM cost of equity of {raw_cost:.4f} against a "
            f"risk-free rate of {risk_free:.4f}, so review beta (a longer window or the "
            "peers' betas) before running"
        )
    put("wacc", "beta", beta, beta_src)
    interest = _num(row, "interest_expense_fy")
    if interest is not None and debt is not None and interest > 0 and debt > 0:
        cost_of_debt = round(_clip(interest / debt, COST_OF_DEBT_BOUNDS), DIGITS)
        debt_src = screen(f"interest_expense_fy / {debt_col} clipped to [0.02, 0.12]")
    else:
        cost_of_debt = round(risk_free + COST_OF_DEBT_SPREAD, DIGITS)
        debt_src = f"risk_free + 0.02 (interest_expense_fy or {debt_col} missing or zero)"
        notes.append(
            f"wacc.pretax_cost_of_debt: interest_expense_fy or {debt_col} missing or zero; "
            "set to risk_free + 0.02"
        )
    nopat_tax = _num(row, "nopat_tax_rate")
    if nopat_tax is None:
        tax = DEFAULT_TAX_RATE
        tax_src = "default 21% federal rate (nopat_tax_rate is null)"
        notes.append("wacc.tax_rate, dcf.tax_rate: nopat_tax_rate is null; set to 0.21")
    else:
        tax = round(_clip(nopat_tax, TAX_RATE_BOUNDS), DIGITS)
        tax_src = screen("nopat_tax_rate clipped to [0, 0.35]")
    market_cap = _positive(_num(row, "market_cap"))
    if debt is not None and debt >= 0 and market_cap is not None:
        debt_weight = round(debt / (debt + market_cap), DIGITS)
        weight_src = screen(f"{debt_col} / ({debt_col} + market_cap)")
    else:
        debt_weight = 0.0
        weight_src = f"default 0 ({debt_col} or market_cap missing)"
        notes.append(f"wacc.debt_weight: {debt_col} or market_cap missing; set to 0")
    put("wacc", "pretax_cost_of_debt", cost_of_debt, debt_src)
    put("wacc", "tax_rate", tax, tax_src)
    put("wacc", "debt_weight", debt_weight, weight_src)
    put("wacc", "size_premium", 0.0, "default 0; add a premium for a small company")
    cost_of_equity = base_wacc = None
    if beta is not None:
        cost_of_equity = round(risk_free + blume_adjusted_beta(beta) * equity_risk_premium, DIGITS)
        base_wacc = v.wacc(
            risk_free=risk_free,
            equity_risk_premium=equity_risk_premium,
            beta=beta,
            pretax_cost_of_debt=cost_of_debt,
            tax_rate=tax,
            debt_weight=debt_weight,
        ).wacc
        if min(cost_of_equity, base_wacc) <= TERMINAL_GROWTH:
            notes.append(
                f"wacc.beta: beta {beta} gives a cost of equity of {cost_of_equity:.4f} and "
                f"a WACC of {base_wacc:.4f}; the models need both above terminal growth "
                f"({TERMINAL_GROWTH}), so review beta before running"
            )

    # dcf
    revenue = _positive(_num(row, "revenue_ttm"))
    if revenue is None:
        notes.append("dcf.revenue: revenue_ttm is null or not positive")
    put("dcf", "revenue", revenue, screen("revenue_ttm"))
    put("dcf", "horizon", FADE_YEARS, "default five explicit years")
    start, start_col = first("revenue_cagr_2y", "revenue_ttm_yoy")
    growth: list[float] | None = None
    if start is None:
        notes.append("dcf.revenue_growth: revenue_cagr_2y and revenue_ttm_yoy are null")
    else:
        bounded = _clip(start, GROWTH_SEED_BOUNDS)
        if bounded != start:
            notes.append(
                f"dcf.revenue_growth: {start_col} of {start:.4f} clipped to {bounded:.2f} "
                "before the fade"
            )
        growth = growth_fade(bounded)
    put("dcf", "revenue_growth", growth, screen(f"{start_col} faded linearly to 0.025 by year 5"))
    raw_margin, margin_col = first("ebit_margin_fy", "operating_margin_ttm")
    if raw_margin is None:
        notes.append("dcf.ebit_margin: ebit_margin_fy and operating_margin_ttm are null")
    margin = _round(raw_margin)
    put("dcf", "ebit_margin", margin, screen(margin_col))
    put("dcf", "terminal_growth", TERMINAL_GROWTH, "default 2.5% long-run nominal growth")
    put("dcf", "tax_rate", tax, tax_src)
    capex = _num(row, "capex_fy")
    da = _num(row, "da_fy")
    da = da if da is not None and da >= 0 else None
    revenue_fy = _positive(_num(row, "revenue_fy"))
    if capex is not None and da is not None and revenue_fy is not None:
        put(
            "dcf",
            "capex_pct_revenue",
            round(abs(capex) / revenue_fy, DIGITS),
            screen("|capex_fy| / revenue_fy"),
        )
        put("dcf", "da_pct_revenue", round(da / revenue_fy, DIGITS), screen("da_fy / revenue_fy"))
    else:
        missing = [
            c
            for c, x in (("capex_fy", capex), ("da_fy", da), ("revenue_fy", revenue_fy))
            if x is None
        ]
        notes.append(
            f"dcf.capex_pct_revenue: {', '.join(missing)} missing; reinvestment uses "
            f"sales_to_capital = {DEFAULT_SALES_TO_CAPITAL}"
        )
        put(
            "dcf",
            "sales_to_capital",
            DEFAULT_SALES_TO_CAPITAL,
            "default 2.0, a neutral sales-to-capital ratio (capex or D&A missing)",
        )
    put("dcf", "mid_year", False, "default year-end discounting")

    # multiples: an insurer's on the common basis of the screen's P/E and P/B (lenses.py)
    insurer = lens in INSURER_LENSES
    ebitda = _num(row, "ebitda_fy")
    if ebitda is None:
        notes.append("multiples.ebitda: ebitda_fy is null; that peer multiple is skipped")
    put("multiples", "ebitda", ebitda, screen("ebitda_fy"))
    earnings_col = "net_income_common_ttm" if insurer else "net_income_ttm"
    earnings = _num(row, earnings_col)
    if earnings is None:
        notes.append(f"multiples.earnings: {earnings_col} is null; that peer multiple is skipped")
    put("multiples", "earnings", earnings, screen(earnings_col))
    if insurer:
        book, book_col = first("common_equity_q", "common_equity_fy", positive=True)
        if book is None:
            notes.append(
                "multiples.book_value, residual_income.book_value: common_equity_q and "
                "common_equity_fy are null or not positive; equity_fye is not used because "
                "it can include preferred stock and noncontrolling interest"
            )
        book_src = screen(f"{book_col}, common equity after preferred")
    else:
        book, book_col = _num(row, "equity_fye"), "equity_fye"
        if book is None:
            notes.append("multiples.book_value: equity_fye is null; that peer multiple is skipped")
        book_src = screen(book_col)
    put("multiples", "book_value", book, book_src)

    # Discount rates for residual income and the DDM are left out of the file, so they
    # follow [wacc] when beta is edited; the seed-time CAPM is written as a comment.
    derived: dict[str, float] = {}
    capm_src = "follows the [wacc] CAPM (this value at seeding); uncomment to override"
    if insurer:
        notes.append(
            "dcf: an insurer's FCFF value is a cross-check at best; residual income is the "
            "primary model for this lens"
        )
        roe = _num(row, "roe_fy")
        if roe is None:
            notes.append("residual_income.roe: roe_fy is null")
        put("residual_income", "book_value", book, book_src)
        if cost_of_equity is not None:
            derived["residual_income.cost_of_equity"] = cost_of_equity
            sources["residual_income.cost_of_equity"] = capm_src
        put("residual_income", "roe", _round(roe), screen("roe_fy"))
        put("residual_income", "payout_ratio", RI_PAYOUT, "default 40% payout")
        put("residual_income", "persistence", RI_PERSISTENCE, "default persistence factor 0.6")
        put("residual_income", "horizon", FADE_YEARS, "default five explicit years")

    dividends = _num(row, "dividends_fy")
    if dividends is not None and dividends > 0:
        # Per share on the fiscal-year count the dividends were paid on.
        dps_shares, dps_col = first("diluted_shares_fy", "shares", positive=True)
        dps = None if dps_shares is None else round(dividends / dps_shares, DIGITS)
        if dps is None:
            notes.append("ddm.last_dividend: no share count to divide dividends_fy by")
        elif dps_col != "diluted_shares_fy":
            notes.append(
                "ddm.last_dividend: diluted_shares_fy is null; dividends_fy divided by shares, "
                "the current count"
            )
        put("ddm", "last_dividend", dps, screen(f"dividends_fy / {dps_col}"))
        if cost_of_equity is not None:
            derived["ddm.required_return"] = cost_of_equity
            sources["ddm.required_return"] = capm_src
        put("ddm", "terminal_growth", TERMINAL_GROWTH, "default 2.5% long-run dividend growth")
    else:
        notes.append("ddm: not added; dividends_fy is null or zero")

    # scenarios
    scenarios: dict[str, dict[str, Any]] = {}
    for name, sign in (("bull", 1), ("base", 0), ("bear", -1)):
        spec: dict[str, Any] = {"probability": SCENARIO_PROBABILITIES[name]}
        sources[f"scenarios.{name}.probability"] = "default"
        if sign:
            shift = sign * SCENARIO_SHIFT
            label = f"{'+' if sign > 0 else '-'} {SCENARIO_SHIFT}"
            if growth is not None:
                spec["revenue_growth"] = [round(g + shift, DIGITS) for g in growth]
                sources[f"scenarios.{name}.revenue_growth"] = (
                    f"[dcf] revenue_growth {label} each year"
                )
            if margin is not None:
                spec["ebit_margin"] = round(margin + shift, DIGITS)
                sources[f"scenarios.{name}.ebit_margin"] = f"[dcf] ebit_margin {label}"
        scenarios[name] = spec
    data["scenarios"] = scenarios

    # grids: every key carries a comment, which the Excel model's Sources sheet shows
    grids: list[dict[str, Any]] = []

    def add_grid(grid: dict[str, Any], comments: dict[str, str]) -> None:
        for key, text in comments.items():
            sources[f"grids[{len(grids)}].{key}"] = text
        grids.append(grid)

    if base_wacc is not None:
        add_grid(
            {
                "name": "wacc_by_terminal_growth",
                "rows": {
                    "field": "wacc",
                    "values": [round(base_wacc + s, DIGITS) for s in WACC_STEPS],
                },
                "cols": {
                    "field": "terminal_growth",
                    "values": [round(TERMINAL_GROWTH + s, DIGITS) for s in TERMINAL_GROWTH_STEPS],
                },
            },
            {
                "name": "FCFF value per share, wacc (rows) by terminal_growth (cols), "
                "each centered on its seed",
                "rows": f"{_centered(WACC_STEPS)} the seeded WACC {base_wacc:.4f}, {stamp}",
                "cols": f"{_centered(TERMINAL_GROWTH_STEPS)} the default terminal growth "
                f"{TERMINAL_GROWTH}",
            },
        )
    else:
        notes.append("grids: wacc by terminal_growth not added; it needs beta")
    if margin is not None and growth is not None:
        mean_growth = sum(growth) / len(growth)
        add_grid(
            {
                "name": "ebit_margin_by_revenue_growth",
                "rows": {
                    "field": "ebit_margin",
                    "values": [round(margin + s, DIGITS) for s in MARGIN_STEPS],
                },
                "cols": {
                    "field": "revenue_growth",
                    "values": [round(mean_growth + s, DIGITS) for s in GROWTH_STEPS],
                },
            },
            {
                "name": "FCFF value per share, ebit_margin (rows) by revenue_growth (cols), "
                "each centered on its seed",
                "rows": f"{_centered(MARGIN_STEPS)} the seeded [dcf] ebit_margin {margin:.4f}, "
                f"{stamp}",
                "cols": f"{_centered(GROWTH_STEPS)} the mean of the seeded [dcf] revenue_growth "
                f"path, {mean_growth:.4f}; each value is a flat rate every year",
            },
        )
    else:
        notes.append("grids: ebit_margin by revenue_growth not added; it needs both inputs")
    data["grids"] = grids
    data["derived"] = derived
    data["notes"] = notes
    data["sources"] = sources
    return data


# ------------------------------------------------------------------ TOML writer

_SECTION_ORDER = ("company", "market", "wacc", "dcf", "multiples", "residual_income", "ddm")
_SECTION_HELP: dict[str, tuple[str, ...]] = {
    "market": (
        "Price per share, the current share count plus dilution, and the claims between EV",
        "and equity (dollars).",
    ),
    "wacc": ("Cost of capital inputs; beta is raw and wacc applies the Blume adjustment.",),
    "dcf": (
        "Two-stage FCFF (FcffInputs). Exactly one of sales_to_capital or capex_pct_revenue;",
        "wacc comes from [wacc] unless set here. Optional: nol (opening loss carryforward,",
        "dollars), nwc_pct_revenue, terminal_roic, exit_ev_ebitda.",
    ),
    "multiples": (
        "Trailing company metrics for the peer multiples (EV/EBITDA, P/E, P/B); revenue",
        "defaults to [dcf] revenue. Peers are the screen's passing names in the same sector",
        "and lens.",
    ),
    "residual_income": ("Residual income in dollars; the value per share divides by shares.",),
    "ddm": (
        "Gordon dividend discount in dollars per share; add high_growth and high_years for",
        "two stages, and h_model = true for the H-model.",
    ),
}


def _toml_key(key: str) -> str:
    return key if _BARE_KEY.fullmatch(key) else json.dumps(key)


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"cannot write {value!r} to the valuation file")
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(x) for x in value) + "]"
    if isinstance(value, Mapping):
        inner = ", ".join(f"{_toml_key(str(k))} = {_toml_value(x)}" for k, x in value.items())
        return "{ " + inner + " }"
    raise TypeError(f"cannot write {type(value).__name__} to the valuation file")


def _toml_line(key: str, value: Any, source: str | None) -> str:
    if value is None:
        return f"# {_toml_key(key)} =   # not seeded; see the notes at the top"
    text = f"{_toml_key(key)} = {_toml_value(value)}"
    return f"{text}  # {source}" if source else text


def render_scaffold(data: Mapping[str, Any]) -> str:
    """The valuation file for :func:`scaffold` output, as TOML text with source comments.

    Deterministic: the same ``data`` always gives the same text. A None value is written
    as a commented-out key, so :func:`load_config` rejects the file until it is filled in.
    """
    company = data.get("company", {})
    ticker = company.get("ticker", "")
    sources: Mapping[str, str] = data.get("sources", {})
    derived: Mapping[str, float] = data.get("derived", {})
    notes: Sequence[str] = data.get("notes", [])
    lines = [
        f"# Valuation assumptions for {company.get('name', ticker)} ({ticker}). ",
        "#",
        "# Seeded from workspace/screen.csv by the Start page, "
        f"`just add {ticker}` or `just valuation {ticker} --scaffold`.",
        "# Every value is a starting point: check it against the filings, edit it, and replace",
        "# its comment with the source used. Money in dollars, rates as annual decimals.",
        f"# `just valuation {ticker}` runs the models; methodology section on valuation files has the rules.",
    ]
    if notes:
        lines += ["#", "# Not seeded or set to a default (review before running):"]
        lines += [f"# - {note}" for note in notes]
    for table in _SECTION_ORDER:
        if table not in data:
            continue
        lines += ["", f"[{table}]"]
        lines += [f"# {text}" for text in _SECTION_HELP.get(table, ())]
        for key, value in data[table].items():
            lines.append(_toml_line(key, value, sources.get(f"{table}.{key}")))
        for name, value in derived.items():
            owner, _, key = name.partition(".")
            if owner == table:
                text = f"# {_toml_key(key)} = {_toml_value(value)}"
                source = sources.get(name)
                lines.append(f"{text}  # {source}" if source else text)
    scenarios = data.get("scenarios", {})
    if scenarios:
        lines += [
            "",
            "# Scenarios override [dcf] fields; probabilities sum to 1. The target weights each",
            "# scenario's Gordon value per share.",
        ]
        for name, spec in scenarios.items():
            lines += ["", f"[scenarios.{_toml_key(name)}]"]
            for key, value in spec.items():
                lines.append(_toml_line(key, value, sources.get(f"scenarios.{name}.{key}")))
    grids = data.get("grids", [])
    if grids:
        lines += [
            "",
            "# Sensitivity grids of the FCFF value per share over two [dcf] fields. Values are",
            "# absolute: recenter them after editing [wacc] or [dcf].",
        ]
        for index, grid in enumerate(grids):
            lines += ["", "[[grids]]"]
            lines += [
                _toml_line(key, value, sources.get(f"grids[{index}].{key}"))
                for key, value in grid.items()
            ]
    lines += [
        "",
        "# Optional tables, not seeded from the screen:",
        "# [lbo]: ebitda, entry_multiple, exit_multiple, debt_pct and the other LboInputs fields.",
        "# [beneish.current] and [beneish.prior]: BeneishYear items in dollars; current also",
        "# needs income_continuing and cfo. zero_change_as_one = true goes under [beneish].",
    ]
    return "\n".join(lines) + "\n"


def write_scaffold(path: Path, data: Mapping[str, Any], *, overwrite: bool = False) -> Path:
    """Write :func:`render_scaffold` text to ``path``; an existing file needs ``overwrite``."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_scaffold(data), encoding="utf-8", newline="\n")
    return path


# ------------------------------------------------------------------ peers

_PEER_RENAMES: dict[str, str] = {
    "ev_ebitda_fy": "ev_ebitda",
    "ev_sales_ttm": "ev_sales",
    "pe_ttm": "pe",
    "pb": "pb",
}


def peers_for(scores: pl.DataFrame, ticker: str) -> pl.DataFrame:
    """The screen's peers for ``ticker``: same sector and lens (``selection.PEER_GROUP``).

    Keeps names that pass the screen's filters (when ``passes_filters`` is present) and
    drops ``ticker`` itself. Columns: ticker, sector, theme, and the multiples
    :func:`~markets_workbench.equity.valuation.peer_multiples` reads, renamed
    ``ev_ebitda_fy`` -> ``ev_ebitda``, ``ev_sales_ttm`` -> ``ev_sales``, ``pe_ttm`` -> ``pe``,
    with ``pb`` kept (each only when the screen has it). Empty when the ticker is not
    in ``scores``.
    """
    ticker = ticker.upper()
    keep = ["ticker", *PEER_GROUP]
    present = {src: dst for src, dst in _PEER_RENAMES.items() if src in scores.columns}
    if scores.is_empty() or not set(keep) <= set(scores.columns):
        schema = {c: pl.String for c in keep} | {dst: pl.Float64 for dst in present.values()}
        return pl.DataFrame(schema=schema)
    own = scores.filter(pl.col("ticker") == ticker)
    condition = pl.col("ticker") != ticker
    for key in PEER_GROUP:
        value = own.get_column(key)[0] if own.height else None
        if value is None:
            condition = pl.lit(False)
            break
        condition = condition & (pl.col(key) == value)
    if "passes_filters" in scores.columns:
        condition = condition & pl.col("passes_filters").fill_null(False)
    renames = {src: dst for src, dst in present.items() if src != dst}
    return (
        scores.filter(condition)
        .select(*keep, *present)
        .rename(renames)
        .with_columns(pl.col(list(present.values())).cast(pl.Float64))
    )


# ------------------------------------------------------------------ run

_SCENARIO_SCHEMA = {
    "scenario": pl.String,
    "probability": pl.Float64,
    "value": pl.Float64,
    "upside": pl.Float64,
    "contribution": pl.Float64,
}
_SUMMARY_SCHEMA = {"model": pl.String, "value_per_share": pl.Float64, "upside_vs_price": pl.Float64}


def _per_share_gordon(inputs: v.FcffInputs) -> float:
    """FCFF Gordon value per share; shares always come from ``[market]``."""
    value = v.fcff_dcf(inputs)[1].per_share_gordon
    if value is None:
        raise ValueError("a per-share value needs shares")
    return value


@dataclass(frozen=True)
class ValuationRun:
    """Everything :func:`run` produces for one config.

    Attributes:
        config: The config that was run.
        wacc: The ``[wacc]`` result.
        inputs: The base FCFF inputs.
        projection, fcff: :func:`~markets_workbench.equity.valuation.fcff_dcf` output.
        scenarios, target: :func:`~markets_workbench.equity.valuation.scenario_target`
            output over each scenario's Gordon value per share; an empty frame and None
            without scenarios.
        grids: Grid name -> :func:`~markets_workbench.equity.valuation.sensitivity_grid`
            frame of the FCFF Gordon value per share (``per_share`` column).
        peers: :func:`~markets_workbench.equity.valuation.peer_multiples` frame, or None
            when no peers were given.
        residual_income, ddm, beneish, lbo: Model results when the table is present,
            with their projection frames alongside.
        merger_grid, merger_weighted: With ``[merger]``,
            :func:`~markets_workbench.equity.merger.merger_grid` over its premiums and
            synergies, and :func:`~markets_workbench.equity.merger.weighted_outcomes` of the
            FCFF Gordon value per share over its probabilities and premiums at zero
            synergies; None without the table.
    """

    config: ValuationConfig
    wacc: v.WaccResult
    inputs: v.FcffInputs
    projection: pl.DataFrame
    fcff: v.FcffValuation
    scenarios: pl.DataFrame
    target: v.ScenarioTarget | None
    grids: dict[str, pl.DataFrame]
    peers: pl.DataFrame | None = None
    residual_income: v.ResidualIncomeValuation | None = None
    residual_income_projection: pl.DataFrame | None = None
    ddm: v.DdmValuation | None = None
    ddm_projection: pl.DataFrame | None = None
    beneish: v.BeneishScore | None = None
    lbo: v.LboResult | None = None
    lbo_schedule: pl.DataFrame | None = None
    merger_grid: pl.DataFrame | None = None
    merger_weighted: pl.DataFrame | None = None

    def summary(self) -> pl.DataFrame:
        """One row per model with a value: [model, value_per_share, upside_vs_price].

        Models in order: fcff_gordon, fcff_exit, residual_income (value / shares), ddm,
        peer_<multiple> at the peer median, scenario_target. Upside = value / price - 1.
        """
        market = self.config.market
        rows: list[tuple[str, float | None]] = [
            ("fcff_gordon", self.fcff.per_share_gordon),
            ("fcff_exit", self.fcff.per_share_exit),
        ]
        if self.residual_income is not None:
            rows.append(("residual_income", self.residual_income.value / market.shares))
        if self.ddm is not None:
            rows.append(("ddm", self.ddm.value))
        if self.peers is not None:
            rows += [
                (f"peer_{r['multiple']}", r["per_share_mid"])
                for r in self.peers.iter_rows(named=True)
            ]
        if self.target is not None:
            rows.append(("scenario_target", self.target.target))
        kept = [(m, x) for m, x in rows if x is not None and math.isfinite(x)]
        return pl.DataFrame(
            [
                {"model": m, "value_per_share": x, "upside_vs_price": x / market.price - 1}
                for m, x in kept
            ],
            schema=_SUMMARY_SCHEMA,
        )


def horizon_label(years: float) -> str:
    """``[market] target_years`` as a label: 1 reads "12-month", 1.5 "18-month".

    A horizon that is not a whole number of months keeps one decimal, so two weeks
    (1/26 of a year) reads "0.5-month" rather than "0-month", and a positive horizon
    under 0.05 months (a day is 0.03) reads "<0.1-month".
    """
    months = 12 * years
    if abs(months - round(months)) < 1e-9:
        return f"{round(months)}-month"
    if months < 0.05:
        return "<0.1-month"
    return f"{months:.1f}-month"


def target_roll(config: ValuationConfig) -> float:
    """(1 + CAPM cost of equity) ** ``[market] target_years``: 1.0 for a value today."""
    years = config.market.target_years
    return (1 + config.cost_of_equity()) ** years if years else 1.0


def run(config: ValuationConfig, peers: pl.DataFrame | None = None) -> ValuationRun:
    """Run every model the config sets up.

    ``peers`` is a frame with any of ``ev_ebitda``, ``ev_sales``, ``pe`` and ``pb``
    (:func:`peers_for` builds it from the screen); None skips the peer multiples. Each
    scenario re-runs :func:`~markets_workbench.equity.valuation.fcff_dcf` with its overrides
    and contributes its Gordon value per share to the probability-weighted target.
    With ``[market] target_years`` above 0, each scenario value (and so the target) is
    grown by (1 + cost of equity) ** target_years (:func:`target_roll`); the FCFF rows of
    the summary stay values today.
    """
    inputs = config.fcff_inputs()
    projection, fcff = v.fcff_dcf(inputs)
    roll = target_roll(config)
    values = {
        name: (_per_share_gordon(config.fcff_inputs(**s.overrides)) * roll, s.probability)
        for name, s in config.scenarios.items()
    }
    if values:
        scenario_frame, target = v.scenario_target(values, current_price=config.market.price)
    else:
        scenario_frame, target = pl.DataFrame(schema=_SCENARIO_SCHEMA), None
    grids = {
        g.name: v.sensitivity_grid(
            inputs, model=_per_share_gordon, rows=g.rows, cols=g.cols, value_name="per_share"
        )
        for g in config.grids
    }
    peer_frame = None
    if peers is not None:
        m = config.multiples
        peer_frame = v.peer_multiples(
            peers,
            ebitda=m.ebitda,
            revenue=m.revenue if m.revenue is not None else inputs.revenue,
            earnings=m.earnings,
            book_value=m.book_value,
            net_debt=config.market.net_debt,
            other_claims=config.market.other_claims,
            shares=config.market.shares,
        )
    ri_inputs = config.residual_income_inputs()
    ri_proj, ri = v.residual_income(ri_inputs) if ri_inputs is not None else (None, None)
    ddm_inputs = config.ddm_inputs()
    ddm_proj, ddm = v.ddm(ddm_inputs) if ddm_inputs is not None else (None, None)
    lbo_inputs = config.lbo_inputs()
    lbo_schedule, lbo = v.simple_lbo(lbo_inputs) if lbo_inputs is not None else (None, None)
    years = config.beneish_years()
    beneish = None
    if years is not None and config.beneish is not None:
        beneish = v.beneish_m_score(*years, zero_change_as_one=config.beneish["zero_change_as_one"])
    merger_grid, merger_weighted = _merger_tables(config, fcff.per_share_gordon)
    return ValuationRun(
        config=config,
        wacc=config.wacc_result(),
        inputs=inputs,
        projection=projection,
        fcff=fcff,
        scenarios=scenario_frame,
        target=target,
        grids=grids,
        peers=peer_frame,
        residual_income=ri,
        residual_income_projection=ri_proj,
        ddm=ddm,
        ddm_projection=ddm_proj,
        beneish=beneish,
        lbo=lbo,
        lbo_schedule=lbo_schedule,
        merger_grid=merger_grid,
        merger_weighted=merger_weighted,
    )


def _merger_tables(
    config: ValuationConfig, standalone: float | None
) -> tuple[pl.DataFrame | None, pl.DataFrame | None]:
    """The ``[merger]`` grid and the probability-weighted table, (None, None) without it.

    The acquirer is ``[market]`` price and shares; the weighted table values each premium
    at zero synergies against ``standalone`` (the FCFF Gordon value per share) and is
    None when that value is missing or not finite.
    """
    deal = config.merger
    base = config.merger_inputs()
    if deal is None or base is None:
        return None, None
    grid = mg.merger_grid(base, premiums=deal.premiums, synergies=deal.synergies)
    if standalone is None or not math.isfinite(standalone):
        return grid, None
    weighted = mg.weighted_outcomes(
        base,
        standalone_per_share=standalone,
        premiums=deal.premiums,
        probabilities=deal.probabilities,
    )
    return grid, weighted


def write_outputs(result: ValuationRun, out_dir: Path) -> list[Path]:
    """Save the run's tables as CSVs under ``out_dir``, suffixed with the config's as_of.

    Files: ``projection``, ``summary``, ``scenarios``, ``peers`` (when peers were given),
    ``grid_<name>`` for each grid, and ``merger_grid`` and ``merger_weighted`` with a
    ``[merger]`` table, each as ``<name>_<as_of>.csv`` (today's date when the config has
    no as_of).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # as_of comes from the config file: it names files inside out_dir, never a folder.
    stamp = file_stem(result.config.company.as_of or date.today().isoformat())
    frames: dict[str, pl.DataFrame] = {
        "projection": result.projection,
        "summary": result.summary(),
        "scenarios": result.scenarios,
    }
    if result.peers is not None:
        frames["peers"] = result.peers
    frames |= {f"grid_{name}": frame for name, frame in result.grids.items()}
    if result.merger_grid is not None:
        frames["merger_grid"] = result.merger_grid
    if result.merger_weighted is not None:
        frames["merger_weighted"] = result.merger_weighted
    paths = []
    for name, frame in frames.items():
        path = out_dir / f"{name}_{stamp}.csv"
        frame.write_csv(path)
        paths.append(path)
    return paths
