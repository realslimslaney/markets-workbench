"""Validated bond inputs and one pure analysis result for CLI, UI and exports.

Formula implementations live in the pricing modules. Credit context follows the
fundamentals of credit analysis; neutral flags use editable defaults.
No analysis function fetches data. Treasury/OAS loading is explicit in data_inputs.
Quoted money is per 100, including horizon cash components and DV01. OAS is an index
comparison, not an option-adjusted valuation of this bond. Callable horizons assume
no exercise and curve risk keeps maturity cash flows fixed.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench import provenance
from markets_workbench.fixed_income import bond as pricing
from markets_workbench.fixed_income import credit, curve, returns, spreads
from markets_workbench.fixed_income.daycount import _date
from markets_workbench.fixed_income.schedule import Bond, CallOption

DEFAULTS_FILENAME = "bond_defaults.toml"
TABLES = ("bond", "market", "curve", "horizon", "thresholds", "view", "sources")
_KEYS = {
    "bond": {
        "issuer_ticker",
        "issuer_name",
        "description",
        "cusip",
        "coupon_rate",
        "maturity",
        "frequency",
        "day_count",
        "face",
        "seniority",
        "rating_moodys",
        "rating_sp",
        "rating_fitch",
        "rating_bucket",
        "calls",
    },
    "market": {"settlement", "clean_price", "yield", "price_source", "oas_index_bp", "source"},
    "curve": {"as_of", "par_yields", "source"},
    "horizon": {
        "years",
        "rate_shifts_bp",
        "spread_shifts_bp",
        "reinvestment_rate",
        "annual_default_probability",
        "loss_given_default",
    },
    "thresholds": {
        "spread_tolerance_bp",
        "min_breakeven_vs_12m_wide",
        "max_drawdown_return",
        "min_coverage_percentile",
        "leverage_max",
        "coverage_min",
    },
    "view": {"direction", "thesis", "risks"},
}


def default_path() -> Path:
    """Shipped defaults beside this module; external files may supply sibling defaults."""
    return Path(__file__).with_name(DEFAULTS_FILENAME)


def _table(value: Any, name: str, allowed: set[str] | None = None) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError(f"[{name}] must be a table")
    if allowed is not None and (unknown := set(value) - allowed):
        raise ValueError(f"[{name}] unknown keys: {', '.join(sorted(unknown))}")
    return dict(value)


def _number(value: Any, name: str, low: float | None = None, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if (low is not None and value < low) or (high is not None and value > high):
        raise ValueError(f"{name} must lie in [{low}, {high}]")
    return float(value)


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be text")
    return value


def _source(value: Any, name: str) -> str:
    source = _text(value, name)
    if source not in provenance.PUBLISHABLE_SOURCES | provenance.RESTRICTED_SOURCES.keys():
        raise ValueError(f"{name} is not a recognized provenance label")
    return source


def _day(value: Any, name: str) -> date:
    try:
        _date(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a TOML date without a time") from exc
    return value


def load_defaults(path: Path) -> dict[str, Any]:
    """Load editable defaults, rejecting misspelled tables and keys."""
    try:
        raw = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Cannot load bond defaults {path}: {exc}") from exc
    _table(raw, "defaults", {"horizon", "thresholds", "leverage_max", "coverage_min"})
    for name in ("horizon", "thresholds"):
        _table(raw.get(name, {}), name, _KEYS[name])
    return raw


@dataclass(frozen=True)
class BondTerms:
    """Contractual terms, optional issuer identifier and explicit agency ratings."""

    issuer_ticker: str
    issuer_name: str
    description: str
    cusip: str
    bond: Bond
    seniority: str
    rating_moodys: str
    rating_sp: str
    rating_fitch: str
    rating_bucket: str | None


@dataclass(frozen=True)
class MarketQuote:
    """Exactly one clean quote per 100 or annual street yield, and its source note."""

    settlement: date
    clean_price: float | None
    yield_: float | None
    price_source: str
    oas_index_bp: float | None = None
    source: str = "user"


@dataclass(frozen=True)
class HorizonSettings:
    """Month-aligned horizon, bp scenario shifts and decimal credit/reinvestment inputs."""

    years: float
    rate_shifts_bp: tuple[float, ...]
    spread_shifts_bp: tuple[float, ...]
    reinvestment_rate: float | None
    annual_default_probability: float
    loss_given_default: float


@dataclass(frozen=True)
class Thresholds:
    """Owner-editable neutral flag thresholds and indicative rating grids."""

    spread_tolerance_bp: float
    min_breakeven_vs_12m_wide: float
    max_drawdown_return: float
    min_coverage_percentile: float
    leverage_max: dict[str, float]
    coverage_min: dict[str, float]


@dataclass(frozen=True)
class View:
    """The owner's view, echoed verbatim and never inferred by the tool."""

    direction: str = ""
    thesis: str = ""
    risks: str = ""


@dataclass(frozen=True)
class BondConfig:
    """Validated analysis inputs; defaults are resolved before any calculation."""

    name: str
    terms: BondTerms
    market: MarketQuote
    curve: curve.ParCurve | None
    horizon: HorizonSettings
    thresholds: Thresholds
    view: View
    sources: dict[str, str]
    overrides: tuple[tuple[str, str], ...] = ()


def config_from_dict(raw: Mapping, *, defaults: Mapping, name: str) -> BondConfig:
    """Parse and validate every input; errors name the offending table or key."""
    raw = _table(raw, "bond file", set(TABLES))
    tables = {k: _table(raw.get(k, {}), k, _KEYS.get(k)) for k in TABLES}
    b, m, c = tables["bond"], tables["market"], tables["curve"]
    for table, fields in (("bond", ("coupon_rate", "maturity")), ("market", ("settlement",))):
        for field in fields:
            if field not in tables[table]:
                raise ValueError(f"[{table}] missing {field}")
    calls = b.get("calls", [])
    if not isinstance(calls, list):
        raise ValueError("[bond] calls must be an array")
    parsed_calls = []
    for item in calls:
        call = _table(item, "bond.calls", {"date", "price"})
        if set(call) != {"date", "price"}:
            raise ValueError("[bond] calls require date and price")
        parsed_calls.append(
            CallOption(
                _day(call["date"], "bond.calls.date"), _number(call["price"], "bond.calls.price")
            )
        )
    try:
        bond = Bond(
            _number(b["coupon_rate"], "bond.coupon_rate", 0),
            _day(b["maturity"], "bond.maturity"),
            frequency=b.get("frequency", 2),
            day_count=b.get("day_count", "30/360"),
            face=_number(b.get("face", 100), "bond.face", 0),
            calls=tuple(parsed_calls),
        )
    except ValueError as exc:
        raise ValueError(f"[bond] {exc}") from exc
    ratings = [
        _text(b.get(k, ""), f"bond.{k}") for k in ("rating_moodys", "rating_sp", "rating_fitch")
    ]
    bucket = b.get("rating_bucket")
    if bucket is not None and bucket not in curve.BUCKETS:
        raise ValueError("[bond] rating_bucket must be AAA, AA, A, BBB, BB, B or CCC")
    try:
        composite = curve.rating_bucket(*ratings)
    except ValueError as exc:
        raise ValueError(f"[bond] {exc}") from exc
    terms = BondTerms(
        _text(b.get("issuer_ticker", ""), "bond.issuer_ticker").strip().upper(),
        _text(b.get("issuer_name", ""), "bond.issuer_name"),
        _text(b.get("description", name), "bond.description"),
        _text(b.get("cusip", ""), "bond.cusip"),
        bond,
        _text(b.get("seniority", ""), "bond.seniority"),
        *ratings,
        bucket or composite,
    )
    if ("clean_price" in m) == ("yield" in m):
        raise ValueError("[market] requires exactly one of clean_price or yield")
    market = MarketQuote(
        _day(m["settlement"], "market.settlement"),
        _number(m["clean_price"], "market.clean_price") if "clean_price" in m else None,
        _number(m["yield"], "market.yield") if "yield" in m else None,
        _text(m.get("price_source", ""), "market.price_source"),
        _number(m["oas_index_bp"], "market.oas_index_bp", 0) if "oas_index_bp" in m else None,
        _source(m.get("source", "user"), "market.source"),
    )
    if market.clean_price is not None and market.clean_price <= 0:
        raise ValueError("[market] clean_price must be positive")
    par = None
    if c:
        if "as_of" not in c or "par_yields" not in c:
            raise ValueError("[curve] requires as_of and par_yields")
        source = _source(c.get("source", "user"), "curve.source")
        nodes = _table(c["par_yields"], "curve.par_yields")
        try:
            par = curve.par_curve_from_dict(
                {k: _number(v, f"curve.par_yields.{k}") for k, v in nodes.items()},
                _day(c["as_of"], "curve.as_of"),
                source,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"[curve] {exc}") from exc
        if par.as_of > market.settlement:
            raise ValueError("curve.as_of must not be after market.settlement")
    h = {**defaults.get("horizon", {}), **tables["horizon"]}
    horizon_years = _number(h.get("years", 1), "horizon.years")
    if horizon_years <= 0 or not math.isclose(
        horizon_years * 12, round(horizon_years * 12), rel_tol=0, abs_tol=1e-9
    ):
        raise ValueError("[horizon] years must be a positive multiple of 1/12")
    from markets_workbench.loans.core import add_months

    if add_months(market.settlement, round(horizon_years * 12)) >= bond.maturity:
        raise ValueError("[horizon] must precede bond.maturity")
    shifts = []
    for key, fallback in (("rate_shifts_bp", [-100, 0, 100]), ("spread_shifts_bp", [-50, 0, 50])):
        values = h.get(key, fallback)
        if not isinstance(values, list | tuple) or not values:
            raise ValueError(f"[horizon] {key} must be a nonempty array")
        numbers = tuple(_number(v, f"horizon.{key}") for v in values)
        if len(set(numbers)) != len(numbers):
            raise ValueError(f"[horizon] {key} must not contain duplicate shifts")
        shifts.append(numbers)
    horizon = HorizonSettings(
        horizon_years,
        *shifts,
        _number(h["reinvestment_rate"], "horizon.reinvestment_rate")
        if "reinvestment_rate" in h
        else None,
        _number(h.get("annual_default_probability", 0), "horizon.annual_default_probability", 0, 1),
        _number(h.get("loss_given_default", 0.6), "horizon.loss_given_default", 0, 1),
    )
    t = {**defaults.get("thresholds", {}), **tables["thresholds"]}
    limits = {
        "spread_tolerance_bp": (0, None),
        "min_breakeven_vs_12m_wide": (0, None),
        "max_drawdown_return": (-1, 1),
        "min_coverage_percentile": (0, 100),
    }
    numbers = {k: _number(t.get(k), f"thresholds.{k}", *limits[k]) for k in limits}
    grids = []
    for key in ("leverage_max", "coverage_min"):
        grid = _table(t.get(key, defaults.get(key, {})), key, set(curve.BUCKETS))
        if set(grid) != set(curve.BUCKETS):
            raise ValueError(f"[{key}] requires all seven rating buckets")
        grid = {b: _number(grid[b], f"{key}.{b}", 0) for b in curve.BUCKETS}
        values = list(grid.values())
        if values != sorted(values, reverse=key == "coverage_min"):
            raise ValueError(f"[{key}] must be monotonic in rating order")
        grids.append(grid)
    thresholds = Thresholds(**numbers, leverage_max=grids[0], coverage_min=grids[1])
    view = View(**{k: _text(v, f"view.{k}") for k, v in tables["view"].items()})
    if view.direction not in ("", "for", "against"):
        raise ValueError("[view] direction must be for, against or blank")
    sources = {k: _text(v, f"sources.{k}").strip() for k, v in tables["sources"].items()}
    required = {
        "bond.coupon_rate",
        "bond.maturity",
        "market.clean_price" if market.clean_price is not None else "market.yield",
    }
    if calls:
        required.add("bond.calls")
    if any(ratings) or bucket:
        required.add("bond.ratings")
    if c:
        required.add("curve.par_yields")
    if market.oas_index_bp is not None:
        required.add("market.oas_index_bp")
    if horizon.annual_default_probability:
        required.add("horizon.annual_default_probability")
    if missing := sorted(k for k in required if not sources.get(k)):
        raise ValueError(f"[sources] missing: {', '.join(missing)}")
    return BondConfig(name, terms, market, par, horizon, thresholds, view, sources)


def load_config(path: Path, *, defaults_path: Path | None = None) -> BondConfig:
    """Read a bond file, preferring explicit or sibling defaults, else the shipped defaults."""
    path = Path(path)
    sibling = path.parent / DEFAULTS_FILENAME
    defaults = load_defaults(defaults_path or (sibling if sibling.exists() else default_path()))
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ValueError(f"Cannot load bond file {path}: {exc}") from exc
    config = config_from_dict(raw, defaults=defaults, name=path.stem)
    return config


def derived_source(*sources: str) -> str:
    """Conservatively retain restrictions when a result combines sources."""
    for source in sources:
        if source not in provenance.PUBLISHABLE_SOURCES:
            return source
    return next((s for s in sources if s != "user"), "user")


@dataclass(frozen=True)
class BondRun:
    """One analysis shared by every presentation; curve and optional issuer are explicit."""

    config: BondConfig
    settlement: date
    par_curve: curve.ParCurve
    spot_curve: curve.SpotCurve
    price: pricing.BondPrice
    measures: pricing.RiskMeasures
    yields: pl.DataFrame
    spreads: spreads.SpreadMeasures
    effective_duration: float
    effective_convexity: float
    horizon: returns.HorizonReturn
    scenarios: pl.DataFrame
    oas: curve.OasStats | None
    issuer: credit.IssuerCredit | None
    consistency: pl.DataFrame | None

    def cash_flows(self) -> pl.DataFrame:
        """Quote-scale cash flows with present values at the fitted maturity yield."""
        return pricing.cash_flow_frame(
            self.config.terms.bond, self.measures.ytm, self.settlement
        ).with_columns(pl.lit(self.config.market.source).alias("source"))

    def measures_frame(self) -> pl.DataFrame:
        """Numeric price/risk/spread/return measures, units and derived provenance."""
        rows = []
        quote_source = self.config.market.source
        curve_source = derived_source(quote_source, self.par_curve.source)
        for key, value in self.measures.as_dict().items():
            unit = (
                "per_100"
                if key in ("dirty_price", "clean_price", "accrued", "dv01")
                else "years_squared"
                if "convexity" in key
                else "years"
                if "duration" in key
                else "decimal"
            )
            rows.append((key, value, unit, quote_source))
        for key in ("g_spread", "g_spread_to_worst", "z_spread"):
            rows.append((key, getattr(self.spreads, key), "decimal", curve_source))
        rows += [
            ("ytw", self.spreads.ytw, "decimal", quote_source),
            ("effective_duration", self.effective_duration, "years", curve_source),
            ("effective_convexity", self.effective_convexity, "years_squared", curve_source),
            ("dv01_per_million", self.measures.dv01 * 10000, "per_1000000", quote_source),
        ]
        for key, value in self.horizon.as_dict().items():
            if isinstance(value, float):
                unit = (
                    "bp"
                    if key.endswith("_bp")
                    else "per_100"
                    if key in ("start_dirty", "end_dirty", "coupons_received", "reinvestment_income")
                    else "years_squared"
                    if "convexity" in key
                    else "years"
                    if key in ("horizon_years", "end_modified_duration")
                    else "decimal"
                )
                rows.append((f"horizon_{key}", value, unit, curve_source))
        if self.oas and self.oas.latest_bp is not None:
            for key, value in self.oas.as_dict().items():
                if key.endswith("_bp") or key == "percentile_12m":
                    rows.append(
                        (
                            f"oas_{key}",
                            value,
                            "percentile" if key == "percentile_12m" else "bp",
                            self.oas.source,
                        )
                    )
        return pl.DataFrame(
            rows,
            schema={
                "measure": pl.String,
                "value": pl.Float64,
                "unit": pl.String,
                "source": pl.String,
            },
            orient="row",
        )

    def flags(self) -> pl.DataFrame:
        """Six neutral driver readings, with unavailable inputs explicitly marked n/a."""
        h, t, o = self.horizon, self.config.thresholds, self.oas
        latest = o.latest_bp if o else None
        gap = self.spreads.g_spread * 10000 - latest if latest is not None else None
        spread_reading = (
            "n/a"
            if gap is None
            else "wide"
            if gap > t.spread_tolerance_bp
            else "tight"
            if gap < -t.spread_tolerance_bp
            else "in line"
        )
        worst = self.scenarios.filter(pl.col("solved"))["total_return"].min()
        roll = h.income_return + h.roll_return
        credit_reading = "n/a"
        if self.issuer:
            row = self.issuer.comparison.filter(pl.col("factor") == "interest_coverage").row(
                0, named=True
            )
            pct, m = row["percentile_favorable"], self.issuer.metrics
            falling, debt_change = m.get("f_leverage_falling"), m.get("debt_change_1y")
            if pct is not None and (falling is not None or debt_change is not None):
                credit_reading = (
                    "improving"
                    if falling == 1 and pct >= t.min_coverage_percentile
                    else "deteriorating"
                    if debt_change is not None and debt_change > 0 and pct < t.min_coverage_percentile
                    else "mixed"
                )
        wide = (
            o.high_12m_bp - latest if o and o.high_12m_bp is not None and latest is not None else None
        )
        ratio = h.breakeven_spread_widening_bp / wide if wide is not None and wide > 0 else None
        consistency_reading, checks = "n/a", None
        if self.consistency is not None:
            valid = self.consistency.filter(pl.col("consistent").is_not_null())
            checks = float(valid["consistent"].sum()) if valid.height else None
            consistency_reading = (
                "n/a"
                if valid.is_empty()
                else "consistent"
                if valid.height == 3 and checks == 3
                else "; ".join(valid.filter(~pl.col("consistent"))["reading"].to_list())
                or "partial data"
            )
        curve_source = derived_source(self.config.market.source, self.par_curve.source)
        index_source = derived_source(curve_source, "fred_restricted")
        rows = [
            ("spread_vs_bucket", spread_reading, gap, t.spread_tolerance_bp, index_source),
            (
                "carry_and_roll",
                "positive" if roll >= 0 else "negative",
                roll,
                0.0,
                curve_source,
            ),
            (
                "duration_risk",
                "n/a"
                if worst is None
                else "within limit"
                if worst >= t.max_drawdown_return
                else "exceeds limit",
                worst,
                t.max_drawdown_return,
                curve_source,
            ),
            ("credit_trend", credit_reading, None, t.min_coverage_percentile, "edgar"),
            (
                "breakeven_widening",
                "n/a"
                if wide is None
                else "covers the 12-month wide"
                if (
                    h.breakeven_spread_widening_bp >= 0
                    if wide <= 0
                    else ratio >= t.min_breakeven_vs_12m_wide
                )
                else "does not cover",
                ratio,
                t.min_breakeven_vs_12m_wide,
                index_source,
            ),
            ("rating_consistency", consistency_reading, checks, 3.0, index_source),
        ]
        return pl.DataFrame(
            [(*r[:4], r[1], r[4]) for r in rows],
            schema={
                "driver": pl.String,
                "reading": pl.String,
                "value": pl.Float64,
                "threshold": pl.Float64,
                "flag": pl.String,
                "source": pl.String,
            },
            orient="row",
        )


def run(
    config: BondConfig,
    *,
    scores: pl.DataFrame | None = None,
    par_curve: curve.ParCurve | None = None,
    oas_history: pl.DataFrame | None = None,
) -> BondRun:
    """Pure analysis; absent issuer or OAS never blocks otherwise valid bond math."""
    par = config.curve if config.curve is not None else par_curve
    if par is None:
        raise ValueError("No Treasury curve: set FRED_API_KEY or add a [curve] table")
    b, m, h = config.terms.bond, config.market, config.horizon
    if par.as_of > m.settlement:
        raise ValueError("Treasury curve date must not be after settlement")
    risk = pricing.risk_measures(b, m.settlement, clean_price=m.clean_price, yield_=m.yield_)
    price = pricing.price_from_yield(b, risk.ytm, m.settlement)
    spot = curve.bootstrap_spots(par)
    spread = spreads.spread_measures(b, price.clean, m.settlement, par, spot)
    kwargs = dict(
        horizon_years=h.years,
        reinvestment_rate=h.reinvestment_rate,
        annual_default_probability=h.annual_default_probability,
        loss_given_default=h.loss_given_default,
    )
    horizon = returns.horizon_return(b, price.clean, m.settlement, par, **kwargs)
    scenarios = returns.scenario_grid(
        b,
        price.clean,
        m.settlement,
        par,
        rate_shifts_bp=h.rate_shifts_bp,
        spread_shifts_bp=h.spread_shifts_bp,
        **kwargs,
    ).with_columns(pl.lit(derived_source(m.source, par.source)).alias("source"))
    history = (
        pl.DataFrame(schema=curve.OAS_SCHEMA)
        if oas_history is None or oas_history.is_empty()
        else oas_history
    )
    history = history.filter(pl.col("date") <= m.settlement)
    bucket = config.terms.rating_bucket
    selected = history.filter(pl.col("bucket") == bucket) if bucket else history.clear()
    oas = (
        replace(
            curve.oas_statistics(selected, m.settlement, latest_override_bp=m.oas_index_bp),
            bucket=bucket,
        )
        if bucket or m.oas_index_bp is not None
        else None
    )
    issuer = None
    if scores is not None:
        scores = credit.available_as_of(scores, m.settlement)
    if (
        scores is not None
        and not scores.is_empty()
        and "ticker" in scores.columns
        and config.terms.issuer_ticker
    ):
        if scores.filter(
            pl.col("ticker").cast(pl.String).str.to_uppercase() == config.terms.issuer_ticker
        ).height:
            issuer = credit.issuer_view(scores, config.terms.issuer_ticker)
    consistency = None
    if issuer and bucket:
        oas_map = {
            r["bucket"]: r["oas_bp"]
            for r in history.filter(pl.col("oas_bp").is_finite())
            .sort("date")
            .unique("bucket", keep="last")
            .iter_rows(named=True)
        }
        if oas and oas.latest_bp is not None:
            oas_map[bucket] = oas.latest_bp
        consistency = credit.rating_consistency(
            bucket=bucket,
            g_spread_bp=spread.g_spread * 10000,
            oas_by_bucket=oas_map,
            leverage=issuer.metrics["net_debt_to_ebitda"],
            coverage=issuer.metrics["interest_coverage"],
            tolerance_bp=config.thresholds.spread_tolerance_bp,
            leverage_max=config.thresholds.leverage_max,
            coverage_min=config.thresholds.coverage_min,
        )
        consistency = consistency.with_columns(
            pl.when(pl.col("check") == "spread_vs_bucket")
            .then(pl.lit(derived_source(m.source, par.source, "fred_restricted")))
            .otherwise(pl.col("source"))
            .alias("source")
        )
    return BondRun(
        config,
        m.settlement,
        par,
        spot,
        price,
        risk,
        pricing.yields_to_redemption(b, price.clean, m.settlement).with_columns(
            pl.lit(m.source).alias("source")
        ),
        spread,
        spreads.effective_duration(b, price.clean, m.settlement, spot),
        spreads.effective_convexity(b, price.clean, m.settlement, spot),
        horizon,
        scenarios,
        oas,
        issuer,
        consistency,
    )


def live_config(
    config: BondConfig, *, settlement: date, clean_price: float, horizon_months: int
) -> BondConfig:
    """Temporary quote/date/horizon overrides, with original source notes retained as context."""
    _day(settlement, "market.settlement")
    if isinstance(horizon_months, bool) or not isinstance(horizon_months, int) or horizon_months <= 0:
        raise ValueError("horizon months must be a positive integer")
    from markets_workbench.loans.core import add_months

    if add_months(settlement, horizon_months) >= config.terms.bond.maturity:
        raise ValueError("[horizon] must precede bond.maturity")
    price = _number(clean_price, "market.clean_price")
    if price <= 0:
        raise ValueError("market.clean_price must be positive")
    changes = []
    original_price = (
        config.market.clean_price
        if config.market.clean_price is not None
        else pricing.price_from_yield(
            config.terms.bond, config.market.yield_, config.market.settlement
        ).clean
    )
    if settlement != config.market.settlement:
        changes.append(("market.settlement", settlement.isoformat()))
    if price != original_price:
        changes.append(("market.clean_price", repr(price)))
    if not math.isclose(horizon_months / 12, config.horizon.years):
        changes.append(("horizon.years", repr(horizon_months / 12)))
    sources = dict(config.sources)
    original = sources.pop("market.yield", None) or sources.get(
        "market.clean_price", config.market.price_source
    )
    if config.market.yield_ is not None:
        original = (
            f"Clean quote calculated from saved yield {config.market.yield_:g}; source: {original}"
        )
    if changes:
        sources["market.clean_price"] = f"Workbench what-if inputs; saved quote source: {original}"
    else:
        sources["market.clean_price"] = original
    price_source = (
        f"Workbench what-if; saved quote source: {config.market.price_source}"
        if changes
        else config.market.price_source
    )
    return replace(
        config,
        market=replace(
            config.market,
            settlement=settlement,
            clean_price=price,
            yield_=None,
            price_source=price_source,
        ),
        horizon=replace(config.horizon, years=horizon_months / 12),
        sources=sources,
        overrides=tuple(changes),
    )


def render_summary(result: BondRun) -> str:
    """Markdown summary of this exact run, including the owner's verbatim view."""
    from markets_workbench.fixed_income.reporting import render_summary as render

    return render(result)


def write_outputs(result: BondRun, out_dir: Path) -> list[Path]:
    """Write the shared CSV/Markdown/effective-input artifacts, with settlement stamps."""
    from markets_workbench.fixed_income.reporting import output_files, pdf_name

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, data in output_files(result).items():
        path = out_dir / name
        path.write_bytes(data)
        paths.append(path)
    # Remove only known outputs for this settlement. Preserve other dates and user files.
    stamp = result.settlement.isoformat()
    retained = {p.name for p in paths}
    for name in (f"credit_{stamp}.csv", f"consistency_{stamp}.csv", pdf_name(result)):
        if name not in retained:
            (out_dir / name).unlink(missing_ok=True)
    return paths


TEMPLATE = """# Fill the commented required inputs and their source notes before running.
[bond]
issuer_ticker = {ticker}
issuer_name = {issuer}
description = ""
# coupon_rate =
# maturity = 2031-11-15
frequency = 2
day_count = "30/360"
face = 100
# calls = [{{ date = 2030-11-15, price = 100 }}]

[market]
# settlement = 2026-11-15
# clean_price =
# yield =
price_source = ""
source = "user" # Provenance label: where the quotes came from (user, fred, yfinance).

# Optional [curve] with as_of and par_yields enables offline analysis.
[view]
direction = ""
thesis = ""
risks = ""

[sources]
"bond.coupon_rate" = ""
"bond.maturity" = ""
"market.clean_price" = ""
"""


def scaffold(name: str, row: Mapping[str, Any] | None = None) -> str:
    """Template with optional issuer identity; bond and market observations remain unfilled."""
    import json

    row = row or {}
    return TEMPLATE.format(
        ticker=json.dumps(str(row.get("ticker") or "")),
        issuer=json.dumps(str(row.get("company_name") or "")),
    )
