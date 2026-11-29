"""Segment DCF: one company valued as the sum of its businesses (pure, plus file I/O).

The layout follows the segment valuation workbooks Aswath Damodaran publishes, which
value each business and an expansion bucket on one free-cash-flow line. Each
:class:`Segment` has a base revenue, a revenue target for the final explicit year, a
base and a target operating margin and its own sales-to-capital ratios; the company
shares one tax path, one cost of capital path and one terminal value. With n explicit
years and a switch year k (5 of 10 in the workbook), for year t = 1 .. n:

- Revenue, by the segment's ``shape``. ``catch_up``: the year-k value is
  base + (target - base) x ``mid_share`` (one third); within each stage of m years, year
  j closes (j + 1) / (2m) of the remaining gap to the stage's end value (0.2, 0.3, 0.4,
  0.5 over five years) and the stage's last year lands on it. ``late_linear``: the base
  through year k, then equal steps to the target in year n. ``linear``: equal steps from
  the base to the target. A listed ``revenue_path`` replaces the shape.
- Operating margin: target - (target - base) x (n - t) / n, a straight line to the target.
- EBIT = sum over segments of revenue x margin.
- Tax rate: ``tax_rate`` through year k, then equal steps to ``marginal_tax_rate`` in
  year n. A loss carried forward shields EBIT first: after-tax EBIT is EBIT while the
  balance covers it, else EBIT - (EBIT - balance) x rate; a loss adds to the balance.
- Reinvestment = sum over segments of (revenue_t - revenue_{t-1}) / sales to capital,
  with ``sales_to_capital`` through year k and ``sales_to_capital_late`` after.
- FCFF = after-tax EBIT - reinvestment.
- Cost of capital: ``cost_of_capital`` through year k, then equal steps to
  ``terminal_cost_of_capital`` in year n; the discount factor compounds the yearly rates.

Terminal year: revenue grows at ``terminal_growth`` g at the year-n margins, EBIT is
taxed at the marginal rate, reinvestment is (g / ``terminal_roic``) x after-tax EBIT
(zero when g is not positive), and terminal value = FCFF / (terminal cost of capital - g),
discounted at the year-n factor. Operating value is the present value of the explicit
FCFF plus the terminal value, weighted with ``failure_recovery`` of itself at
``failure_probability``. Equity = operating value - debt - minority interests + cash +
IPO proceeds + non-operating assets. With IPO proceeds P raised at the value per share v,
v = equity / (shares + P / v), so v = (equity - P) / shares.

:func:`segment_dcf` runs the model and also splits the operating value by segment: a
segment's own EBIT is taxed at the company's effective rate of the year (so a loss-making
segment is credited with the tax it saves the others), its own reinvestment is charged to
it, and its share of the terminal value follows its terminal after-tax EBIT. The parts
sum to the operating value. :func:`load_config` reads
``workspace/segments/<name>.toml`` and :func:`write_outputs` saves the
tables. Money is in dollars, rates are annual decimals. Rules in
``docs/explanation/methodology.md`` section on segment DCFs.
"""

from __future__ import annotations

import math
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import polars as pl

from markets_workbench.equity.filenames import file_stem

#: Revenue shapes a segment can take.
SHAPES: tuple[str, ...] = ("catch_up", "late_linear", "linear")
#: Share of the base-to-target gap a ``catch_up`` segment has closed by the switch year.
MID_SHARE = 1 / 3
#: The line that carries cash, debt and the other claims in :attr:`SegmentResult.by_segment`.
NET_CLAIMS = "net cash and other claims"


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class Segment:
    """One business of the company.

    Args:
        name: key of the segment (``launch``); ``label`` is the display name.
        revenue: base-year revenue, dollars.
        target_revenue: revenue in the final explicit year, dollars.
        margin: base-year operating margin, decimal.
        target_margin: operating margin in the final explicit year, decimal.
        sales_to_capital: revenue added per dollar reinvested, through the switch year.
        sales_to_capital_late: the same after the switch year; ``sales_to_capital`` when
            None.
        shape: one of :data:`SHAPES`.
        revenue_path: revenue in each explicit year, dollars; replaces the shape.
        mid_share: share of the gap closed by the switch year under ``catch_up``.
    """

    name: str
    revenue: float
    target_revenue: float
    margin: float
    target_margin: float
    sales_to_capital: float
    sales_to_capital_late: float | None = None
    shape: str = "catch_up"
    revenue_path: tuple[float, ...] = ()
    mid_share: float = MID_SHARE
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "revenue_path", tuple(float(x) for x in self.revenue_path))
        if not self.label:
            object.__setattr__(self, "label", self.name.replace("_", " ").title())
        if self.shape not in SHAPES:
            raise ValueError(f"{self.name}: shape must be one of {list(SHAPES)}")
        for key in ("revenue", "target_revenue", "margin", "target_margin", "mid_share"):
            if not _finite(getattr(self, key)):
                raise ValueError(f"{self.name}: {key} must be a finite number")
        if self.revenue < 0 or self.target_revenue < 0:
            raise ValueError(f"{self.name}: revenue and target_revenue must not be negative")
        if not 0 <= self.mid_share <= 1:
            raise ValueError(f"{self.name}: mid_share must be between 0 and 1")
        for key in ("sales_to_capital", "sales_to_capital_late"):
            value = getattr(self, key)
            if value is not None and not (_finite(value) and value > 0):
                raise ValueError(f"{self.name}: {key} must be positive")
        if any(x < 0 for x in self.revenue_path):
            raise ValueError(f"{self.name}: revenue_path must not be negative")

    @property
    def late_sales_to_capital(self) -> float:
        late = self.sales_to_capital_late
        return self.sales_to_capital if late is None else late


def _stage(start: float, end: float, years: int) -> list[float]:
    """A catch-up stage: year j closes (j + 1) / (2 x years) of the gap left; the last lands."""
    out, level = [], start
    for j in range(1, years + 1):
        level = end if j == years else level + (end - level) * (j + 1) / (2 * years)
        out.append(level)
    return out


def revenue_path(segment: Segment, years: int, switch_year: int) -> tuple[float, ...]:
    """Revenue of ``segment`` in each of ``years`` explicit years (rules in the module text)."""
    if segment.revenue_path:
        if len(segment.revenue_path) != years:
            raise ValueError(
                f"{segment.name}: revenue_path has {len(segment.revenue_path)} values but the "
                f"model runs {years} years"
            )
        return segment.revenue_path
    base, target = segment.revenue, segment.target_revenue
    late = years - switch_year
    if segment.shape == "linear":
        return tuple(base + (target - base) * t / years for t in range(1, years + 1))
    if segment.shape == "late_linear":
        steps = [base + (target - base) * j / late for j in range(1, late + 1)]
        return tuple([base] * switch_year + steps)
    middle = base + (target - base) * segment.mid_share
    return tuple(_stage(base, middle, switch_year) + _stage(middle, target, late))


def margin_path(segment: Segment, years: int) -> tuple[float, ...]:
    """Operating margin in each explicit year: a straight line from the base to the target."""
    gap = segment.target_margin - segment.margin
    return tuple(segment.target_margin - gap * (years - t) / years for t in range(1, years + 1))


def _glide(start: float, end: float, years: int, switch_year: int) -> tuple[float, ...]:
    """``start`` through the switch year, then equal steps to ``end`` in the final year."""
    late = years - switch_year
    return tuple(
        start if t <= switch_year else start + (end - start) * (t - switch_year) / late
        for t in range(1, years + 1)
    )


@dataclass(frozen=True)
class SegmentModel:
    """The company-level inputs around the segments.

    Args:
        segments: the businesses, in display order; names unique.
        cost_of_capital: discount rate through the switch year.
        terminal_cost_of_capital: discount rate in the final year and after.
        terminal_growth: growth in perpetuity, below the terminal cost of capital.
        terminal_roic: return on capital in perpetuity; sets terminal reinvestment.
        tax_rate: effective tax rate through the switch year.
        marginal_tax_rate: tax rate in the final year and after.
        years: explicit years.
        switch_year: last year of the first stage, from 1 to ``years`` - 1.
        nol: loss carried forward into year 1, dollars.
        failure_probability: chance the business fails; ``failure_recovery`` is the share
            of the going-concern value recovered if it does.
        debt, cash, minority_interests, non_operating_assets: claims and assets, dollars.
        ipo_proceeds: cash an offering will add, raised at the value per share.
        shares: shares outstanding before any offering.
        price: market price per share, for the upside; optional.
    """

    segments: tuple[Segment, ...]
    cost_of_capital: float
    terminal_cost_of_capital: float
    terminal_growth: float
    terminal_roic: float
    tax_rate: float
    marginal_tax_rate: float
    shares: float
    years: int = 10
    switch_year: int = 5
    nol: float = 0.0
    failure_probability: float = 0.0
    failure_recovery: float = 0.5
    debt: float = 0.0
    cash: float = 0.0
    ipo_proceeds: float = 0.0
    minority_interests: float = 0.0
    non_operating_assets: float = 0.0
    price: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "segments", tuple(self.segments))
        if not self.segments:
            raise ValueError("give at least one segment")
        names = [s.name for s in self.segments]
        if len(set(names)) != len(names):
            raise ValueError(f"segment names repeat: {names}")
        for key in ("years", "switch_year"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{key} must be a whole number")
        if self.years < 2 or not 1 <= self.switch_year < self.years:
            raise ValueError("years must be at least 2 and switch_year from 1 to years - 1")
        for f in fields(self):
            value = getattr(self, f.name)
            if (
                f.name in ("segments", "price")
                or isinstance(value, int)
                and f.name
                in (
                    "years",
                    "switch_year",
                )
            ):
                continue
            if not _finite(value):
                raise ValueError(f"{f.name} must be a finite number")
        if self.price is not None and not (_finite(self.price) and self.price > 0):
            raise ValueError("price must be positive when given")
        if self.shares <= 0:
            raise ValueError("shares must be positive")
        if self.terminal_growth >= self.terminal_cost_of_capital:
            raise ValueError("terminal_growth must be below terminal_cost_of_capital")
        if self.terminal_roic <= 0:
            raise ValueError("terminal_roic must be positive")
        if min(self.cost_of_capital, self.terminal_cost_of_capital) <= -1:
            raise ValueError("the cost of capital must exceed -100%")
        for key in ("tax_rate", "marginal_tax_rate", "failure_probability", "failure_recovery"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be between 0 and 1")
        if self.nol < 0:
            raise ValueError("nol must be zero or positive")
        for segment in self.segments:
            revenue_path(segment, self.years, self.switch_year)


@dataclass(frozen=True)
class SegmentResult:
    """A run of :func:`segment_dcf`.

    ``projection`` has one row per explicit year (year, revenue, revenue_growth, margin,
    ebit, tax_rate, nopat, reinvestment, fcff, cost_of_capital, discount_factor, pv_fcff).
    ``segment_projection`` has one row per year and segment (year, segment, label,
    revenue, margin, ebit, nopat, reinvestment, fcff, pv_fcff). ``by_segment`` has one row
    per segment plus :data:`NET_CLAIMS` (segment, label, revenue, target_revenue,
    pv_explicit, pv_terminal, value, share_of_operating_value, per_share).
    """

    model: SegmentModel
    projection: pl.DataFrame
    segment_projection: pl.DataFrame
    by_segment: pl.DataFrame
    terminal_revenue: float
    terminal_fcff: float
    terminal_value: float
    pv_terminal: float
    pv_explicit: float
    operating_value: float
    equity_value: float
    per_share: float
    shares_after_offering: float | None

    @property
    def upside(self) -> float | None:
        """Value per share over the price, less one; None without a price."""
        price = self.model.price
        return None if price is None else self.per_share / price - 1

    @property
    def terminal_share(self) -> float | None:
        """Present value of the terminal value over the going-concern value."""
        total = self.pv_explicit + self.pv_terminal
        return None if total == 0 else self.pv_terminal / total


def segment_dcf(model: SegmentModel) -> SegmentResult:
    """Value the company and split the operating value by segment (formulas in the module text)."""
    n, k = model.years, model.switch_year
    tax = _glide(model.tax_rate, model.marginal_tax_rate, n, k)
    rate = _glide(model.cost_of_capital, model.terminal_cost_of_capital, n, k)
    revenue = {s.name: revenue_path(s, n, k) for s in model.segments}
    margin = {s.name: margin_path(s, n) for s in model.segments}

    rows, long_rows = [], []
    factor, balance = 1.0, model.nol
    previous_total = sum(s.revenue for s in model.segments)
    explicit = dict.fromkeys(revenue, 0.0)
    for t in range(1, n + 1):
        i = t - 1
        ebit = {s.name: revenue[s.name][i] * margin[s.name][i] for s in model.segments}
        total_ebit = sum(ebit.values())
        if total_ebit > 0:
            taxed = max(total_ebit - balance, 0.0)
            nopat = total_ebit - taxed * tax[i]
            balance = max(balance - total_ebit, 0.0)
        else:
            nopat = total_ebit
            balance -= total_ebit
        # The company's effective rate of the year, applied to each segment's own EBIT.
        effective = (total_ebit - nopat) / total_ebit if total_ebit > 0 else 0.0
        factor /= 1 + rate[i]
        reinvestment = {}
        for s in model.segments:
            before = s.revenue if t == 1 else revenue[s.name][i - 1]
            ratio = s.sales_to_capital if t <= k else s.late_sales_to_capital
            reinvestment[s.name] = (revenue[s.name][i] - before) / ratio
            own_nopat = ebit[s.name] * (1 - effective)
            own_fcff = own_nopat - reinvestment[s.name]
            explicit[s.name] += own_fcff * factor
            long_rows.append(
                {
                    "year": t,
                    "segment": s.name,
                    "label": s.label,
                    "revenue": revenue[s.name][i],
                    "margin": margin[s.name][i],
                    "ebit": ebit[s.name],
                    "nopat": own_nopat,
                    "reinvestment": reinvestment[s.name],
                    "fcff": own_fcff,
                    "pv_fcff": own_fcff * factor,
                }
            )
        total_revenue = sum(revenue[name][i] for name in revenue)
        total_reinvestment = sum(reinvestment.values())
        fcff = nopat - total_reinvestment
        rows.append(
            {
                "year": t,
                "revenue": total_revenue,
                "revenue_growth": (
                    total_revenue / previous_total - 1 if previous_total > 0 else None
                ),
                "margin": total_ebit / total_revenue if total_revenue > 0 else None,
                "ebit": total_ebit,
                "tax_rate": tax[i],
                "nopat": nopat,
                "reinvestment": total_reinvestment,
                "fcff": fcff,
                "cost_of_capital": rate[i],
                "discount_factor": factor,
                "pv_fcff": fcff * factor,
            }
        )
        previous_total = total_revenue

    g, roic = model.terminal_growth, model.terminal_roic
    keep = 1 - g / roic if g > 0 else 1.0
    spread = model.terminal_cost_of_capital - g
    terminal = {}
    for s in model.segments:
        after_tax = revenue[s.name][-1] * (1 + g) * margin[s.name][-1]
        terminal[s.name] = after_tax * (1 - model.marginal_tax_rate) * keep / spread * factor
    terminal_revenue = sum(revenue[name][-1] for name in revenue) * (1 + g)
    pv_terminal = sum(terminal.values())
    terminal_value = pv_terminal / factor
    pv_explicit = sum(row["pv_fcff"] for row in rows)
    going = pv_explicit + pv_terminal
    p = model.failure_probability
    operating = going * (1 - p) + going * model.failure_recovery * p
    scale = operating / going if going != 0 else 1.0
    claims = (
        model.cash
        + model.ipo_proceeds
        + model.non_operating_assets
        - model.debt
        - model.minority_interests
    )
    equity = operating + claims
    per_share = (equity - model.ipo_proceeds) / model.shares
    shares_after = (
        model.shares + model.ipo_proceeds / per_share
        if model.ipo_proceeds and per_share > 0
        else None
    )
    # Per share, the offering's cash and the shares it adds cancel, so the claims line
    # carries the claims net of the proceeds.
    parts = []
    for s in model.segments:
        value = (explicit[s.name] + terminal[s.name]) * scale
        parts.append(
            {
                "segment": s.name,
                "label": s.label,
                "revenue": s.revenue,
                "target_revenue": revenue[s.name][-1],
                "pv_explicit": explicit[s.name] * scale,
                "pv_terminal": terminal[s.name] * scale,
                "value": value,
                "share_of_operating_value": value / operating if operating != 0 else None,
                "per_share": value / model.shares,
            }
        )
    parts.append(
        {
            "segment": NET_CLAIMS,
            "label": NET_CLAIMS.capitalize(),
            "revenue": None,
            "target_revenue": None,
            "pv_explicit": None,
            "pv_terminal": None,
            "value": claims,
            "share_of_operating_value": None,
            "per_share": (claims - model.ipo_proceeds) / model.shares,
        }
    )
    schema = {
        "segment": pl.Utf8,
        "label": pl.Utf8,
        "revenue": pl.Float64,
        "target_revenue": pl.Float64,
        "pv_explicit": pl.Float64,
        "pv_terminal": pl.Float64,
        "value": pl.Float64,
        "share_of_operating_value": pl.Float64,
        "per_share": pl.Float64,
    }
    return SegmentResult(
        model=model,
        projection=pl.DataFrame(rows),
        segment_projection=pl.DataFrame(long_rows),
        by_segment=pl.DataFrame(parts, schema=schema),
        terminal_revenue=terminal_revenue,
        terminal_fcff=terminal_value * spread,
        terminal_value=terminal_value,
        pv_terminal=pv_terminal,
        pv_explicit=pv_explicit,
        operating_value=operating,
        equity_value=equity,
        per_share=per_share,
        shares_after_offering=shares_after,
    )


def with_segment(model: SegmentModel, name: str, **changes: Any) -> SegmentModel:
    """``model`` with the fields in ``changes`` replaced on the segment called ``name``."""
    if name not in {s.name for s in model.segments}:
        raise ValueError(f"no segment named {name!r}")
    return replace(
        model,
        segments=tuple(replace(s, **changes) if s.name == name else s for s in model.segments),
    )


# ------------------------------------------------------------------ config files


@dataclass(frozen=True)
class SegmentConfig:
    """A parsed segment file: who it describes, where it came from, and the model."""

    ticker: str
    name: str
    as_of: str
    label: str
    source: str
    model: SegmentModel
    notes: dict[str, str] = field(default_factory=dict)


_MODEL_KEYS = tuple(f.name for f in fields(SegmentModel) if f.name != "segments")
_SEGMENT_KEYS = tuple(f.name for f in fields(Segment) if f.name != "name")
_SEGMENT_TEXT = ("description", "source")


def config_from_dict(raw: Mapping[str, Any]) -> SegmentConfig:
    """Validate a parsed segment file (the :func:`tomllib.loads` dict).

    Tables: ``[company]`` (ticker; name, as_of, label and source optional), ``[model]``
    (the :class:`SegmentModel` fields) and one ``[segments.<name>]`` per business (the
    :class:`Segment` fields plus optional ``description`` and ``source`` text, kept in
    :attr:`SegmentConfig.notes`). Raises ValueError naming an unknown table or key, a
    missing value, or an input the model rejects.
    """
    unknown = sorted(set(raw) - {"company", "model", "segments"})
    if unknown:
        raise ValueError(f"unknown tables {unknown}; allowed: company, model, segments")
    for table in ("company", "model", "segments"):
        if not isinstance(raw.get(table), Mapping) or not raw[table]:
            raise ValueError(f"[{table}] is required")
    company, inputs = raw["company"], dict(raw["model"])
    if "ticker" not in company:
        raise ValueError("[company] needs a ticker")
    extra = sorted(set(inputs) - set(_MODEL_KEYS))
    if extra:
        raise ValueError(f"[model] has unknown keys {extra}; allowed: {sorted(_MODEL_KEYS)}")
    segments, notes = [], {}
    for name, table in raw["segments"].items():
        if not isinstance(table, Mapping):
            raise ValueError(f"[segments.{name}] must be a table")
        extra = sorted(set(table) - set(_SEGMENT_KEYS) - set(_SEGMENT_TEXT))
        if extra:
            raise ValueError(
                f"[segments.{name}] has unknown keys {extra}; allowed: "
                f"{sorted((*_SEGMENT_KEYS, *_SEGMENT_TEXT))}"
            )
        values = {key: val for key, val in table.items() if key in _SEGMENT_KEYS}
        if "revenue_path" in values:
            values["revenue_path"] = tuple(values["revenue_path"])
        try:
            segments.append(Segment(name=str(name), **values))
        except TypeError as exc:
            raise ValueError(f"[segments.{name}]: {exc}") from None
        text = [str(table[key]) for key in _SEGMENT_TEXT if table.get(key)]
        if text:
            notes[str(name)] = " ".join(text)
    try:
        model = SegmentModel(segments=tuple(segments), **inputs)
    except TypeError as exc:
        raise ValueError(f"[model]: {exc}") from None
    ticker = str(company["ticker"]).upper()
    return SegmentConfig(
        ticker=ticker,
        name=str(company.get("name", ticker)),
        as_of=str(company.get("as_of", "")),
        label=str(company.get("label", "")),
        source=str(company.get("source", "")),
        model=model,
        notes=notes,
    )


def load_config(path: Path) -> SegmentConfig:
    """Read and validate a segment file (see :func:`config_from_dict`)."""
    return config_from_dict(tomllib.loads(Path(path).read_text(encoding="utf-8")))


def money(value: float | None) -> str:
    if value is None:
        return "n/a"
    sign, a = ("-" if value < 0 else ""), abs(value)
    for unit, name in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if a >= unit:
            return f"{sign}${a / unit:,.2f}{name}"
    return f"{sign}${a:,.0f}"


def summary_lines(config: SegmentConfig, result: SegmentResult) -> list[str]:
    """The run as text for a terminal: the headline, then one line per segment."""
    model = result.model
    head = f"{config.name} ({config.ticker})"
    if config.label:
        head += f", {config.label}"
    lines = [
        head,
        f"Value per share ${result.per_share:,.2f}"
        + (
            ""
            if model.price is None
            else f" against a price of ${model.price:,.2f} ({result.upside:+.1%})"
        ),
        f"Operating value {money(result.operating_value)}, equity {money(result.equity_value)}; "
        f"terminal value is {result.terminal_share:.0%} of the going-concern value"
        if result.terminal_share is not None
        else f"Operating value {money(result.operating_value)}",
        f"Revenue {money(sum(s.revenue for s in model.segments))} in the base year, "
        f"{money(result.projection.get_column('revenue')[-1])} in year {model.years}",
    ]
    for row in result.by_segment.iter_rows(named=True):
        share = row["share_of_operating_value"]
        lines.append(
            f"  {row['label']}: {money(row['value'])}, ${row['per_share']:,.2f} a share"
            + ("" if share is None else f" ({share:.0%} of operating value)")
        )
    return lines


def write_outputs(
    config: SegmentConfig, result: SegmentResult, out_dir: Path, stem: str
) -> list[Path]:
    """Save ``<stem>_projection.csv``, ``<stem>_segments.csv`` and ``<stem>_by_segment.csv``.

    ``stem`` may carry the config's ``as_of``, so it becomes one file name inside ``out_dir``
    (:func:`~markets_workbench.equity.filenames.file_stem`).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = file_stem(stem)
    written = []
    for suffix, frame in (
        ("projection", result.projection),
        ("segments", result.segment_projection),
        ("by_segment", result.by_segment),
    ):
        path = out_dir / f"{stem}_{suffix}.csv"
        frame.write_csv(path)
        written.append(path)
    return written


def paths_in(folder: Path) -> Sequence[Path]:
    """The segment files in ``folder``, by name."""
    return sorted(Path(folder).glob("*.toml"))
