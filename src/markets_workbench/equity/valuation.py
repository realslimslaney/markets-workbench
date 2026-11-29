"""Equity valuation models (pure).

Forward models in textbook form. Each takes a frozen dataclass of inputs (or
keyword arguments) and returns a Polars frame, a frozen results dataclass, or both:

- :func:`wacc`: CAPM cost of equity on a Blume-adjusted beta with an optional size
  premium, after-tax cost of debt and preferred, target weights.
- :func:`fcff_dcf`: two-stage free cash flow to the firm. The terminal value comes by
  Gordon growth and by an exit EV/EBITDA multiple, and each method reports the input
  that would make the other agree (implied exit multiple, implied terminal growth).
- :func:`residual_income` (multistage, persistence factor in the terminal) and
  :func:`residual_income_single_stage`; :func:`justified_pb`.
- :func:`ddm`: Gordon growth, two-stage and H-model dividend discount.
- :func:`peer_multiples`: peer quartiles of EV/EBITDA, EV/Sales, P/E and P/B applied to
  the company's forward metrics.
- :func:`scenario_target`: probability-weighted target price over bull, base and bear.
- :func:`sensitivity_grid`: any model output over two inputs, in the long shape of
  :func:`markets_workbench.equity.implied.implied_grid`.
- :func:`beneish_m_score`: the eight-variable Beneish (1999) M-score.
- :func:`simple_lbo`: entry at a multiple, debt paydown from free cash flow, exit at a
  multiple, equity IRR and multiple of money.

Conventions follow :mod:`markets_workbench.equity.implied`: money in dollars (a model may
run per share instead, provided every money input uses the same unit), rates as annual
decimals, year 0 the base year whose figures come from filings, years 1 to ``horizon``
explicit, and end-of-year cash flows unless ``mid_year`` is set. A per-year input
accepts a scalar (the same value every year) or one value per year. Inputs that make a
model meaningless (growth at or above the discount rate, probabilities that do not sum
to one) raise ValueError, which :func:`sensitivity_grid` records as an unsolved cell. A
ratio over a non-positive base, or with a NaN or infinite operand, is None, never zero.

No I/O here. Formulas and their textbook sources are listed in
``docs/explanation/methodology.md`` section on valuation models.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import polars as pl

from markets_workbench.equity.lenses import blume_adjusted_beta

#: A rate or ratio that is either constant or given year by year.
PerYear = float | tuple[float, ...]


# ------------------------------------------------------------------ shared helpers


def _is_scalar(value: Any) -> bool:
    return isinstance(value, int | float)


def _freeze_paths(obj: Any, names: Sequence[str]) -> None:
    """Store list-valued per-year inputs as tuples so a frozen dataclass stays hashable."""
    for name in names:
        value = getattr(obj, name)
        if value is not None and not _is_scalar(value):
            object.__setattr__(obj, name, tuple(float(v) for v in value))


def _per_year(value: PerYear, years: int, name: str) -> list[float]:
    """A scalar repeated for every year, or a per-year sequence of exactly ``years`` items."""
    if _is_scalar(value):
        return [float(value)] * years
    out = [float(v) for v in value]
    if len(out) != years:
        raise ValueError(f"{name} has {len(out)} values but the horizon is {years} years")
    return out


def _resolve_horizon(horizon: int | None, paths: Mapping[str, Any]) -> int:
    """``horizon`` when given, else the common length of the per-year paths."""
    lengths = {len(v) for v in paths.values() if v is not None and not _is_scalar(v)}
    if horizon is None:
        if not lengths:
            raise ValueError("set horizon or give at least one per-year path")
        if len(lengths) > 1:
            raise ValueError(f"per-year paths differ in length: {sorted(lengths)}")
        horizon = lengths.pop()
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    for name, value in paths.items():
        if value is not None:
            _per_year(value, horizon, name)
    return horizon


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    """numerator / denominator, None unless both are finite and the denominator is positive."""
    if numerator is None or denominator is None:
        return None
    if not (math.isfinite(numerator) and math.isfinite(denominator)) or denominator <= 0:
        return None
    return numerator / denominator


def _as_dict(obj: Any) -> dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def gordon_growth_value(next_cash_flow: float, rate: float, growth: float) -> float:
    """Present value of a growing perpetuity, CF_1 / (r - g), one period before CF_1.

    ``next_cash_flow`` is the first cash flow (dollars), ``rate`` the discount rate and
    ``growth`` the constant growth rate (annual decimals). Raises ValueError when
    ``growth`` is at or above ``rate``: the perpetuity has no finite value.
    """
    if growth >= rate:
        raise ValueError(f"growth ({growth:.4f}) must be below the discount rate ({rate:.4f})")
    return next_cash_flow / (rate - growth)


# ------------------------------------------------------------------ 1. WACC


@dataclass(frozen=True)
class WaccResult:
    """Output of :func:`wacc`; every field is an annual decimal except ``beta``.

    Attributes:
        beta: Beta used in CAPM (Blume-adjusted when ``adjust_beta``), unitless.
        cost_of_equity: rf + beta x ERP + size premium.
        after_tax_cost_of_debt: Pretax cost of debt x (1 - tax rate).
        equity_weight, debt_weight, preferred_weight: Target capital weights (sum to 1).
        wacc: Weighted average cost of capital.
    """

    beta: float
    cost_of_equity: float
    after_tax_cost_of_debt: float
    equity_weight: float
    debt_weight: float
    preferred_weight: float
    wacc: float

    def as_dict(self) -> dict[str, float]:
        return _as_dict(self)


def wacc(
    *,
    risk_free: float,
    equity_risk_premium: float,
    beta: float,
    pretax_cost_of_debt: float,
    tax_rate: float,
    debt_weight: float,
    size_premium: float = 0.0,
    adjust_beta: bool = True,
    preferred_weight: float = 0.0,
    cost_of_preferred: float = 0.0,
) -> WaccResult:
    """Weighted average cost of capital with a CAPM cost of equity.

    r_e = rf + beta x ERP + size premium, with beta Blume-adjusted (0.67 x raw + 0.33,
    :func:`markets_workbench.equity.lenses.blume_adjusted_beta`) unless ``adjust_beta`` is
    False. WACC = w_d x r_d x (1 - t) + w_p x r_p + w_e x r_e with w_e = 1 - w_d - w_p.

    Args:
        risk_free: Risk-free rate, annual decimal (the 10-year Treasury yield).
        equity_risk_premium: Market equity risk premium, annual decimal.
        beta: Raw regression beta against the market, unitless.
        pretax_cost_of_debt: Yield to maturity on the company's debt, annual decimal.
        tax_rate: Marginal tax rate, decimal in [0, 1].
        debt_weight: Target debt / (debt + preferred + equity) at market values, decimal.
        size_premium: Added to the CAPM return for small companies, annual decimal.
        adjust_beta: Apply the Blume adjustment to ``beta``.
        preferred_weight: Target preferred share of capital, decimal.
        cost_of_preferred: Preferred dividend / preferred price, annual decimal.
    """
    if not 0 <= tax_rate <= 1:
        raise ValueError("tax_rate must be between 0 and 1")
    if debt_weight < 0 or preferred_weight < 0 or debt_weight + preferred_weight > 1:
        raise ValueError("debt and preferred weights must be non-negative and sum to at most 1")
    b = blume_adjusted_beta(beta) if adjust_beta else beta
    cost_of_equity = risk_free + b * equity_risk_premium + size_premium
    after_tax_debt = pretax_cost_of_debt * (1 - tax_rate)
    equity_weight = 1 - debt_weight - preferred_weight
    total = (
        equity_weight * cost_of_equity
        + debt_weight * after_tax_debt
        + preferred_weight * cost_of_preferred
    )
    return WaccResult(
        beta=b,
        cost_of_equity=cost_of_equity,
        after_tax_cost_of_debt=after_tax_debt,
        equity_weight=equity_weight,
        debt_weight=debt_weight,
        preferred_weight=preferred_weight,
        wacc=total,
    )


# ------------------------------------------------------------------ 2. FCFF DCF

_FCFF_PATHS = (
    "revenue_growth",
    "ebit_margin",
    "tax_rate",
    "capex_pct_revenue",
    "da_pct_revenue",
    "nwc_pct_revenue",
)


@dataclass(frozen=True)
class FcffInputs:
    """Inputs to the two-stage FCFF model (:func:`fcff_dcf`).

    Reinvestment takes one of two forms. With ``sales_to_capital`` (as in
    :mod:`markets_workbench.equity.implied`) it is the revenue change over that ratio. With
    ``capex_pct_revenue`` it is capex - D&A + working-capital investment, the standard build.

    Attributes:
        revenue: Base-year (year 0) revenue, dollars.
        revenue_growth: Revenue growth for years 1 to ``horizon``, decimal (per year);
            above -1 in every year so revenue stays positive.
        ebit_margin: EBIT / revenue, decimal (per year).
        wacc: Weighted average cost of capital, annual decimal, constant.
        terminal_growth: Growth of FCFF after the horizon, annual decimal; below ``wacc``.
        tax_rate: Operating tax rate on positive EBIT, decimal (per year). A loss pays no
            tax and adds to the net operating loss balance; it earns no refund.
        nol: Net operating loss carryforward at the start of year 1, dollars, at least 0.
            Losses in the projection add to it, and positive EBIT uses it up before tax
            (carryforward only, no expiry and no limit on the share of income it shields,
            as in :func:`markets_workbench.equity.implied.project`).
        horizon: Explicit years. None infers it from the per-year paths.
        sales_to_capital: Revenue change per dollar of net reinvestment, a multiple.
        capex_pct_revenue: Capital expenditure / revenue, decimal (per year).
        da_pct_revenue: Depreciation and amortization / revenue, decimal (per year).
            Required with ``capex_pct_revenue`` and for the exit multiple (EBITDA).
        nwc_pct_revenue: Working-capital investment per dollar of revenue increase,
            decimal (per year), a marginal ratio. As a scalar it holds net working
            capital to revenue constant. Capex mode only; None means zero.
        terminal_roic: Return on new invested capital after the horizon, decimal. None
            sizes terminal reinvestment by the reinvestment mode: g x revenue_N /
            sales_to_capital, or year-N net capex (capex - D&A) x (1 + g) plus
            nwc_pct_N x g x revenue_N. A value reinvests max(NOPAT_N+1, 0) x g /
            terminal_roic (the value-driver form of implied.py) in either mode, so a
            terminal loss releases no capital.
        exit_ev_ebitda: Exit EV / EBITDA multiple on year-``horizon`` EBITDA, a multiple.
        mid_year: Discount explicit cash flows at t - 0.5 years (and the Gordon terminal
            value at horizon - 0.5); the exit value stays at the horizon.
        net_debt: Debt minus cash and equivalents, dollars (negative for net cash).
        minority_interest: Noncontrolling interests, dollars.
        preferred_stock: Preferred equity, dollars.
        non_operating_assets: Assets outside the operating forecast (investments,
            excess real estate), dollars.
        shares: Diluted shares outstanding, count. None skips per-share values.
    """

    revenue: float
    revenue_growth: PerYear
    ebit_margin: PerYear
    wacc: float
    terminal_growth: float
    tax_rate: PerYear = 0.25
    nol: float = 0.0
    horizon: int | None = None
    sales_to_capital: float | None = None
    capex_pct_revenue: PerYear | None = None
    da_pct_revenue: PerYear | None = None
    nwc_pct_revenue: PerYear | None = None
    terminal_roic: float | None = None
    exit_ev_ebitda: float | None = None
    mid_year: bool = False
    net_debt: float = 0.0
    minority_interest: float = 0.0
    preferred_stock: float = 0.0
    non_operating_assets: float = 0.0
    shares: float | None = None

    def __post_init__(self) -> None:
        _freeze_paths(self, _FCFF_PATHS)
        paths = {name: getattr(self, name) for name in _FCFF_PATHS}
        object.__setattr__(self, "horizon", _resolve_horizon(self.horizon, paths))
        if self.revenue <= 0:
            raise ValueError("revenue must be positive")
        if any(g <= -1 for g in _per_year(self.revenue_growth, self.years, "revenue_growth")):
            raise ValueError("revenue_growth must exceed -100% in every year")
        if self.wacc <= -1:
            raise ValueError("wacc must exceed -100%")
        if self.terminal_growth >= self.wacc:
            raise ValueError("terminal_growth must be below wacc")
        if (self.sales_to_capital is None) == (self.capex_pct_revenue is None):
            raise ValueError("give exactly one of sales_to_capital or capex_pct_revenue")
        if self.sales_to_capital is not None and self.sales_to_capital <= 0:
            raise ValueError("sales_to_capital must be positive")
        if self.capex_pct_revenue is not None and self.da_pct_revenue is None:
            raise ValueError("capex_pct_revenue needs da_pct_revenue")
        if self.sales_to_capital is not None and self.nwc_pct_revenue is not None:
            raise ValueError("nwc_pct_revenue applies only with capex_pct_revenue")
        if any(not 0 <= t <= 1 for t in _per_year(self.tax_rate, self.years, "tax_rate")):
            raise ValueError("tax_rate must be between 0 and 1")
        if not (math.isfinite(self.nol) and self.nol >= 0):
            raise ValueError("nol must be zero or positive")
        if self.terminal_roic is not None and self.terminal_roic <= 0:
            raise ValueError("terminal_roic must be positive")
        if self.exit_ev_ebitda is not None:
            if self.exit_ev_ebitda <= 0:
                raise ValueError("exit_ev_ebitda must be positive")
            if self.da_pct_revenue is None:
                raise ValueError("exit_ev_ebitda needs da_pct_revenue to compute EBITDA")
        if self.shares is not None and self.shares <= 0:
            raise ValueError("shares must be positive when given")

    @property
    def years(self) -> int:
        """The resolved horizon."""
        assert self.horizon is not None  # set in __post_init__
        return self.horizon

    @property
    def claims(self) -> float:
        """EV less equity value: net debt + minorities + preferred - non-operating assets."""
        return (
            self.net_debt + self.minority_interest + self.preferred_stock - self.non_operating_assets
        )


_FCFF_SCHEMA = {
    "year": pl.Int64,
    "revenue_growth": pl.Float64,
    "revenue": pl.Float64,
    "ebit_margin": pl.Float64,
    "ebit": pl.Float64,
    "tax_rate": pl.Float64,
    "nol_used": pl.Float64,
    "tax": pl.Float64,
    "nopat": pl.Float64,
    "nol_balance": pl.Float64,
    "depreciation": pl.Float64,
    "ebitda": pl.Float64,
    "capex": pl.Float64,
    "nwc_investment": pl.Float64,
    "reinvestment": pl.Float64,
    "fcff": pl.Float64,
    "discount_period": pl.Float64,
    "discount_factor": pl.Float64,
    "pv_fcff": pl.Float64,
}


def fcff_project(inputs: FcffInputs) -> pl.DataFrame:
    """Year-by-year FCFF projection, one row per year from 1 to ``horizon``.

    FCFF = NOPAT - reinvestment, NOPAT = EBIT - tax. Tax is t x (EBIT - NOL used) on
    positive EBIT, where NOL used = min(opening NOL balance, EBIT); a loss pays no tax
    and adds to the balance, so the closing balance is max(opening - EBIT, 0).
    Reinvestment is (revenue_t - revenue_t-1) / sales_to_capital, or capex - D&A +
    nwc_pct x (revenue_t - revenue_t-1). Columns: year, revenue_growth, revenue,
    ebit_margin, ebit, tax_rate, nol_used, tax, nopat, nol_balance (closing), depreciation,
    ebitda, capex, nwc_investment, reinvestment, fcff, discount_period, discount_factor,
    pv_fcff. ``depreciation`` and ``ebitda`` are null without ``da_pct_revenue``;
    ``capex`` and ``nwc_investment`` are null in sales-to-capital mode.
    """
    n = inputs.years
    growth = _per_year(inputs.revenue_growth, n, "revenue_growth")
    margin = _per_year(inputs.ebit_margin, n, "ebit_margin")
    tax = _per_year(inputs.tax_rate, n, "tax_rate")
    da = None if inputs.da_pct_revenue is None else _per_year(inputs.da_pct_revenue, n, "da")
    capex = (
        None
        if inputs.capex_pct_revenue is None
        else _per_year(inputs.capex_pct_revenue, n, "capex_pct_revenue")
    )
    nwc = (
        [0.0] * n
        if inputs.nwc_pct_revenue is None
        else _per_year(inputs.nwc_pct_revenue, n, "nwc_pct_revenue")
    )
    revenue = inputs.revenue
    nol = float(inputs.nol)
    rows = []
    for t in range(1, n + 1):
        prior = revenue
        revenue = prior * (1 + growth[t - 1])
        ebit = revenue * margin[t - 1]
        if ebit <= 0:
            nol_used, taxes = 0.0, 0.0
            nol -= ebit
        else:
            nol_used = min(nol, ebit)
            nol -= nol_used
            taxes = (ebit - nol_used) * tax[t - 1]
        nopat = ebit - taxes
        dep = None if da is None else revenue * da[t - 1]
        if capex is None:
            assert inputs.sales_to_capital is not None
            spend, wc = None, None
            reinvestment = (revenue - prior) / inputs.sales_to_capital
        else:
            assert dep is not None
            spend = revenue * capex[t - 1]
            wc = nwc[t - 1] * (revenue - prior)
            reinvestment = spend - dep + wc
        fcff = nopat - reinvestment
        period = t - 0.5 if inputs.mid_year else float(t)
        factor = (1 + inputs.wacc) ** -period
        rows.append(
            {
                "year": t,
                "revenue_growth": growth[t - 1],
                "revenue": revenue,
                "ebit_margin": margin[t - 1],
                "ebit": ebit,
                "tax_rate": tax[t - 1],
                "nol_used": nol_used,
                "tax": taxes,
                "nopat": nopat,
                "nol_balance": nol,
                "depreciation": dep,
                "ebitda": None if dep is None else ebit + dep,
                "capex": spend,
                "nwc_investment": wc,
                "reinvestment": reinvestment,
                "fcff": fcff,
                "discount_period": period,
                "discount_factor": factor,
                "pv_fcff": fcff * factor,
            }
        )
    return pl.DataFrame(rows, schema=_FCFF_SCHEMA)


@dataclass(frozen=True)
class FcffValuation:
    """Output of :func:`fcff_dcf`. Money in dollars, per-share values in dollars per share.

    Gordon fields are always set. Exit fields are None without ``exit_ev_ebitda`` or
    when year-``horizon`` EBITDA is not positive. ``terminal_value_gordon`` is the
    Gordon formula value, dated at the horizon (half a year earlier under ``mid_year``);
    ``implied_exit_multiple`` restates it at the horizon before dividing by EBITDA, so it
    compares directly with ``exit_ev_ebitda``. ``implied_terminal_growth`` is the growth
    at which the Gordon method gives the exit method's enterprise value.
    ``terminal_share_gordon`` is PV(terminal value) / EV. ``terminal_nopat`` and
    ``terminal_reinvestment`` are the year N+1 pieces of ``terminal_fcff``.
    ``unused_nol`` is the net operating loss balance left at the horizon; the terminal
    value gives it no value (see :func:`fcff_dcf`).
    """

    pv_explicit: float
    terminal_nopat: float
    terminal_reinvestment: float
    terminal_fcff: float
    unused_nol: float
    terminal_value_gordon: float
    pv_terminal_gordon: float
    enterprise_value_gordon: float
    equity_value_gordon: float
    per_share_gordon: float | None
    terminal_share_gordon: float | None
    terminal_ebitda: float | None
    implied_exit_multiple: float | None
    terminal_value_exit: float | None
    pv_terminal_exit: float | None
    enterprise_value_exit: float | None
    equity_value_exit: float | None
    per_share_exit: float | None
    implied_terminal_growth: float | None

    def as_dict(self) -> dict[str, float | None]:
        return _as_dict(self)


def _terminal_nopat_base(last: Mapping[str, Any]) -> float:
    """NOPAT_N+1 / (1 + g) for g > -1: year-N EBIT, taxed at the year-N rate if positive.

    No NOL shield: the terminal year's cash flow is the base of a perpetuity, so it is
    taxed in full (see :func:`fcff_dcf`).
    """
    ebit = last["ebit"]
    return ebit * (1 - last["tax_rate"]) if ebit > 0 else ebit


def _last_nwc_pct(inputs: FcffInputs) -> float:
    """Year-``horizon`` working-capital investment per dollar of revenue increase."""
    if inputs.nwc_pct_revenue is None:
        return 0.0
    return _per_year(inputs.nwc_pct_revenue, inputs.years, "nwc_pct_revenue")[-1]


def _implied_terminal_growth(
    inputs: FcffInputs, last: dict[str, Any], gordon_value: float
) -> float | None:
    """Terminal growth at which the Gordon formula value equals ``gordon_value``.

    Without ``terminal_roic`` the terminal cash flow is A (1 + g) - B g, where A is the
    after-tax cash flow before growth-driven reinvestment (NOPAT_N+1 / (1 + g), less
    year-N net capex in capex mode) and B the reinvestment per unit of growth
    (revenue_N / sales_to_capital, or nwc_pct_N x revenue_N). V (W - g) = A (1 + g) - B g
    solves to g = (V W - A) / (V + A - B); the value is monotone in g, so the root is
    unique. Value-driver form: V (W - g) = N (1 + g)(1 - g / R), N = NOPAT_N+1 / (1 + g).
    With R = W the value is N (1 + g) / W, so g = V W / N - 1. With R > W it is a
    quadratic with exactly one root below W (the smaller root). With R < W the value is
    hump-shaped in g, with zero or two roots, and the answer is None. None also when the
    value is not positive, when N is not positive in the value-driver form, or when the
    root lies outside (-1, W). In the first form the value rises with g only when
    A (1 + W) > B W; otherwise a higher target value implies a lower g.
    """
    w = inputs.wacc
    if gordon_value <= 0:
        return None
    nopat = _terminal_nopat_base(last)
    if inputs.terminal_roic is None:
        if inputs.sales_to_capital is not None:
            a, b = nopat, last["revenue"] / inputs.sales_to_capital
        else:
            a = nopat - (last["capex"] - last["depreciation"])
            b = _last_nwc_pct(inputs) * last["revenue"]
        denominator = gordon_value + a - b
        if abs(denominator) <= 1e-12 * max(1.0, abs(gordon_value)):
            return None
        g = (gordon_value * w - a) / denominator
    else:
        n, r = nopat, inputs.terminal_roic
        if n <= 0 or r < w - 1e-12:
            return None
        if abs(r - w) <= 1e-12:
            g = gordon_value * w / n - 1
            return g if -1 < g < w else None
        a = n / r
        b = n / r - n - gordon_value
        c = gordon_value * w - n
        disc = b * b - 4 * a * c
        if disc < 0:
            return None
        g = (-b - math.sqrt(disc)) / (2 * a)
    return g if -1 < g < w else None


def fcff_dcf(inputs: FcffInputs) -> tuple[pl.DataFrame, FcffValuation]:
    """Two-stage FCFF valuation: the projection frame (:func:`fcff_project`) and the result.

    Enterprise value = sum of PV(FCFF_t) + PV(terminal value). Gordon terminal value =
    FCFF_N+1 / (WACC - g); exit terminal value = exit multiple x EBITDA_N, discounted
    from the horizon. Equity = EV - net debt - minorities - preferred + non-operating
    assets; per share = equity / diluted shares.

    FCFF_N+1 = NOPAT_N+1 - reinvestment_N+1. NOPAT_N+1 is EBIT_N x (1 + g) less tax at
    the year-N rate when positive; a terminal loss earns no refund. In sales-to-capital
    mode reinvestment is g x revenue_N / sales_to_capital, the capital the year N+1
    revenue increase needs at the explicit-period ratio, so it matches terminal growth
    (carrying the year-N amount, sized for year-N growth, into the perpetuity did not).
    The return on new capital this implies is the after-tax margin x sales_to_capital x
    (1 + g); set ``terminal_roic`` when that is far above WACC. In capex mode
    working-capital investment is nwc_pct_N x g x revenue_N, while year-N net capex
    (capex - D&A) is a level carried at (1 + g), so year-N capex and D&A should be
    stable-state ratios: with D&A above capex the perpetuity releases capital every
    year. ``terminal_roic`` replaces either with max(NOPAT_N+1, 0) x g / terminal_roic;
    a terminal loss needs no capital and releases none.

    A net operating loss balance left at the horizon is reported as ``unused_nol`` and
    not valued. The Gordon formula capitalizes NOPAT_N+1 as a cash flow that recurs and
    grows forever, while an NOL shields income once; applying it to the first terminal
    year would capitalize a one-time saving as a perpetuity. For a non-negative WACC,
    leaving it out understates value by at most t x unused_nol discounted from year
    N + 1 (N + 0.5 with ``mid_year``); extend the horizon until the balance is used when
    that matters.
    """
    proj = fcff_project(inputs)
    last = proj.row(-1, named=True)
    w, g = inputs.wacc, inputs.terminal_growth
    n = float(inputs.years)
    ebit_next = last["ebit"] * (1 + g)
    terminal_nopat = ebit_next - last["tax_rate"] * max(ebit_next, 0.0)
    if inputs.terminal_roic is not None:
        terminal_reinvestment = max(terminal_nopat, 0.0) * g / inputs.terminal_roic
    elif inputs.sales_to_capital is not None:
        terminal_reinvestment = g * last["revenue"] / inputs.sales_to_capital
    else:
        net_capex = last["capex"] - last["depreciation"]
        terminal_reinvestment = net_capex * (1 + g) + _last_nwc_pct(inputs) * g * last["revenue"]
    terminal_fcff = terminal_nopat - terminal_reinvestment
    tv_gordon = gordon_growth_value(terminal_fcff, w, g)
    gordon_period = n - 0.5 if inputs.mid_year else n
    # the Gordon value restated at the horizon, the date an exit multiple prices
    gordon_at_horizon = tv_gordon * (1 + w) ** (n - gordon_period)
    pv_explicit = float(proj.get_column("pv_fcff").sum())
    pv_tv_gordon = tv_gordon * (1 + w) ** -gordon_period
    ev_gordon = pv_explicit + pv_tv_gordon
    eq_gordon = ev_gordon - inputs.claims
    ebitda_n = last["ebitda"]
    implied_multiple = _ratio(gordon_at_horizon, ebitda_n) if gordon_at_horizon > 0 else None

    tv_exit = pv_tv_exit = ev_exit = eq_exit = implied_growth = None
    if inputs.exit_ev_ebitda is not None and ebitda_n is not None and ebitda_n > 0:
        tv_exit = inputs.exit_ev_ebitda * ebitda_n
        pv_tv_exit = tv_exit * (1 + w) ** -n
        ev_exit = pv_explicit + pv_tv_exit
        eq_exit = ev_exit - inputs.claims
        # the Gordon formula value that discounts to the same present value
        implied_growth = _implied_terminal_growth(
            inputs, last, tv_exit * (1 + w) ** -(n - gordon_period)
        )

    def per_share(equity: float | None) -> float | None:
        return None if equity is None or inputs.shares is None else equity / inputs.shares

    return proj, FcffValuation(
        pv_explicit=pv_explicit,
        terminal_nopat=terminal_nopat,
        terminal_reinvestment=terminal_reinvestment,
        terminal_fcff=terminal_fcff,
        unused_nol=last["nol_balance"],
        terminal_value_gordon=tv_gordon,
        pv_terminal_gordon=pv_tv_gordon,
        enterprise_value_gordon=ev_gordon,
        equity_value_gordon=eq_gordon,
        per_share_gordon=per_share(eq_gordon),
        terminal_share_gordon=_ratio(pv_tv_gordon, ev_gordon),
        terminal_ebitda=ebitda_n,
        implied_exit_multiple=implied_multiple,
        terminal_value_exit=tv_exit,
        pv_terminal_exit=pv_tv_exit,
        enterprise_value_exit=ev_exit,
        equity_value_exit=eq_exit,
        per_share_exit=per_share(eq_exit),
        implied_terminal_growth=implied_growth,
    )


# ------------------------------------------------------------------ 3. Residual income


def justified_pb(roe: float, cost_of_equity: float, growth: float) -> float:
    """Justified price to book, (ROE - g) / (r - g), the single-stage residual income model.

    ``roe`` is forward ROE on beginning book, ``cost_of_equity`` the required return and
    ``growth`` the sustainable growth rate, all annual decimals. Raises ValueError when
    growth is at or above the cost of equity. The life lens computes the same ratio as a
    column (:func:`markets_workbench.equity.lenses.life_metrics`).
    """
    return gordon_growth_value(roe - growth, cost_of_equity, growth)


def residual_income_single_stage(
    *, book_value: float, roe: float, cost_of_equity: float, growth: float
) -> float:
    """Single-stage residual income value, B_0 + (ROE - r) x B_0 / (r - g).

    Equal to B_0 x :func:`justified_pb`. ``book_value`` is current book value (dollars,
    or dollars per share for a per-share value); rates are annual decimals.
    """
    return book_value + gordon_growth_value(
        (roe - cost_of_equity) * book_value, cost_of_equity, growth
    )


_RI_PATHS = ("roe", "earnings", "payout_ratio")


@dataclass(frozen=True)
class ResidualIncomeInputs:
    """Inputs to the multistage residual income model (:func:`residual_income`).

    Attributes:
        book_value: Current common book value B_0, dollars (or dollars per share; the
            value comes out in the same unit, and so must ``earnings``).
        cost_of_equity: Required return on equity r, annual decimal.
        roe: Return on beginning book for years 1 to ``horizon``, decimal (per year).
        earnings: Forecast earnings for years 1 to ``horizon``, same unit as
            ``book_value``. Give exactly one of ``roe`` and ``earnings``.
        payout_ratio: Dividends / earnings, decimal (per year). A loss year pays nothing.
        persistence: Persistence factor omega in [0, 1] for residual income after the
            horizon: 0 ends it at the horizon, 1 holds it level forever.
        horizon: Explicit years. None infers it from the per-year paths.
    """

    book_value: float
    cost_of_equity: float
    roe: PerYear | None = None
    earnings: PerYear | None = None
    payout_ratio: PerYear = 0.0
    persistence: float = 0.0
    horizon: int | None = None

    def __post_init__(self) -> None:
        _freeze_paths(self, _RI_PATHS)
        paths = {name: getattr(self, name) for name in _RI_PATHS}
        object.__setattr__(self, "horizon", _resolve_horizon(self.horizon, paths))
        if (self.roe is None) == (self.earnings is None):
            raise ValueError("give exactly one of roe or earnings")
        if self.book_value <= 0:
            raise ValueError("book_value must be positive")
        if self.cost_of_equity <= 0:
            raise ValueError("cost_of_equity must be positive")
        if not 0 <= self.persistence <= 1:
            raise ValueError("persistence must be between 0 and 1")
        if any(p < 0 for p in _per_year(self.payout_ratio, self.years, "payout_ratio")):
            raise ValueError("payout_ratio must be non-negative")

    @property
    def years(self) -> int:
        """The resolved horizon."""
        assert self.horizon is not None  # set in __post_init__
        return self.horizon


@dataclass(frozen=True)
class ResidualIncomeValuation:
    """Output of :func:`residual_income`, in the unit of ``book_value``.

    ``terminal_residual_income`` is RI in the last explicit year; ``pv_terminal`` the
    present value of residual income after the horizon; ``value_to_book`` the implied
    price to book, value / B_0.
    """

    book_value: float
    pv_residual_income: float
    terminal_residual_income: float
    pv_terminal: float
    value: float
    value_to_book: float

    def as_dict(self) -> dict[str, float]:
        return _as_dict(self)


_RI_SCHEMA = {
    "year": pl.Int64,
    "beginning_book": pl.Float64,
    "roe": pl.Float64,
    "earnings": pl.Float64,
    "dividends": pl.Float64,
    "ending_book": pl.Float64,
    "equity_charge": pl.Float64,
    "residual_income": pl.Float64,
    "discount_factor": pl.Float64,
    "pv_residual_income": pl.Float64,
}


def residual_income(inputs: ResidualIncomeInputs) -> tuple[pl.DataFrame, ResidualIncomeValuation]:
    """Multistage residual income: the projection frame and the valuation.

    RI_t = E_t - r x B_t-1; clean surplus B_t = B_t-1 + E_t - D_t. Value =
    B_0 + sum of RI_t / (1 + r)^t + RI_T x omega / (1 + r - omega) / (1 + r)^T, which
    equals the standard B_0 + sum to T-1 + RI_T / ((1 + r - omega)(1 + r)^(T-1)).
    Frame columns: year, beginning_book, roe, earnings, dividends, ending_book,
    equity_charge, residual_income, discount_factor, pv_residual_income.
    """
    n = inputs.years
    r = inputs.cost_of_equity
    payout = _per_year(inputs.payout_ratio, n, "payout_ratio")
    roe = None if inputs.roe is None else _per_year(inputs.roe, n, "roe")
    earnings = [] if inputs.earnings is None else _per_year(inputs.earnings, n, "earnings")
    book = inputs.book_value
    rows = []
    for t in range(1, n + 1):
        begin = book
        e = begin * roe[t - 1] if roe is not None else earnings[t - 1]
        d = payout[t - 1] * max(e, 0.0)
        book = begin + e - d
        charge = r * begin
        ri = e - charge
        factor = (1 + r) ** -t
        rows.append(
            {
                "year": t,
                "beginning_book": begin,
                "roe": _ratio(e, begin),
                "earnings": e,
                "dividends": d,
                "ending_book": book,
                "equity_charge": charge,
                "residual_income": ri,
                "discount_factor": factor,
                "pv_residual_income": ri * factor,
            }
        )
    proj = pl.DataFrame(rows, schema=_RI_SCHEMA)
    last = proj.row(-1, named=True)
    omega = inputs.persistence
    pv_ri = float(proj.get_column("pv_residual_income").sum())
    pv_terminal = last["residual_income"] * omega / (1 + r - omega) * last["discount_factor"]
    value = inputs.book_value + pv_ri + pv_terminal
    return proj, ResidualIncomeValuation(
        book_value=inputs.book_value,
        pv_residual_income=pv_ri,
        terminal_residual_income=last["residual_income"],
        pv_terminal=pv_terminal,
        value=value,
        value_to_book=value / inputs.book_value,
    )


# ------------------------------------------------------------------ 4. DDM


@dataclass(frozen=True)
class DdmInputs:
    """Inputs to :func:`ddm`.

    Attributes:
        last_dividend: D_0, the annual dividend per share just paid, dollars per share.
        required_return: Required return on equity r, annual decimal.
        terminal_growth: Long-run dividend growth g_L, annual decimal; below r.
        high_growth: Growth g_S in the first stage, annual decimal. None (or
            ``high_years`` 0) gives the single-stage Gordon model.
        high_years: Years in the first stage. In the H-model, the years over which growth
            falls linearly from g_S to g_L (so H = high_years / 2).
        h_model: Use the H-model approximation instead of an explicit two-stage path.
    """

    last_dividend: float
    required_return: float
    terminal_growth: float
    high_growth: float | None = None
    high_years: int = 0
    h_model: bool = False

    def __post_init__(self) -> None:
        if self.last_dividend <= 0:
            raise ValueError("last_dividend must be positive")
        if self.terminal_growth >= self.required_return:
            raise ValueError("terminal_growth must be below required_return")
        if self.high_years < 0:
            raise ValueError("high_years must be non-negative")
        if self.h_model and (self.high_growth is None or self.high_years == 0):
            raise ValueError("the H-model needs high_growth and high_years")

    @property
    def model(self) -> str:
        """``gordon``, ``two_stage`` or ``h_model``."""
        if self.high_growth is None or self.high_years == 0:
            return "gordon"
        return "h_model" if self.h_model else "two_stage"


@dataclass(frozen=True)
class DdmValuation:
    """Output of :func:`ddm`, in dollars per share.

    ``pv_dividends`` is the present value of the explicit first-stage dividends (zero for
    the closed forms); ``terminal_value`` the Gordon value at the end of the first stage
    (the whole value for Gordon, the stable-growth part for the H-model);
    ``growth_premium`` the H-model's extra value from above-normal growth.
    """

    model: str
    value: float
    pv_dividends: float
    terminal_value: float
    pv_terminal: float
    growth_premium: float | None

    def as_dict(self) -> dict[str, float | str | None]:
        return _as_dict(self)


_DDM_SCHEMA = {
    "year": pl.Int64,
    "growth": pl.Float64,
    "dividend": pl.Float64,
    "discount_factor": pl.Float64,
    "pv_dividend": pl.Float64,
}


def ddm(inputs: DdmInputs) -> tuple[pl.DataFrame, DdmValuation]:
    """Dividend discount value: the first-stage dividend frame and the valuation.

    - Gordon: V_0 = D_0 (1 + g) / (r - g).
    - Two-stage: V_0 = sum over t = 1..n of D_0 (1 + g_S)^t / (1 + r)^t
      + D_n (1 + g_L) / (r - g_L) / (1 + r)^n.
    - H-model: V_0 = [D_0 (1 + g_L) + D_0 H (g_S - g_L)] / (r - g_L), H = n / 2.

    The frame (year, growth, dividend, discount_factor, pv_dividend) is empty for the
    closed forms.
    """
    r, g_l, d0 = inputs.required_return, inputs.terminal_growth, inputs.last_dividend
    empty = pl.DataFrame(schema=_DDM_SCHEMA)
    model = inputs.model
    if model == "gordon":
        v = gordon_growth_value(d0 * (1 + g_l), r, g_l)
        return empty, DdmValuation(model, v, 0.0, v, v, None)
    assert inputs.high_growth is not None
    g_s, n = inputs.high_growth, inputs.high_years
    if model == "h_model":
        stable = gordon_growth_value(d0 * (1 + g_l), r, g_l)
        premium = d0 * (n / 2) * (g_s - g_l) / (r - g_l)
        return empty, DdmValuation(model, stable + premium, 0.0, stable, stable, premium)
    rows = []
    d = d0
    for t in range(1, n + 1):
        d *= 1 + g_s
        factor = (1 + r) ** -t
        rows.append(
            {
                "year": t,
                "growth": g_s,
                "dividend": d,
                "discount_factor": factor,
                "pv_dividend": d * factor,
            }
        )
    proj = pl.DataFrame(rows, schema=_DDM_SCHEMA)
    terminal = gordon_growth_value(d * (1 + g_l), r, g_l)
    pv_terminal = terminal * (1 + r) ** -n
    pv_dividends = float(proj.get_column("pv_dividend").sum())
    return proj, DdmValuation(
        model, pv_dividends + pv_terminal, pv_dividends, terminal, pv_terminal, None
    )


# ------------------------------------------------------------------ 5. Peer multiples

#: Peer multiple column -> (company metric it multiplies, True for an enterprise multiple).
PEER_MULTIPLES: dict[str, tuple[str, bool]] = {
    "ev_ebitda": ("ebitda", True),
    "ev_sales": ("revenue", True),
    "pe": ("earnings", False),
    "pb": ("book_value", False),
}

_PEER_SCHEMA = {
    "multiple": pl.String,
    "metric": pl.String,
    "metric_value": pl.Float64,
    "n_peers": pl.Int64,
    "peer_q1": pl.Float64,
    "peer_median": pl.Float64,
    "peer_q3": pl.Float64,
    "equity_value_low": pl.Float64,
    "equity_value_mid": pl.Float64,
    "equity_value_high": pl.Float64,
    "per_share_low": pl.Float64,
    "per_share_mid": pl.Float64,
    "per_share_high": pl.Float64,
}


def peer_multiples(
    peers: pl.DataFrame,
    *,
    ebitda: float | None = None,
    revenue: float | None = None,
    earnings: float | None = None,
    book_value: float | None = None,
    net_debt: float = 0.0,
    other_claims: float = 0.0,
    shares: float | None = None,
) -> pl.DataFrame:
    """Value the company at its peers' median multiples, with the interquartile range.

    ``peers`` has one row per peer and any of the columns ``ev_ebitda``, ``ev_sales``,
    ``pe`` and ``pb`` (multiples, unitless). Non-positive and null peer multiples are
    dropped: a negative P/E or EV/EBITDA says nothing about value. Quartiles use linear
    interpolation (Excel's QUARTILE.INC).

    Company metrics are totals in dollars on the same basis as the peer multiples
    (forward next twelve months against forward multiples, trailing against trailing):
    ``ebitda``, ``revenue``, ``earnings`` (net income to common) and ``book_value``
    (common equity; P/B is conventionally on current book, not forward).
    An enterprise multiple gives EV, and equity = EV - ``net_debt`` - ``other_claims``
    (minorities and preferred less non-operating assets); an equity multiple gives
    equity directly. Per share divides by ``shares`` (diluted count).

    Returns one row per multiple in :data:`PEER_MULTIPLES` order: multiple, metric,
    metric_value, n_peers, peer_q1, peer_median, peer_q3, and equity value and per-share
    value at the first quartile (low), median (mid) and third quartile (high). Values are
    null when the metric is missing or not positive or no peer has the multiple.
    """
    metrics = {
        "ebitda": ebitda,
        "revenue": revenue,
        "earnings": earnings,
        "book_value": book_value,
    }
    if shares is not None and shares <= 0:
        raise ValueError("shares must be positive when given")
    rows = []
    for multiple, (metric, enterprise) in PEER_MULTIPLES.items():
        values = (
            peers.get_column(multiple).cast(pl.Float64).drop_nulls()
            if multiple in peers.columns
            else pl.Series(multiple, [], dtype=pl.Float64)
        )
        # Polars ranks NaN above every number, so NaN and inf must go explicitly
        values = values.filter(values.is_finite() & (values > 0))
        stats: dict[str, float | None] = {"q1": None, "mid": None, "q3": None}
        if values.len():
            stats = {
                "q1": values.quantile(0.25, interpolation="linear"),
                "mid": values.median(),  # type: ignore[dict-item]
                "q3": values.quantile(0.75, interpolation="linear"),
            }
        base = metrics[metric]
        row: dict[str, Any] = {
            "multiple": multiple,
            "metric": metric,
            "metric_value": base,
            "n_peers": values.len(),
            "peer_q1": stats["q1"],
            "peer_median": stats["mid"],
            "peer_q3": stats["q3"],
        }
        for label, key in (("low", "q1"), ("mid", "mid"), ("high", "q3")):
            m = stats[key]
            equity = None
            if m is not None and base is not None and base > 0:
                equity = m * base - (net_debt + other_claims if enterprise else 0.0)
            row[f"equity_value_{label}"] = equity
            row[f"per_share_{label}"] = None if equity is None or shares is None else equity / shares
        rows.append(row)
    return pl.DataFrame(rows, schema=_PEER_SCHEMA)


# ------------------------------------------------------------------ 6. Scenarios


@dataclass(frozen=True)
class ScenarioTarget:
    """Output of :func:`scenario_target`, in dollars per share (``upside`` a decimal).

    ``low`` and ``high`` are the lowest and highest scenario values.
    """

    target: float
    current_price: float
    upside: float
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return _as_dict(self)


def scenario_target(
    scenarios: Mapping[str, tuple[float, float]], *, current_price: float
) -> tuple[pl.DataFrame, ScenarioTarget]:
    """Probability-weighted target price over named scenarios.

    ``scenarios`` maps a name (bull, base, bear) to ``(value per share, probability)``;
    probabilities are decimals that must be non-negative and sum to 1 (within 1e-6), so
    a typo surfaces instead of being rescaled away. Every value, every probability and
    ``current_price`` must be finite. Target = sum of p x value; upside = target /
    ``current_price`` - 1 (dollars per share throughout).

    Returns a frame (scenario, probability, value, upside, contribution) and the result.
    """
    if not scenarios:
        raise ValueError("give at least one scenario")
    if not math.isfinite(current_price) or current_price <= 0:
        raise ValueError("current_price must be positive and finite")
    probs = [p for _, p in scenarios.values()]
    values = [v for v, _ in scenarios.values()]
    if not all(math.isfinite(x) for x in (*probs, *values)):
        raise ValueError("scenario values and probabilities must be finite")
    if any(p < 0 for p in probs):
        raise ValueError("scenario probabilities must be non-negative")
    if abs(sum(probs) - 1.0) > 1e-6:
        raise ValueError(f"scenario probabilities must sum to 1, got {sum(probs):.6f}")
    frame = pl.DataFrame(
        [
            {
                "scenario": name,
                "probability": p,
                "value": v,
                "upside": v / current_price - 1,
                "contribution": p * v,
            }
            for name, (v, p) in scenarios.items()
        ],
        schema={
            "scenario": pl.String,
            "probability": pl.Float64,
            "value": pl.Float64,
            "upside": pl.Float64,
            "contribution": pl.Float64,
        },
    )
    target = float(frame.get_column("contribution").sum())
    return frame, ScenarioTarget(
        target=target,
        current_price=current_price,
        upside=target / current_price - 1,
        low=float(min(values)),
        high=float(max(values)),
    )


# ------------------------------------------------------------------ 7. Sensitivity grid


def sensitivity_grid(
    inputs: Any,
    *,
    model: Callable[[Any], float | None],
    rows: tuple[str, Sequence[float]],
    cols: tuple[str, Sequence[float]],
    value_name: str = "per_share",
) -> pl.DataFrame:
    """``model(inputs)`` at every combination of two input fields.

    ``inputs`` is any frozen inputs dataclass in this module (or
    :class:`markets_workbench.equity.implied.DcfInputs`); ``model`` maps it to one number,
    for example ``lambda i: fcff_dcf(i)[1].per_share_gordon``. ``rows`` and ``cols`` are
    ``(field, values)`` pairs, such as ``("wacc", [...])`` by ``("terminal_growth",
    [...])`` or ``("ebit_margin", [...])`` by ``("revenue_growth", [...])``; a scalar
    replaces a per-year path for every year.

    Returns the long frame :func:`markets_workbench.equity.implied.implied_grid` uses:
    ``[row_field, col_field, value_name, solved]``, where ``solved`` is False and the
    value null wherever the cell's inputs are invalid together (a ValueError, such as
    terminal growth at or above WACC) or the model returns None, NaN or an infinite
    value. ``value_name`` must differ from both fields and from ``solved``.
    """
    row_field, row_values = rows
    col_field, col_values = cols
    names = {f.name for f in fields(inputs)}
    unknown = {row_field, col_field} - names
    if unknown:
        raise ValueError(f"unknown inputs: {sorted(unknown)}")
    if row_field == col_field:
        raise ValueError("rows and cols must be different inputs")
    if value_name in {row_field, col_field, "solved"}:
        raise ValueError(f"value_name {value_name!r} would overwrite a grid column")
    out = []
    for r in row_values:
        for c in col_values:
            try:
                v = model(replace(inputs, **{row_field: r, col_field: c}))
            except ValueError:
                v = None
            solved = v is not None and math.isfinite(v)
            out.append(
                {row_field: r, col_field: c, value_name: v if solved else None, "solved": solved}
            )
    schema = {
        row_field: pl.Float64,
        col_field: pl.Float64,
        value_name: pl.Float64,
        "solved": pl.Boolean,
    }
    return pl.DataFrame(out, schema=schema)


# ------------------------------------------------------------------ 8. Beneish M-score

#: Beneish (1999) eight-variable probit coefficients and intercept.
BENEISH_INTERCEPT = -4.84
BENEISH_COEFFICIENTS: dict[str, float] = {
    "dsri": 0.920,
    "gmi": 0.528,
    "aqi": 0.404,
    "sgi": 0.892,
    "depi": 0.115,
    "sgai": -0.172,
    "tata": 4.679,
    "lvgi": -0.327,
}
#: Beneish (1999) cutoff for the eight-variable model (probit 3.75 percent, chosen at
#: 20:1 to 30:1 relative error costs): above it, a likely manipulator.
BENEISH_THRESHOLD = -1.78
#: Cutoff widely quoted for the M-score and commonly attributed to Beneish's
#: five-variable model; applied to the eight-variable score it flags more companies.
BENEISH_CONSERVATIVE_THRESHOLD = -2.22


@dataclass(frozen=True)
class BeneishYear:
    """One fiscal year of statement items for :func:`beneish_m_score`, all in dollars.

    Attributes:
        sales: Net sales (revenue).
        cogs: Cost of goods sold.
        receivables: Net accounts receivable at year end.
        current_assets: Total current assets at year end.
        ppe: Net property, plant and equipment at year end.
        depreciation: Depreciation expense for the year (excluding amortization).
        total_assets: Total assets at year end.
        sga: Selling, general and administrative expense.
        current_liabilities: Total current liabilities at year end.
        long_term_debt: Long-term debt at year end.
        income_continuing: Income from continuing operations (current year only).
        cfo: Cash flow from operations (current year only).
    """

    sales: float
    cogs: float
    receivables: float
    current_assets: float
    ppe: float
    depreciation: float
    total_assets: float
    sga: float
    current_liabilities: float
    long_term_debt: float
    income_continuing: float | None = None
    cfo: float | None = None


@dataclass(frozen=True)
class BeneishScore:
    """Output of :func:`beneish_m_score`: the eight indices, the score and the flags.

    An index is None when a denominator is not positive or an input is NaN or infinite;
    the score, probability and flags are None unless every index is finite.
    ``probability`` is the standard normal CDF of the score. The probit was fitted on a
    sample that oversampled manipulators (74 against 2,332 controls), so it is a model
    score for ranking, not a calibrated probability.
    ``flag`` compares with :data:`BENEISH_THRESHOLD` (-1.78), ``flag_conservative`` with
    :data:`BENEISH_CONSERVATIVE_THRESHOLD` (-2.22).
    """

    dsri: float | None
    gmi: float | None
    aqi: float | None
    sgi: float | None
    depi: float | None
    sgai: float | None
    tata: float | None
    lvgi: float | None
    m_score: float | None
    probability: float | None
    flag: bool | None
    flag_conservative: bool | None

    def as_dict(self) -> dict[str, float | bool | None]:
        return _as_dict(self)

    def components(self) -> pl.DataFrame:
        """One row per index: index, value, coefficient, contribution (value x coefficient)."""
        rows = []
        for name, coef in BENEISH_COEFFICIENTS.items():
            v = getattr(self, name)
            rows.append(
                {
                    "index": name,
                    "value": v,
                    "coefficient": coef,
                    "contribution": None if v is None else v * coef,
                }
            )
        return pl.DataFrame(
            rows,
            schema={
                "index": pl.String,
                "value": pl.Float64,
                "coefficient": pl.Float64,
                "contribution": pl.Float64,
            },
        )


def beneish_m_score(
    current: BeneishYear, prior: BeneishYear, *, zero_change_as_one: bool = False
) -> BeneishScore:
    """Eight-variable Beneish M-score from two consecutive fiscal years.

    - DSRI = (receivables / sales)_t / (receivables / sales)_t-1
    - GMI = gross margin_t-1 / gross margin_t, gross margin = (sales - COGS) / sales
    - AQI = [1 - (current assets + net PP&E) / total assets]_t / [same]_t-1
    - SGI = sales_t / sales_t-1
    - DEPI = [dep / (dep + net PP&E)]_t-1 / [dep / (dep + net PP&E)]_t
    - SGAI = (SG&A / sales)_t / (SG&A / sales)_t-1
    - LVGI = [(current liabilities + long-term debt) / total assets]_t / [same]_t-1
    - TATA = (income from continuing operations_t - CFO_t) / total assets_t

    M = -4.84 + 0.920 DSRI + 0.528 GMI + 0.404 AQI + 0.892 SGI + 0.115 DEPI
    - 0.172 SGAI + 4.679 TATA - 0.327 LVGI. ``current`` needs ``income_continuing`` and
    ``cfo``. TATA uses the cash-flow form of total accruals (Beneish, Lee and Nichols
    2013); AQI follows Beneish (1999) and does not add securities to the hard assets.

    A ratio over a zero base is None. With ``zero_change_as_one``, an index whose
    numerator and base are both zero (no receivables, no soft assets or no depreciation
    in either year) is set to 1, the no-change value; a zero base under a non-zero
    numerator stays None.
    """
    if current.income_continuing is None or current.cfo is None:
        raise ValueError("the current year needs income_continuing and cfo")

    def index(numerator: float | None, base: float | None) -> float | None:
        if zero_change_as_one and numerator == 0 and base == 0:
            return 1.0
        return _ratio(numerator, base)

    def gross_margin(y: BeneishYear) -> float | None:
        return _ratio(y.sales - y.cogs, y.sales)

    def soft_assets(y: BeneishYear) -> float | None:
        share = _ratio(y.current_assets + y.ppe, y.total_assets)
        return None if share is None else 1 - share

    def dep_rate(y: BeneishYear) -> float | None:
        return _ratio(y.depreciation, y.depreciation + y.ppe)

    def leverage(y: BeneishYear) -> float | None:
        return _ratio(y.current_liabilities + y.long_term_debt, y.total_assets)

    idx: dict[str, float | None] = {
        "dsri": index(
            _ratio(current.receivables, current.sales), _ratio(prior.receivables, prior.sales)
        ),
        "gmi": index(gross_margin(prior), gross_margin(current)),
        "aqi": index(soft_assets(current), soft_assets(prior)),
        "sgi": _ratio(current.sales, prior.sales),
        "depi": index(dep_rate(prior), dep_rate(current)),
        "sgai": index(_ratio(current.sga, current.sales), _ratio(prior.sga, prior.sales)),
        "tata": _ratio(current.income_continuing - current.cfo, current.total_assets),
        "lvgi": index(leverage(current), leverage(prior)),
    }
    m = probability = None
    flag = flag_conservative = None
    present = {k: v for k, v in idx.items() if v is not None and math.isfinite(v)}
    if len(present) == len(idx):
        m = BENEISH_INTERCEPT + sum(BENEISH_COEFFICIENTS[k] * v for k, v in present.items())
        probability = 0.5 * (1 + math.erf(m / math.sqrt(2)))
        flag = m > BENEISH_THRESHOLD
        flag_conservative = m > BENEISH_CONSERVATIVE_THRESHOLD
    return BeneishScore(
        **idx,
        m_score=m,
        probability=probability,
        flag=flag,
        flag_conservative=flag_conservative,
    )


# ------------------------------------------------------------------ 9. Simple LBO

_LBO_PATHS = ("ebitda_growth", "da_pct_ebitda", "capex_pct_ebitda")


@dataclass(frozen=True)
class LboInputs:
    """Inputs to :func:`simple_lbo`.

    Attributes:
        ebitda: Entry (last twelve months) EBITDA, dollars.
        entry_multiple: Entry EV / EBITDA, a multiple.
        exit_multiple: Exit EV / EBITDA on year-``horizon`` EBITDA, a multiple.
        debt_pct: Entry debt / entry EV, decimal in [0, 1).
        horizon: Holding period in years. None infers it from the per-year paths.
        ebitda_growth: EBITDA growth, decimal (per year).
        interest_rate: Interest on beginning-of-year debt, annual decimal.
        tax_rate: Tax on positive pretax income, decimal; a loss pays no tax.
        da_pct_ebitda: Depreciation and amortization / EBITDA, decimal (per year).
        capex_pct_ebitda: Capital expenditure plus working-capital investment / EBITDA,
            decimal (per year).
        cash_sweep: Share of positive free cash flow used to repay debt, decimal in
            [0, 1]; the rest (and anything left once debt is repaid) builds cash.
        transaction_fees: Fees funded with equity at entry, dollars.
    """

    ebitda: float
    entry_multiple: float
    exit_multiple: float
    debt_pct: float
    horizon: int | None = 5
    ebitda_growth: PerYear = 0.0
    interest_rate: float = 0.0
    tax_rate: float = 0.0
    da_pct_ebitda: PerYear = 0.0
    capex_pct_ebitda: PerYear = 0.0
    cash_sweep: float = 1.0
    transaction_fees: float = 0.0

    def __post_init__(self) -> None:
        _freeze_paths(self, _LBO_PATHS)
        paths = {name: getattr(self, name) for name in _LBO_PATHS}
        object.__setattr__(self, "horizon", _resolve_horizon(self.horizon, paths))
        if self.ebitda <= 0:
            raise ValueError("ebitda must be positive")
        if self.entry_multiple <= 0 or self.exit_multiple <= 0:
            raise ValueError("entry and exit multiples must be positive")
        if not 0 <= self.debt_pct < 1:
            raise ValueError("debt_pct must be in [0, 1)")
        if not 0 <= self.tax_rate <= 1:
            raise ValueError("tax_rate must be between 0 and 1")
        if not 0 <= self.cash_sweep <= 1:
            raise ValueError("cash_sweep must be between 0 and 1")
        if self.transaction_fees < 0:
            raise ValueError("transaction_fees must be non-negative")

    @property
    def years(self) -> int:
        """The resolved holding period."""
        assert self.horizon is not None  # set in __post_init__
        return self.horizon


@dataclass(frozen=True)
class LboResult:
    """Output of :func:`simple_lbo`. Money in dollars; ``irr`` an annual decimal.

    ``exit_equity`` is EV - debt + cash at exit and may be negative (debt above EV);
    the equity holders' proceeds are floored at zero, so ``multiple_of_money`` is
    max(exit equity, 0) / entry equity and ``irr`` is -1 when they are wiped out.
    """

    entry_ev: float
    entry_debt: float
    entry_equity: float
    exit_ev: float
    exit_debt: float
    exit_cash: float
    exit_equity: float
    multiple_of_money: float
    irr: float

    def as_dict(self) -> dict[str, float]:
        return _as_dict(self)


_LBO_SCHEMA = {
    "year": pl.Int64,
    "ebitda": pl.Float64,
    "depreciation": pl.Float64,
    "ebit": pl.Float64,
    "interest": pl.Float64,
    "taxes": pl.Float64,
    "net_income": pl.Float64,
    "capex": pl.Float64,
    "fcf": pl.Float64,
    "beginning_debt": pl.Float64,
    "debt_change": pl.Float64,
    "ending_debt": pl.Float64,
    "cash": pl.Float64,
}


def simple_lbo(inputs: LboInputs) -> tuple[pl.DataFrame, LboResult]:
    """Paper LBO: the yearly debt schedule and the equity returns.

    Entry EV = entry multiple x EBITDA_0; debt = debt_pct x EV; equity = EV + fees -
    debt. Each year: interest = rate x beginning debt; taxes = t x max(EBIT - interest,
    0); FCF = net income + D&A - capex. Positive FCF repays debt up to ``cash_sweep``
    (the rest builds cash); a shortfall draws cash first, then adds debt. Exit EV = exit
    multiple x EBITDA_N; exit equity = EV - debt + cash. Multiple of money = exit equity
    / entry equity; with no interim distributions, IRR = MoM^(1/N) - 1. Simplifications:
    no loss carryforward (a loss year pays no tax but shields nothing later), and cash
    earns no interest.

    Frame columns: year, ebitda, depreciation, ebit, interest, taxes, net_income, capex,
    fcf, beginning_debt, debt_change (negative for a paydown), ending_debt, cash.
    """
    n = inputs.years
    growth = _per_year(inputs.ebitda_growth, n, "ebitda_growth")
    da = _per_year(inputs.da_pct_ebitda, n, "da_pct_ebitda")
    capex = _per_year(inputs.capex_pct_ebitda, n, "capex_pct_ebitda")
    entry_ev = inputs.entry_multiple * inputs.ebitda
    entry_debt = inputs.debt_pct * entry_ev
    entry_equity = entry_ev + inputs.transaction_fees - entry_debt
    ebitda, debt, cash = inputs.ebitda, entry_debt, 0.0
    rows = []
    for t in range(1, n + 1):
        ebitda *= 1 + growth[t - 1]
        dep = da[t - 1] * ebitda
        ebit = ebitda - dep
        interest = inputs.interest_rate * debt
        taxes = inputs.tax_rate * max(ebit - interest, 0.0)
        net_income = ebit - interest - taxes
        spend = capex[t - 1] * ebitda
        fcf = net_income + dep - spend
        begin = debt
        if fcf >= 0:
            paydown = min(fcf * inputs.cash_sweep, debt)
            debt -= paydown
            cash += fcf - paydown
        else:
            from_cash = min(cash, -fcf)
            cash -= from_cash
            debt += -fcf - from_cash
        rows.append(
            {
                "year": t,
                "ebitda": ebitda,
                "depreciation": dep,
                "ebit": ebit,
                "interest": interest,
                "taxes": taxes,
                "net_income": net_income,
                "capex": spend,
                "fcf": fcf,
                "beginning_debt": begin,
                "debt_change": debt - begin,
                "ending_debt": debt,
                "cash": cash,
            }
        )
    exit_ev = inputs.exit_multiple * ebitda
    exit_equity = exit_ev - debt + cash
    mom = max(exit_equity, 0.0) / entry_equity
    return pl.DataFrame(rows, schema=_LBO_SCHEMA), LboResult(
        entry_ev=entry_ev,
        entry_debt=entry_debt,
        entry_equity=entry_equity,
        exit_ev=exit_ev,
        exit_debt=debt,
        exit_cash=cash,
        exit_equity=exit_equity,
        multiple_of_money=mom,
        irr=mom ** (1 / n) - 1,
    )
