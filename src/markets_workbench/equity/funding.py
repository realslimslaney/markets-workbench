"""Funding and dilution after the reverse DCF: cash, borrowing and follow-on offerings (pure).

The reverse DCF (:mod:`markets_workbench.equity.implied`) values the operating assets and adds
today's cash less today's debt. It does not say how a firm that burns cash pays its way
until its cash flows turn, or what that does to the share count. This module is a layer
outside :func:`~markets_workbench.equity.implied.value` that answers both, year by year, and
never changes total equity value today.

- **Operating value** rolls forward at the model's own cost of capital: V_t = V_{t-1} x
  (1 + r_t) - FCFF_t, from V_0 = the model's operating value. At the horizon it lands on
  the terminal value, less any after-horizon take-or-pay shortfalls valued at the horizon
  (:func:`operating_value_path`). The cash burn being funded is already in V_0 as
  negative FCFF, so funding it lowers value per share only through the issue terms and
  fees, never through the burn itself.
- **Equity before issuance** in year t is E_t = A(V_t) + cash_t - debt_t, where A is the
  engine's own failure rule (:func:`markets_workbench.equity.implied.failure_adjusted`)
  applied to the rolled operating value at that date: A(V) = V - p x max(V - max(recovery
  x V, liquidation value), 0). E_0 is the model's equity value exactly. Cash already
  realized is not haircut. With a positive V_t and no liquidation floor A(V_t) is the
  constant share 1 - p x (1 - recovery) of V_t; a negative V_t is never haircut, so it is
  never made less negative; with no failure probability the roll is exact.
- **Why fair value per share can fall.** Before funding, E_t - E_{t-1} = A(V_t) -
  A(V_{t-1}) + FCFF_t + interest. Where V stays negative this is r_t x V_{t-1} plus the
  after-tax interest on cash: a negative operating value accretes at the cost of capital
  (it becomes more negative) while cash earns only ``cash_yield``, so equity falls. Where
  V stays positive under a failure probability it is (1 - p(1 - recovery)) x r_t x
  V_{t-1} plus p(1 - recovery) x FCFF_t plus interest: the year's burn leaves cash in
  full while the adjusted value rises by only the adjusted share of it.
- **Cash** rolls forward: last year's cash, plus FCFF, plus after-tax interest on opening
  cash at ``cash_yield``, less after-tax interest on opening debt at ``cost_of_debt``,
  plus debt issued and equity raised, less issue costs. Interest and financing are
  outside FCFF: they move the balances E_t counts, never the operating value. Interest is
  taxed, or shields tax, at the model's tax rate in every year, without the loss
  carryforward: in a loss year this understates interest income after tax and overstates
  the shield on interest expense. A negative balance (an unfunded gap) earns and costs
  nothing.
- **Value consistency.** With no failure probability, E_0 is the value of E_T at the
  cost of capital only when cash earns each year's cost of capital after tax
  (``cash_yield`` x (1 - tax) = r_t): at a lower yield every dollar held loses value
  against the discount rate, and ``cash_yield`` = 0 is the conservative end. Borrowing
  changes neither the cost of capital nor the failure probability, so it lifts year-T
  value per share at no modeled risk: year-T values are not comparable across funding
  choices. A zero ``cost_of_debt`` with a positive ``debt_share`` is free money
  (:attr:`FundingInputs.borrows_free`), and a ``cost_of_debt`` charges interest on any
  debt already in the inputs.
- **Funding.** Offerings set by hand (:class:`Offering`) are made first, in their year.
  If cash would then end the year below ``minimum_cash`` and ``auto_fund`` is on, the gap
  is funded ``debt_share`` by debt, up to ``debt_cap`` of total debt when set, and the
  rest by an automatic offering at the fair value per share less ``auto_discount``,
  grossed up so its proceeds after ``issue_cost`` fill the gap. With ``auto_fund`` off
  the gap is reported (``unfunded``) and cash may fall below the minimum.
- **Pricing.** An offering of R at price p adds R / p shares. The fair value per share
  before it is E / S, equity before the offering over the shares then outstanding. At
  that price with no issue cost value per share is unchanged: new holders pay what their
  shares are worth. A discount, or a fixed price below fair value, moves value from
  existing holders to new ones; a fixed price above it moves value the other way. Issue
  costs are a loss shared by both: at fair value a fee leaves value per share after the
  offering below the price, so new holders bear their stake's share of it. Where equity
  before an offering is not positive, an offering at the model's value cannot be priced:
  it is not made and is reported (``unpriced``). Where it is positive but below
  :data:`THIN_EQUITY` of the amount, the offering is made and the year flagged
  (``thin_equity_years``): the price rests on a sliver of value.
- **Return from the price** (secondary): the annual return from a given price to the
  year-T value per share, which is convergence to the model's value on a path where the
  firm survives to year T, with the failure haircut still applied then and cash at
  ``cash_yield``. It is not a forecast of the share price.

Conventions: money in dollars, rates as decimals. Years are calendar years: model year t
is ``base_year`` + t, and ``base_year`` 0 makes them model years. Funding happens at the
end of each year, so a trough inside a year is not seen. Debt is never repaid within the
horizon, surplus cash is never paid out, and nothing is projected after the horizon.
There is no lever for stock-based compensation: the GAAP margin already charges future
grants, and existing options, restricted stock units and note conversions are in the
opening fully diluted share count.
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from markets_workbench.equity import implied as im

#: How an offering is priced: at the model's fair value per share less a discount, or at
#: a fixed price per share.
BASES: tuple[str, ...] = ("model", "fixed")

#: An offering at the model's value is flagged (``thin_equity_years``) when equity before
#: it is positive but below this share of its gross amount: existing holders then keep
#: under about a tenth of the firm, and the price moves almost one for one with any error
#: in the value.
THIN_EQUITY = 0.1

#: The warning the report and the workbench show when borrowing costs nothing.
FREE_DEBT_NOTE = (
    "Borrowing is set to cost nothing: a debt share above zero with a cost of debt of zero "
    "is free money, which lifts year-end cash and the value per share at the horizon. Set "
    "a cost of debt before reading them."
)


def _is_real(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _rate(name: str, x: Any, *, upper: float = 1.0, closed: bool = False) -> float:
    """``x`` as a float in [0, upper) (or [0, upper] when ``closed``), else ValueError."""
    inside = _is_real(x) and math.isfinite(x) and 0 <= x and (x <= upper if closed else x < upper)
    if not inside:
        bound = f"{upper}]" if closed else f"{upper})"
        raise ValueError(f"{name} must be a number in [0, {bound}, got {x!r}")
    return float(x)


@dataclass(frozen=True)
class Offering:
    """A follow-on equity offering set by hand.

    ``year`` is a calendar year (``base_year`` + model year in :func:`funding_plan`);
    ``amount`` is gross proceeds in dollars. ``basis`` ``"model"`` issues at the model's
    fair value per share at that date less ``discount``; ``"fixed"`` issues at ``price``
    per share and takes no discount. ``label`` names it in tables.
    """

    year: int
    amount: float
    basis: str = "model"
    discount: float = 0.0
    price: float | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.year, int) or isinstance(self.year, bool):
            raise ValueError(f"offering year must be a whole number, got {self.year!r}")
        if not (_is_real(self.amount) and math.isfinite(self.amount) and self.amount > 0):
            raise ValueError(
                f"offering amount must be a positive number of dollars, got {self.amount!r}"
            )
        if self.basis not in BASES:
            raise ValueError(f"offering basis must be one of {list(BASES)}, got {self.basis!r}")
        object.__setattr__(self, "amount", float(self.amount))
        object.__setattr__(self, "discount", _rate("offering discount", self.discount))
        if self.basis == "fixed":
            if self.price is None:
                raise ValueError("an offering at a fixed price needs a price")
            if not (_is_real(self.price) and math.isfinite(self.price) and self.price > 0):
                raise ValueError(f"offering price must be a positive number, got {self.price!r}")
            if self.discount:
                raise ValueError("an offering at a fixed price takes no discount")
            object.__setattr__(self, "price", float(self.price))
        elif self.price is not None:
            raise ValueError("price applies to an offering at a fixed price (basis 'fixed') only")
        if not isinstance(self.label, str):
            raise ValueError("offering label must be text")


@dataclass(frozen=True)
class FundingInputs:
    """How a cash gap is funded. The defaults are placeholders, not neutral settings.

    ``minimum_cash`` is the year-end balance to keep, in dollars. ``cash_yield`` and
    ``cost_of_debt`` are pre-tax rates on opening cash and opening debt. ``debt_share`` is
    the share of a gap funded by debt, up to ``debt_cap`` of total debt (no cap when None).
    ``auto_fund`` turns automatic funding on; ``auto_discount`` is the discount to fair
    value of an automatic offering and ``issue_cost`` the share of gross proceeds every
    equity offering pays in fees. ``offerings`` are made by hand (:class:`Offering`).

    A zero ``cash_yield`` is the conservative end: cash earns nothing, so gaps come sooner
    and are larger. The roll is value-consistent only when ``cash_yield`` x (1 - tax)
    equals the cost of capital. A zero ``cost_of_debt`` with a positive ``debt_share``
    makes borrowing free (:attr:`borrows_free`); it is allowed, because a note can pay no
    cash coupon and a page moves one slider at a time, but the report and the workbench
    warn (:data:`FREE_DEBT_NOTE`).
    """

    minimum_cash: float = 0.0
    cash_yield: float = 0.0
    cost_of_debt: float = 0.0
    debt_share: float = 0.0
    debt_cap: float | None = None
    auto_fund: bool = True
    auto_discount: float = 0.0
    issue_cost: float = 0.0
    offerings: tuple[Offering, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not (
            _is_real(self.minimum_cash)
            and math.isfinite(self.minimum_cash)
            and self.minimum_cash >= 0
        ):
            raise ValueError(
                f"minimum_cash must be finite and zero or more, got {self.minimum_cash!r}"
            )
        object.__setattr__(self, "minimum_cash", float(self.minimum_cash))
        for name in ("cash_yield", "cost_of_debt", "auto_discount", "issue_cost"):
            object.__setattr__(self, name, _rate(name, getattr(self, name)))
        object.__setattr__(self, "debt_share", _rate("debt_share", self.debt_share, closed=True))
        if self.debt_cap is not None:
            if not (_is_real(self.debt_cap) and math.isfinite(self.debt_cap) and self.debt_cap >= 0):
                raise ValueError(f"debt_cap must be finite and zero or more, got {self.debt_cap!r}")
            object.__setattr__(self, "debt_cap", float(self.debt_cap))
        if not isinstance(self.auto_fund, bool):
            raise ValueError("auto_fund must be true or false")
        if isinstance(self.offerings, (str, bytes)) or not isinstance(self.offerings, Sequence):
            raise ValueError("offerings must be a sequence of Offering")
        if not all(isinstance(o, Offering) for o in self.offerings):
            raise ValueError("offerings must be a sequence of Offering")
        # a tuple keeps the inputs hashable, so a page can cache on them
        object.__setattr__(self, "offerings", tuple(self.offerings))

    @property
    def borrows_free(self) -> bool:
        """True when a gap may be borrowed at no cost: a positive ``debt_share``, a zero
        ``cost_of_debt`` and a cap, if any, that leaves room to borrow."""
        room = self.debt_cap is None or self.debt_cap > 0
        return self.debt_share > 0 and self.cost_of_debt == 0 and room


#: Columns of :attr:`FundingResult.frame` and their types, one row per model year.
FUNDING_SCHEMA: dict[str, pl.DataType] = {
    "year": pl.Int64,
    "calendar_year": pl.Int64,
    "fcff": pl.Float64,
    "interest_income": pl.Float64,
    "interest_expense": pl.Float64,
    "funding_gap": pl.Float64,
    "debt_issued": pl.Float64,
    "equity_raised": pl.Float64,
    "issue_costs": pl.Float64,
    "cash": pl.Float64,
    "debt": pl.Float64,
    "unfunded": pl.Float64,
    "unpriced": pl.Float64,
    "operating_value": pl.Float64,
    "equity_before_issue": pl.Float64,
    "fair_value_per_share": pl.Float64,
    "issue_price": pl.Float64,
    "new_shares": pl.Float64,
    "shares": pl.Float64,
    "value_per_share": pl.Float64,
    "ownership_retained": pl.Float64,
}


@dataclass(frozen=True)
class FundingSummary:
    """Headline figures of a funding plan, in dollars and shares.

    ``opening_equity`` is ``value(inputs).equity_value``, read from the valuation, and
    ``value_per_share_today`` is E_0 / S_0, the model's value per share; issuance at fair
    value never moves it. ``value_per_share_after_terms`` restates it for the issuance
    terms: today's value times the year-N value per share over that of a reference run
    that makes every offering, with the same proceeds net of fees, at its fair value with
    no fee. The two runs share every balance, so the ratio is the reference shares over
    the actual shares at the horizon and needs no discount rate. It is None where the
    ratio cannot state it: when an offering was made at a fixed price while fair value was
    not positive, and when today's value per share is not positive and an offering moved
    value (a discount, a fee, or a fixed price other than fair value), because the ratio
    then scales a value that is not positive by the share of the firm today's holders
    keep and would show their loss as a gain. With today's value not positive and every
    offering at fair value with no fee, nothing moves and it is today's value.

    Two measures of the terms, not to be added: ``cost_to_holders_today`` is S_0 x (value
    per share today - value per share after the terms), what today's holders lose, in
    today's dollars (None with ``value_per_share_after_terms``). ``value_transferred`` is
    the gain to new investors: the sum over offerings of new shares x value per share just
    after the offering, less the gross amount paid, in dollars of each offering's year,
    after their share of the fees; negative when they lose (a fee at fair value, or a
    fixed price above it).

    ``first_shortfall_year`` is the first calendar year in which cash before any funding
    would end below the minimum. ``unpriced`` is the largest amount of offerings at the
    model's value left unpriced in any one year (``unpriced_years``): an automatic
    remainder that cannot be priced stays unfunded and is part of the next year's amount,
    so the yearly amounts are not added. ``thin_equity_years`` are the years with an
    offering at the model's value priced on equity before it below :data:`THIN_EQUITY` of
    its gross amount. ``return_from_price`` is secondary: the annual return from ``price``
    to the year-N value per share, which is convergence to the model's value on a path
    where the firm survives, with the failure haircut still applied at year N and cash at
    ``cash_yield``.
    """

    opening_equity: float
    value_per_share_today: float
    value_per_share_after_terms: float | None
    horizon_value_per_share: float
    value_transferred: float
    equity_raised: float
    issue_costs: float
    debt_issued: float
    shares_today: float
    shares_at_horizon: float
    ownership_retained: float
    first_shortfall_year: int | None
    lowest_cash: float
    lowest_cash_year: int
    unfunded_years: tuple[int, ...]
    largest_unfunded: float
    unpriced: float
    price: float | None = None
    return_from_price: float | None = None
    cost_to_holders_today: float | None = None
    unpriced_years: tuple[int, ...] = ()
    thin_equity_years: tuple[int, ...] = ()


@dataclass(frozen=True)
class FundingResult:
    """Output of :func:`funding_plan`: the year-by-year ``frame`` and its ``summary``."""

    frame: pl.DataFrame
    summary: FundingSummary


def operating_value_path(inputs: im.DcfInputs) -> list[float]:
    """Going-concern operating value at years 0 to ``horizon``.

    V_0 is :attr:`~markets_workbench.equity.implied.Valuation.operating_value`; then V_t =
    V_{t-1} x (1 + r_t) - FCFF_t on the model's cost-of-capital path and free cash flow.
    V at the horizon equals the terminal value less the after-horizon shortfalls valued
    at the horizon (``pv_tail_shortfall`` / the year-``horizon`` discount factor).
    """
    v = im.value(inputs).operating_value
    path = [v]
    for row in im.project(inputs).iter_rows(named=True):
        v = v * (1 + row["cost_of_capital"]) - row["fcff"]
        path.append(v)
    return path


def _below(minimum: float, cash: float) -> float:
    """How far ``cash`` is below ``minimum``; zero within rounding of the larger amount, so
    a gap filled to the minimum does not show as a gap of a fraction of a cent."""
    gap = minimum - cash
    return gap if gap > 1e-12 * max(1.0, abs(minimum), abs(cash)) else 0.0


def _offerings_by_year(
    funding: FundingInputs, *, base_year: int, horizon: int
) -> dict[int, list[Offering]]:
    first, last = base_year + 1, base_year + horizon
    by_year: dict[int, list[Offering]] = {}
    for offering in funding.offerings:
        if not first <= offering.year <= last:
            raise ValueError(
                f"offering year {offering.year} is outside the projection ({first} to {last})"
            )
        by_year.setdefault(offering.year, []).append(offering)
    return by_year


def funding_plan(
    inputs: im.DcfInputs,
    funding: FundingInputs,
    *,
    base_year: int = 0,
    price: float | None = None,
) -> FundingResult:
    """Roll cash, debt, operating value and the share count over the projection.

    Opening cash, debt and shares are the inputs' (``shares`` is required), so cash that
    an offering already in the base, such as an IPO, put in ``inputs.cash`` is not
    counted twice. ``base_year`` turns model years into the calendar years that
    :class:`Offering` uses; ``price`` (optional) sets the secondary return in the summary.
    The module docstring gives the rules; :data:`FUNDING_SCHEMA` the columns:

    - ``interest_income`` and ``interest_expense`` are after tax;
    - ``funding_gap`` is how far cash before any funding would end below the minimum;
    - ``unfunded`` is how far it still ends below after all funding; ``unpriced`` holds
      offerings at the model's value that equity before them could not price, so an
      automatic remainder left unpriced is in the next year's figure again;
    - ``equity_before_issue`` and ``fair_value_per_share`` are E_t and E_t / S_{t-1} before
      any offering in the year, E_t on the failure rule at that date; ``issue_price`` is
      equity raised over new shares (the average where a year has several offerings; null
      without one);
    - ``value_per_share`` is equity after the year's funding over the shares then, and
      ``ownership_retained`` the share of the firm a holder at year 0 still owns.

    In every year cash = last year's cash + fcff + interest_income - interest_expense +
    debt_issued + equity_raised - issue_costs.
    """
    if inputs.shares is None:
        raise ValueError("funding_plan needs a share count: set shares in the inputs")
    if not isinstance(base_year, int) or isinstance(base_year, bool):
        raise ValueError("base_year must be a whole number")
    if price is not None and not (_is_real(price) and math.isfinite(price) and price > 0):
        raise ValueError("price must be a positive number when given")
    by_year = _offerings_by_year(funding, base_year=base_year, horizon=inputs.horizon)
    valuation = im.value(inputs)
    tax = inputs.tax_rate
    minimum = funding.minimum_cash
    v = valuation.operating_value
    cash, debt = float(inputs.cash), float(inputs.debt)
    shares = reference = float(inputs.shares)
    # read from the valuation, so E_0 is the model's equity value to the last bit
    opening_equity = valuation.equity_value
    totals = {"raised": 0.0, "costs": 0.0, "debt": 0.0, "transferred": 0.0}
    comparable = True
    first_short: int | None = None
    thin: list[int] = []
    records = []

    for row in im.project(inputs).iter_rows(named=True):
        t = row["year"]
        calendar = base_year + t
        fcff = row["fcff"]
        v = v * (1 + row["cost_of_capital"]) - fcff
        income = funding.cash_yield * max(cash, 0.0) * (1 - tax)
        expense = funding.cost_of_debt * debt * (1 - tax)
        cash = cash + fcff + income - expense
        gap = max(minimum - cash, 0.0)
        if gap > 0 and first_short is None:
            first_short = calendar
        # The failure haircut at this date: the engine's own rule on the rolled operating
        # value, as value() applies it at year 0. It is not a share frozen at year 0, which
        # would leave a value negative at year 0 unhaircut once it turned positive.
        _, adjusted = im.failure_adjusted(v, inputs)
        equity = adjusted + cash - debt
        before, fair = equity, equity / shares
        year = {"raised": 0.0, "costs": 0.0, "new": 0.0, "debt": 0.0, "unpriced": 0.0}

        def issue(gross: float, unit_price: float, net: float | None = None) -> None:
            """Sell ``gross`` of new shares at ``unit_price``, keeping ``net`` after fees
            (gross less the fee by default); the reference run sells the same net proceeds
            at its own fair value with no fee."""
            nonlocal shares, reference, equity, cash, comparable
            if net is None:
                net = gross - funding.issue_cost * gross
            fee = gross - net
            if equity > 0:
                reference += net / (equity / reference)
            else:
                comparable = False
            if opening_equity <= 0 and (fee or unit_price != equity / shares):
                # The restatement is today's value times the share of the firm today's
                # holders keep against the reference run. With today's value not positive
                # that turns a loss to them into a gain, so terms that move value leave it
                # unstated; an offering at fair value with no fee moves none.
                comparable = False
            new = gross / unit_price
            shares += new
            equity += net
            cash += net
            totals["transferred"] += new * equity / shares - gross
            year["raised"] += gross
            year["costs"] += fee
            year["new"] += new

        def flag_thin(gross: float) -> None:
            if equity < THIN_EQUITY * gross and calendar not in thin:
                thin.append(calendar)

        for offering in by_year.get(calendar, []):
            if offering.basis == "fixed":
                issue(offering.amount, offering.price)
            elif equity > 0:
                flag_thin(offering.amount)
                issue(offering.amount, equity / shares * (1 - offering.discount))
            else:
                year["unpriced"] += offering.amount
        short = _below(minimum, cash)
        if short > 0 and funding.auto_fund:
            borrowed = funding.debt_share * short
            if funding.debt_cap is not None:
                borrowed = min(borrowed, max(funding.debt_cap - debt, 0.0))
            debt += borrowed
            cash += borrowed
            year["debt"] = borrowed
            rest = _below(minimum, cash)
            if rest > 0:
                if equity > 0:
                    gross = rest / (1 - funding.issue_cost)
                    flag_thin(gross)
                    unit_price = equity / shares * (1 - funding.auto_discount)
                    issue(gross, unit_price, net=rest)
                else:
                    year["unpriced"] += rest
        for key in ("raised", "costs", "debt"):
            totals[key] += year[key]
        records.append(
            {
                "year": t,
                "calendar_year": calendar,
                "fcff": fcff,
                "interest_income": income,
                "interest_expense": expense,
                "funding_gap": gap,
                "debt_issued": year["debt"],
                "equity_raised": year["raised"],
                "issue_costs": year["costs"],
                "cash": cash,
                "debt": debt,
                "unfunded": _below(minimum, cash),
                "unpriced": year["unpriced"],
                "operating_value": v,
                "equity_before_issue": before,
                "fair_value_per_share": fair,
                "issue_price": year["raised"] / year["new"] if year["new"] else None,
                "new_shares": year["new"],
                "shares": shares,
                "value_per_share": equity / shares,
                "ownership_retained": float(inputs.shares) / shares,
            }
        )

    frame = pl.DataFrame(records, schema=FUNDING_SCHEMA)
    today = opening_equity / float(inputs.shares)
    if not comparable:
        after_terms = None
    elif opening_equity > 0:
        after_terms = today * reference / shares
    else:
        # today's value is not positive and every offering, if any, was at fair value
        # with no fee: the run is its own reference, and the terms cost nothing
        after_terms = today
    last = records[-1]
    low = min(records, key=lambda r: r["cash"])
    unfunded = [r for r in records if r["unfunded"] > 0]
    unpriced = [r for r in records if r["unpriced"] > 0]
    horizon_value = last["value_per_share"]
    years = inputs.horizon
    gain = None
    if price is not None and horizon_value > 0:
        gain = (horizon_value / price) ** (1 / years) - 1
    summary = FundingSummary(
        opening_equity=opening_equity,
        value_per_share_today=today,
        value_per_share_after_terms=after_terms,
        horizon_value_per_share=horizon_value,
        value_transferred=totals["transferred"],
        equity_raised=totals["raised"],
        issue_costs=totals["costs"],
        debt_issued=totals["debt"],
        shares_today=float(inputs.shares),
        shares_at_horizon=shares,
        ownership_retained=float(inputs.shares) / shares,
        first_shortfall_year=first_short,
        lowest_cash=low["cash"],
        lowest_cash_year=low["calendar_year"],
        unfunded_years=tuple(r["calendar_year"] for r in unfunded),
        largest_unfunded=max((r["unfunded"] for r in unfunded), default=0.0),
        # the largest year, not the sum: a remainder left unpriced is in the next year's
        # amount again, so a sum would count the same shortfall once a year
        unpriced=max((r["unpriced"] for r in unpriced), default=0.0),
        price=price,
        return_from_price=gain,
        cost_to_holders_today=(
            None if after_terms is None else float(inputs.shares) * (today - after_terms)
        ),
        unpriced_years=tuple(r["calendar_year"] for r in unpriced),
        thin_equity_years=tuple(thin),
    )
    return FundingResult(frame=frame, summary=summary)
