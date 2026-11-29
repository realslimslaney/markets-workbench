"""All-stock merger arithmetic for the acquirer's shareholders.

A holder of the acquirer needs the value per share after an all-stock deal under premium
and synergy assumptions, weighted by the deal's probability against the standalone value.

The mechanics follow the corporate finance treatment of a stock
offer (mergers and acquisitions: the post-merger value of the combined company and the
price per share once the new shares are issued):

* offer price = target price x (1 + premium)
* exchange ratio = offer price / acquirer price (acquirer shares per target share)
* new shares = exchange ratio x target shares
* target ownership = new shares / (acquirer shares + new shares)
* combined equity = acquirer price x acquirer shares + target price x target shares
  + synergies (no cash leaves the combined company in an all-stock deal)
* acquirer value per share after = combined equity / (acquirer shares + new shares)
* value transfer = premium x target price x target shares
* acquirer repricing = value per share after / acquirer price - 1

The acquirer's value per share is unchanged when synergies equal the value transfer. All
values are market values at the given prices; the module does no I/O. The rules are in
``docs/explanation/methodology.md`` section on the merger grid.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace

import polars as pl

#: Columns of :func:`merger_grid`: the two inputs that vary, then the outcome fields.
GRID_COLUMNS: tuple[str, ...] = (
    "premium",
    "synergies",
    "offer_price",
    "exchange_ratio",
    "new_shares",
    "target_ownership",
    "combined_equity",
    "acquirer_value_per_share_post",
    "value_transfer",
    "acquirer_repricing",
)
#: Columns of :func:`weighted_outcomes`.
WEIGHTED_COLUMNS: tuple[str, ...] = (
    "probability",
    "premium",
    "synergies",
    "standalone_per_share",
    "pro_forma_per_share",
    "weighted_per_share",
    "upside_vs_price",
)


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


@dataclass(frozen=True)
class AllStockInputs:
    """One all-stock offer: the acquirer issues its shares for every target share.

    Attributes:
        acquirer_price: Acquirer share price before the deal, dollars.
        acquirer_shares: Acquirer shares outstanding before the deal.
        target_price: Target share price before the deal (undisturbed), dollars.
        target_shares: Target shares outstanding.
        premium: Offer premium over ``target_price`` as a decimal (0.25 for 25%); at
            least -1.
        synergies: Present value of synergies, dollars (negative for dis-synergies).
    """

    acquirer_price: float
    acquirer_shares: float
    target_price: float
    target_shares: float
    premium: float
    synergies: float = 0.0

    def __post_init__(self) -> None:
        for name in ("acquirer_price", "acquirer_shares", "target_price", "target_shares"):
            if _finite(getattr(self, name), name) <= 0:
                raise ValueError(f"{name} must be positive")
        if _finite(self.premium, "premium") < -1:
            raise ValueError("premium must be at least -1 (a 100% discount)")
        _finite(self.synergies, "synergies")


@dataclass(frozen=True)
class MergerOutcome:
    """:func:`all_stock_merger` of one :class:`AllStockInputs` (formulas in the module doc).

    Prices and equity in dollars, shares in shares, ownership and repricing as decimals.
    """

    offer_price: float
    exchange_ratio: float
    new_shares: float
    target_ownership: float
    combined_equity: float
    acquirer_value_per_share_post: float
    value_transfer: float
    acquirer_repricing: float


def all_stock_merger(inputs: AllStockInputs) -> MergerOutcome:
    """The acquirer's value per share after an all-stock deal.

    Example: an acquirer at $100 with 10 shares buys a target at $50 with 4 shares at a
    20% premium and no synergies. Offer $60, exchange ratio 0.6, 2.4 new shares, target
    ownership 2.4 / 12.4 = 19.35%, combined equity $1,200, value per share after
    1,200 / 12.4 = $96.77, value transfer $40, repricing -3.23%.
    """
    offer_price = inputs.target_price * (1 + inputs.premium)
    exchange_ratio = offer_price / inputs.acquirer_price
    new_shares = exchange_ratio * inputs.target_shares
    total_shares = inputs.acquirer_shares + new_shares
    combined_equity = (
        inputs.acquirer_price * inputs.acquirer_shares
        + inputs.target_price * inputs.target_shares
        + inputs.synergies
    )
    post = combined_equity / total_shares
    return MergerOutcome(
        offer_price=offer_price,
        exchange_ratio=exchange_ratio,
        new_shares=new_shares,
        target_ownership=new_shares / total_shares,
        combined_equity=combined_equity,
        acquirer_value_per_share_post=post,
        value_transfer=inputs.premium * inputs.target_price * inputs.target_shares,
        acquirer_repricing=post / inputs.acquirer_price - 1,
    )


def _values(values: Sequence[float], name: str) -> list[float]:
    if isinstance(values, str) or not len(values):
        raise ValueError(f"{name} must be a non-empty sequence of numbers")
    return [_finite(x, f"{name}[{i}]") for i, x in enumerate(values)]


def merger_grid(
    inputs: AllStockInputs, *, premiums: Sequence[float], synergies: Sequence[float]
) -> pl.DataFrame:
    """:func:`all_stock_merger` for every premium and synergy, premiums outermost.

    ``inputs`` sets the prices and share counts; its own premium and synergies are
    replaced. One row per (premium, synergy) in the order given, columns
    :data:`GRID_COLUMNS`. Raises ValueError for an empty or non-finite axis or a
    premium below -1.
    """
    rows = []
    for premium in _values(premiums, "premiums"):
        for synergy in _values(synergies, "synergies"):
            outcome = all_stock_merger(replace(inputs, premium=premium, synergies=synergy))
            rows.append({"premium": premium, "synergies": synergy, **asdict(outcome)})
    return pl.DataFrame(rows, schema=dict.fromkeys(GRID_COLUMNS, pl.Float64))


def probability_weighted(
    standalone_per_share: float, outcome_per_share: float, probability: float
) -> float:
    """``(1 - p) x standalone + p x outcome``: the value per share with a deal of
    probability ``p`` (0 to 1)."""
    p = _finite(probability, "probability")
    if not 0 <= p <= 1:
        raise ValueError("probability must be between 0 and 1")
    standalone = _finite(standalone_per_share, "standalone_per_share")
    outcome = _finite(outcome_per_share, "outcome_per_share")
    return (1 - p) * standalone + p * outcome


def weighted_outcomes(
    inputs: AllStockInputs,
    *,
    standalone_per_share: float,
    premiums: Sequence[float],
    probabilities: Sequence[float],
) -> pl.DataFrame:
    """:func:`probability_weighted` for every deal probability and premium.

    Each premium is valued at ``inputs.synergies`` (pass 0 for the no-synergy case).
    ``pro_forma_per_share`` is the acquirer's value per share after the deal,
    ``weighted_per_share`` the probability-weighted value and ``upside_vs_price`` that
    value over ``inputs.acquirer_price`` less 1. Rows by probability, then premium, in
    the order given; columns :data:`WEIGHTED_COLUMNS`.
    """
    probs = _values(probabilities, "probabilities")
    outcomes = [
        (premium, all_stock_merger(replace(inputs, premium=premium)))
        for premium in _values(premiums, "premiums")
    ]
    rows = []
    for p in probs:
        for premium, outcome in outcomes:
            post = outcome.acquirer_value_per_share_post
            weighted = probability_weighted(standalone_per_share, post, p)
            rows.append(
                {
                    "probability": p,
                    "premium": premium,
                    "synergies": inputs.synergies,
                    "standalone_per_share": float(standalone_per_share),
                    "pro_forma_per_share": post,
                    "weighted_per_share": weighted,
                    "upside_vs_price": weighted / inputs.acquirer_price - 1,
                }
            )
    return pl.DataFrame(rows, schema=dict.fromkeys(WEIGHTED_COLUMNS, pl.Float64))
