"""SEC XBRL frames: request planning, per-filer fiscal alignment, valuation snapshots (pure).

One frames document holds every filer's fact for a tag and calendar period, so a
cross-sectional pull over ~3,000 filers is about 300 requests instead of 3,000
companyfacts downloads. Frames carry no fiscal-period metadata, so all alignment below
works from the actual ``start``/``end`` dates: a quarter is a 70 to 100 day duration, a
fiscal year 340 to 380 days, and trailing twelve months is the fiscal year plus the
current-year stub quarters minus the prior-year stubs, only when the stub counts match.
Inputs are ``sec_edgar.FRAME_SCHEMA`` long frames (``frames_to_long`` output).
"""

from __future__ import annotations

import math
from datetime import date, timedelta

import polars as pl

_QUARTER_DAYS = (70, 100)
_ANNUAL_DAYS = (340, 380)
#: The average fiscal quarter, for counting the quarters a stub window should hold.
_QUARTER_LENGTH_DAYS = 365.25 / 4
#: A period one year earlier sits in [end - 385d, end - 345d].
_YEAR = timedelta(days=365)
_YEAR_TOLERANCE = timedelta(days=20)
_ANNUAL_TOLERANCE = timedelta(days=20)
#: A quarter plus the 10-Q filing lag: off-cycle fiscal years (NVDA in late April,
#: AVGO in early May) sit more than 100 days before an August as-of date.
_INSTANT_LOOKBACK = timedelta(days=140)
#: Share counts move slowly, so a cover page up to two quarters old still serves.
_SHARES_LOOKBACK = timedelta(days=200)
_SHARES_LOOKAHEAD = timedelta(days=75)
_DILUTION_TOLERANCE = timedelta(days=45)
#: No exchange-listed company has this many shares (NVIDIA's 24.1 billion is the largest),
#: so a larger filed count is a units error or counts a class that does not trade, such as
#: the ordinary shares behind an ADR. The count is kept in ``shares_filed`` and ``shares``
#: is set to null.
SHARES_CEILING = 50e9
#: A filed count times the latest close above this is implausible as well (the largest
#: company is near $5 trillion). Applied where a close is available:
#: the screen assembly and :func:`valuation_snapshots`.
MARKET_CAP_CEILING = 15e12
#: ``shares_reason`` when a filed count is set aside.
SHARES_REASON_IMPLAUSIBLE = "implausible count"
#: Periods that ended this long ago are closed; their frames rarely change.
_CLOSED_AFTER = timedelta(days=120)

REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RegulatedAndUnregulatedOperatingRevenue",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
]
COST_TAGS = ["CostOfRevenue", "CostOfGoodsAndServicesSold"]
GROSS_PROFIT_TAGS = ["GrossProfit"]
OPERATING_INCOME_TAGS = ["OperatingIncomeLoss"]
NET_INCOME_TAGS = ["NetIncomeLoss"]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities"]
CAPEX_TAGS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PaymentsToAcquireProductiveAssets",
    "PaymentsToAcquireOtherPropertyPlantAndEquipment",
]
SBC_TAGS = ["ShareBasedCompensation"]
RD_TAGS = ["ResearchAndDevelopmentExpense"]
DA_TAGS = ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization"]
DIVIDEND_TAGS = ["PaymentsOfDividends", "PaymentsOfDividendsCommonStock"]
BUYBACK_TAGS = ["PaymentsForRepurchaseOfCommonStock"]
CASH_TAGS = [
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
]
ST_INVESTMENT_TAGS = [
    "ShortTermInvestments",
    "MarketableSecuritiesCurrent",
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
]
DEBT_COMBINED_TAGS = ["DebtLongtermAndShorttermCombinedAmount", "LongTermDebt"]
DEBT_NONCURRENT_TAGS = ["LongTermDebtNoncurrent"]
DEBT_CURRENT_TAGS = ["LongTermDebtCurrent", "DebtCurrent"]
SHARE_TAGS = [
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
]
#: Frames carry only undimensioned facts, so multi-class issuers (META, GOOGL on the
#: cover page) have no share instants at all; the diluted weighted average from the
#: income statement is undimensioned for everyone and stands in.
DILUTED_SHARES_TAGS = ["WeightedAverageNumberOfDilutedSharesOutstanding"]
# Fundamentals for the corporate lens (ROIC, Piotroski F-score, Altman Z).
PRETAX_TAGS = [
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
]
TAX_TAGS = ["IncomeTaxExpenseBenefit"]
INTEREST_TAGS = ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"]
ASSETS_TAGS = ["Assets"]
ASSETS_CURRENT_TAGS = ["AssetsCurrent"]
LIABILITIES_CURRENT_TAGS = ["LiabilitiesCurrent"]
LIABILITIES_TAGS = ["Liabilities"]
EQUITY_TAGS = [
    "StockholdersEquity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
]
RETAINED_EARNINGS_TAGS = ["RetainedEarningsAccumulatedDeficit"]

QUARTERLY_TAGS = (
    REVENUE_TAGS + GROSS_PROFIT_TAGS + COST_TAGS + OPERATING_INCOME_TAGS + NET_INCOME_TAGS
)
ANNUAL_TAGS = (
    QUARTERLY_TAGS
    + OCF_TAGS
    + CAPEX_TAGS
    + SBC_TAGS
    + RD_TAGS
    + DA_TAGS
    + DIVIDEND_TAGS
    + BUYBACK_TAGS
    + PRETAX_TAGS
    + TAX_TAGS
    + INTEREST_TAGS
)
BALANCE_TAGS = (
    CASH_TAGS
    + ST_INVESTMENT_TAGS
    + DEBT_COMBINED_TAGS
    + DEBT_NONCURRENT_TAGS
    + DEBT_CURRENT_TAGS
    + ASSETS_TAGS
    + ASSETS_CURRENT_TAGS
    + LIABILITIES_CURRENT_TAGS
    + LIABILITIES_TAGS
    + EQUITY_TAGS
    + RETAINED_EARNINGS_TAGS
)

_FLOAT_COLUMNS = [
    "revenue_ttm",
    "revenue_ttm_prior",
    "revenue_ttm_yoy",
    "revenue_q",
    "revenue_q_prior",
    "revenue_q_yoy",
    "revenue_fy",
    "revenue_fy_prior",
    "revenue_fy_2",
    "revenue_fy_yoy",
    "revenue_cagr_2y",
    "gross_profit_ttm",
    "gross_margin_ttm",
    "gross_profit_fy",
    "gross_profit_fy_prior",
    "gross_profit_fy_yoy",
    "gross_margin_fy",
    "gross_margin_fy_prior",
    "operating_income_ttm",
    "operating_margin_ttm",
    "net_income_ttm",
    "net_margin_ttm",
    "ocf_fy",
    "capex_fy",
    "fcf_fy",
    "fcf_margin_fy",
    "fcf_fy_prior",
    "fcf_fy_2",
]
#: Fiscal-year-end balances (``_fye`` = latest FY end, ``_fye1`` and ``_fye2`` the two
#: before), for averages and the year-over-year Piotroski signals.
FYE_BALANCE_FIELDS = {
    "assets": ASSETS_TAGS,
    "assets_current": ASSETS_CURRENT_TAGS,
    "liabilities_current": LIABILITIES_CURRENT_TAGS,
    "liabilities": LIABILITIES_TAGS,
    "equity": EQUITY_TAGS,
    "retained_earnings": RETAINED_EARNINGS_TAGS,
    "cash": CASH_TAGS,
}
_FYE_SUFFIXES = ("fye", "fye1", "fye2")
_FLOAT_COLUMNS_FUNDAMENTALS = [
    "operating_income_fy",
    "net_income_fy",
    "net_income_fy_prior",
    "ocf_fy_prior",
    "pretax_income_fy",
    "income_tax_fy",
    "interest_expense_fy",
    "diluted_shares_fy",
    "diluted_shares_fy_prior",
    *[f"{field}_{suffix}" for field in FYE_BALANCE_FIELDS for suffix in _FYE_SUFFIXES],
    *[f"total_debt_{suffix}" for suffix in _FYE_SUFFIXES],
]
_FLOAT_COLUMNS_TAIL = [
    "sbc_fy",
    "sbc_pct_revenue_fy",
    "rd_fy",
    "rd_pct_revenue_fy",
    "da_fy",
    "ebitda_fy",
    "dividends_fy",
    "buybacks_fy",
    "cash",
    "st_investments",
    "total_debt",
]

FRAME_METRICS_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Utf8,
    "entity_name": pl.Utf8,
    "as_of": pl.Date,
    "fiscal_year_end": pl.Date,
    "latest_period_end": pl.Date,
    "latest_is_annual": pl.Boolean,
    "ttm_reason": pl.Utf8,
    **{col: pl.Float64 for col in _FLOAT_COLUMNS},
    "fcf_consistent": pl.Boolean,
    **{col: pl.Float64 for col in _FLOAT_COLUMNS_TAIL},
    "debt_source": pl.Utf8,
    "net_cash": pl.Float64,
    "balance_date": pl.Date,
    "shares": pl.Float64,
    "shares_date": pl.Date,
    "shares_prior": pl.Float64,
    "dilution_yoy": pl.Float64,
    "shares_filed": pl.Float64,
    "shares_reason": pl.Utf8,
    **{col: pl.Float64 for col in _FLOAT_COLUMNS_FUNDAMENTALS},
}

SNAPSHOT_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Utf8,
    "ticker": pl.Utf8,
    "theme": pl.Utf8,
    "sector": pl.Utf8,
    "snapshot": pl.Date,
    "price": pl.Float64,
    "shares": pl.Float64,
    "market_cap": pl.Float64,
    "revenue_ttm": pl.Float64,
    "net_income_ttm": pl.Float64,
    "fcf_fy": pl.Float64,
    "net_cash": pl.Float64,
    "ev": pl.Float64,
    "ev_sales": pl.Float64,
    "pe": pl.Float64,
    "fcf_yield": pl.Float64,
}


# ------------------------------------------------------------------ request planning


def _quarter_end(year: int, quarter: int) -> date:
    month = quarter * 3
    return date(year, month, [31, 30, 30, 31][quarter - 1])


def _period_end(period: str) -> date:
    """Calendar end date of a frames period label (CY2025Q3, CY2025, CY2025Q3I)."""
    label = period.removesuffix("I")
    year = int(label[2:6])
    if "Q" in label:
        return _quarter_end(year, int(label[-1]))
    return date(year, 12, 31)


def _quarter_labels(start: tuple[int, int], end: tuple[int, int]) -> list[str]:
    labels = []
    year, quarter = start
    while (year, quarter) <= end:
        labels.append(f"CY{year}Q{quarter}")
        year, quarter = (year, quarter + 1) if quarter < 4 else (year + 1, 1)
    return labels


def default_periods(as_of: date) -> dict[str, list[str]]:
    """Period labels for a screen run: quarters CY2023Q1 through the latest complete
    calendar quarter, years CY2022 through the as_of year, balance instants for the last
    twelve complete quarters (three fiscal-year ends for the corporate lens), share
    instants for the last nine including the current one."""
    current_quarter = (as_of.month - 1) // 3 + 1
    if current_quarter == 1:
        last_complete = (as_of.year - 1, 4)
    else:
        last_complete = (as_of.year, current_quarter - 1)
    quarters = _quarter_labels((2023, 1), last_complete)
    balance = [f"{label}I" for label in quarters[-12:]]
    current_label = f"CY{as_of.year}Q{current_quarter}I"
    return {
        "quarters": quarters,
        "years": [f"CY{year}" for year in range(2022, as_of.year + 1)],
        "balance_instants": balance,
        "share_instants": balance[-8:] + [current_label],
    }


def frame_requests(
    *,
    quarters: list[str],
    years: list[str],
    balance_instants: list[str],
    share_instants: list[str],
) -> list[tuple[str, str, str, str]]:
    """``(taxonomy, tag, unit, period)`` tuples for :func:`sec_edgar.fetch_frames`."""
    requests: list[tuple[str, str, str, str]] = []
    requests += [("us-gaap", tag, "USD", period) for period in quarters for tag in QUARTERLY_TAGS]
    requests += [("us-gaap", tag, "USD", period) for period in years for tag in ANNUAL_TAGS]
    requests += [
        ("us-gaap", tag, "shares", period)
        for period in [*quarters, *years]
        for tag in DILUTED_SHARES_TAGS
    ]
    requests += [
        ("us-gaap", tag, "USD", period) for period in balance_instants for tag in BALANCE_TAGS
    ]
    requests += [
        (taxonomy, tag, "shares", period) for period in share_instants for taxonomy, tag in SHARE_TAGS
    ]
    return requests


def frame_ttl(period: str, *, today: date) -> timedelta:
    """Disk-cache TTL: 30 days once a period has been closed for 120 days, else one day."""
    if today - _period_end(period) > _CLOSED_AFTER:
        return timedelta(days=30)
    return timedelta(days=1)


# ------------------------------------------------------------------ fiscal alignment

Observation = tuple[date | None, date, float]
TagMap = dict[str, list[Observation]]


def _group_observations(obs: pl.DataFrame) -> dict[str, tuple[str | None, TagMap]]:
    """cik -> (entity_name, tag -> [(start, end, val)])."""
    grouped: dict[str, tuple[str | None, TagMap]] = {}
    if obs.is_empty():
        return grouped
    ordered = obs.sort(["cik", "tag", "end"])
    for cik, entity_name, tag, start, end, val in ordered.select(
        "cik", "entity_name", "tag", "start", "end", "val"
    ).iter_rows():
        name, tags = grouped.setdefault(cik, (entity_name, {}))
        if name is None and entity_name is not None:
            grouped[cik] = (entity_name, tags)
        tags.setdefault(tag, []).append((start, end, val))
    return grouped


def _durations(
    observations: list[Observation], *, as_of: date
) -> tuple[dict[date, float], dict[date, float]]:
    """Discrete quarters and fiscal years (end -> value) ending on or before ``as_of``."""
    quarters: dict[date, float] = {}
    annuals: dict[date, float] = {}
    for start, end, val in observations:
        if start is None or end > as_of:
            continue
        days = (end - start).days
        if _QUARTER_DAYS[0] <= days <= _QUARTER_DAYS[1]:
            quarters[end] = val
        elif _ANNUAL_DAYS[0] <= days <= _ANNUAL_DAYS[1]:
            annuals[end] = val
    return quarters, annuals


def _pick_duration_alias(
    tags: TagMap, aliases: list[str], *, as_of: date
) -> tuple[dict[date, float], dict[date, float]]:
    """Per-period coalesce across aliases: the alias with the freshest period end has
    precedence (declaration order breaks ties), and periods it lacks are filled from the
    next alias. Issuers switch tags over time (one megacap moved from the contract-revenue
    tag to Revenues in 2025), so choosing one alias outright would drop the history
    needed for prior-year comparisons."""
    ranked: list[tuple[tuple[date, int], dict[date, float], dict[date, float]]] = []
    for index, tag in enumerate(aliases):
        quarters, annuals = _durations(tags.get(tag, []), as_of=as_of)
        if not quarters and not annuals:
            continue
        ranked.append(((max([*quarters, *annuals]), -index), quarters, annuals))
    merged_q: dict[date, float] = {}
    merged_a: dict[date, float] = {}
    for _, quarters, annuals in sorted(ranked, key=lambda item: item[0], reverse=True):
        for end, val in quarters.items():
            merged_q.setdefault(end, val)
        for end, val in annuals.items():
            merged_a.setdefault(end, val)
    return merged_q, merged_a


def _instants(observations: list[Observation], *, after: date, until: date) -> dict[date, float]:
    """Instant values with ``after < end <= until``."""
    return {end: val for start, end, val in observations if start is None and after < end <= until}


def _latest_instant(
    tags: TagMap, aliases: list[str], *, after: date, until: date, freshest: bool = True
) -> tuple[date, float] | None:
    """Latest in-window instant across aliases: freshest end wins (``freshest``) or the
    first alias with any in-window value (``freshest=False``)."""
    best: tuple[date, float] | None = None
    for tag in aliases:
        values = _instants(tags.get(tag, []), after=after, until=until)
        if not values:
            continue
        end = max(values)
        if best is None or (freshest and end > best[0]):
            best = (end, values[end])
        if not freshest:
            break
    return best


def _nearest(values: dict[date, float], center: date, tolerance: timedelta) -> date | None:
    """The key closest to ``center`` within ``tolerance``, else None."""
    candidates = [end for end in values if abs(end - center) <= tolerance]
    if not candidates:
        return None
    return min(candidates, key=lambda end: (abs(end - center), end))


def _annual_near(annuals: dict[date, float], end: date | None) -> float | None:
    if end is None:
        return None
    match = _nearest(annuals, end, _ANNUAL_TOLERANCE)
    return None if match is None else annuals[match]


def _ttm_detail(
    quarters: dict[date, float],
    annuals: dict[date, float],
    *,
    fy_end: date | None,
    latest_end: date | None,
) -> tuple[float | None, str | None]:
    """``(FY + current-year stubs - prior-year stubs, None)``; FY alone when the 10-K is
    latest; ``(None, reason)`` when the window cannot be built.

    Reasons: ``no fiscal year``, ``fiscal year not filed`` (the item lacks the anchor
    year), ``no stub quarters after the fiscal year``, ``stub quarters differ (n current
    vs m prior)`` (a missing or extra quarter would silently skew the sum), ``stub
    quarters do not pair a year apart`` and ``missing the <latest> quarter``.

    The prior-year stubs are the quarters after the *prior* fiscal year end: the window
    opens one year and one tolerance after ``fy_match - 1 year``, so a discrete fourth
    quarter of the prior fiscal year (filed by some issuers) is never counted as a stub.
    Each current stub must pair with its own prior-year quarter, one year earlier within
    the tolerance, so two sets of the same size but different quarters are refused.
    """
    if fy_end is None or latest_end is None:
        return None, "no fiscal year"
    fy_match = _nearest(annuals, fy_end, _ANNUAL_TOLERANCE)
    if fy_match is None:
        return None, "fiscal year not filed"
    fy = annuals[fy_match]
    if latest_end <= fy_match:
        return fy, None
    current = {end: val for end, val in quarters.items() if fy_match < end <= latest_end}
    prior = {
        end: val
        for end, val in quarters.items()
        if fy_match - _YEAR + _YEAR_TOLERANCE < end <= latest_end - _YEAR + _YEAR_TOLERANCE
    }
    if not current:
        return None, "no stub quarters after the fiscal year"
    # Every quarter from the fiscal year end to the latest must be there: a quarter missing
    # from both years would otherwise be assumed unchanged (13- and 14-week quarters both
    # round to one).
    expected = round((latest_end - fy_match).days / _QUARTER_LENGTH_DAYS)
    if len(current) < expected:
        return None, f"stub quarters missing ({len(current)} of {expected} since the fiscal year)"
    if len(current) != len(prior):
        return None, f"stub quarters differ ({len(current)} current vs {len(prior)} prior)"
    twins = {_nearest(prior, end - _YEAR, _YEAR_TOLERANCE) for end in current}
    if None in twins or len(twins) != len(current):
        return None, "stub quarters do not pair a year apart"
    if max(current) < latest_end - _ANNUAL_TOLERANCE:
        return None, f"missing the {latest_end.isoformat()} quarter"
    return fy + sum(current.values()) - sum(prior.values()), None


def _ttm(
    quarters: dict[date, float],
    annuals: dict[date, float],
    *,
    fy_end: date | None,
    latest_end: date | None,
) -> float | None:
    """The value half of :func:`_ttm_detail`."""
    return _ttm_detail(quarters, annuals, fy_end=fy_end, latest_end=latest_end)[0]


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0:
        return None
    return numerator / denominator


def _growth(current: float | None, base: float | None) -> float | None:
    if current is None or base is None or base <= 0:
        return None
    return current / base - 1


def _cagr(current: float | None, base: float | None, years: int) -> float | None:
    if current is None or base is None or base <= 0 or current <= 0:
        return None
    return math.exp(math.log(current / base) / years) - 1


def _difference(a: float | None, b: float | None) -> float | None:
    if a is None or b is None:
        return None
    return a - b


def _shares_at(tags: TagMap, *, after: date, until: date) -> tuple[date, float] | None:
    """Shares outstanding on the latest in-window cover/balance date; when both tags
    report that date the larger value wins (the cover page counts all classes). With no
    instant in the window, the latest diluted weighted-average share count whose period
    ends in the window stands in (see ``DILUTED_SHARES_TAGS``)."""
    by_end: dict[date, float] = {}
    for _, tag in SHARE_TAGS:
        for end, val in _instants(tags.get(tag, []), after=after, until=until).items():
            by_end[end] = max(val, by_end.get(end, val))
    if not by_end:
        for tag in DILUTED_SHARES_TAGS:
            for start, end, val in tags.get(tag, []):
                if start is None or not (after < end <= until):
                    continue
                days = (end - start).days
                is_quarter = _QUARTER_DAYS[0] <= days <= _QUARTER_DAYS[1]
                is_annual = _ANNUAL_DAYS[0] <= days <= _ANNUAL_DAYS[1]
                if is_quarter or (is_annual and end not in by_end):
                    by_end[end] = val
    if not by_end:
        return None
    end = max(by_end)
    return end, by_end[end]


def _instant_near(tags: TagMap, aliases: list[str], end: date | None) -> float | None:
    """First alias with an instant within ``_ANNUAL_TOLERANCE`` of ``end`` (closest date)."""
    if end is None:
        return None
    for tag in aliases:
        values = {e: v for start, e, v in tags.get(tag, []) if start is None}
        match = _nearest(values, end, _ANNUAL_TOLERANCE)
        if match is not None:
            return values[match]
    return None


def _debt_near(tags: TagMap, end: date | None) -> float | None:
    """Total debt at a fiscal-year end: combined tag, else noncurrent plus current portion,
    else the current portion alone.

    Unlike the as-of balance, a filer with no debt tags at all gets null here, not zero:
    the year-over-year leverage signal needs a reported figure.
    """
    combined = _instant_near(tags, DEBT_COMBINED_TAGS, end)
    if combined is not None:
        return combined
    noncurrent = _instant_near(tags, DEBT_NONCURRENT_TAGS, end)
    current = _instant_near(tags, DEBT_CURRENT_TAGS, end)
    if noncurrent is None:
        return current
    return noncurrent + (current or 0.0)


def _empty_row(cik: str, entity_name: str | None, as_of: date) -> dict:
    row = {column: None for column in FRAME_METRICS_SCHEMA}
    row.update({"cik": cik, "entity_name": entity_name, "as_of": as_of})
    return row


def _metrics_for_cik(cik: str, entity_name: str | None, tags: TagMap, *, as_of: date) -> dict:
    row = _empty_row(cik, entity_name, as_of)

    rev_q, rev_a = _pick_duration_alias(tags, REVENUE_TAGS, as_of=as_of)
    cost_q, cost_a = _pick_duration_alias(tags, COST_TAGS, as_of=as_of)
    gp_q, gp_a = _pick_duration_alias(tags, GROSS_PROFIT_TAGS, as_of=as_of)
    # Period by period: gross profit falls back to revenue minus cost of revenue, and
    # revenue falls back to gross profit plus cost (CrowdStrike files no revenue tag
    # from the standard list, only GrossProfit and CostOfGoodsAndServicesSold).
    for gp, rev, cost in ((gp_q, rev_q, cost_q), (gp_a, rev_a, cost_a)):
        for end in rev:
            if end not in gp and end in cost:
                gp[end] = rev[end] - cost[end]
        for end in gp:
            if end not in rev and end in cost:
                rev[end] = gp[end] + cost[end]
    oi_q, oi_a = _pick_duration_alias(tags, OPERATING_INCOME_TAGS, as_of=as_of)
    ni_q, ni_a = _pick_duration_alias(tags, NET_INCOME_TAGS, as_of=as_of)
    _, ocf_a = _pick_duration_alias(tags, OCF_TAGS, as_of=as_of)
    _, capex_a = _pick_duration_alias(tags, CAPEX_TAGS, as_of=as_of)
    _, sbc_a = _pick_duration_alias(tags, SBC_TAGS, as_of=as_of)
    _, rd_a = _pick_duration_alias(tags, RD_TAGS, as_of=as_of)
    _, da_a = _pick_duration_alias(tags, DA_TAGS, as_of=as_of)
    _, div_a = _pick_duration_alias(tags, DIVIDEND_TAGS, as_of=as_of)
    _, buy_a = _pick_duration_alias(tags, BUYBACK_TAGS, as_of=as_of)
    _, pretax_a = _pick_duration_alias(tags, PRETAX_TAGS, as_of=as_of)
    _, tax_a = _pick_duration_alias(tags, TAX_TAGS, as_of=as_of)
    _, interest_a = _pick_duration_alias(tags, INTEREST_TAGS, as_of=as_of)
    _, diluted_a = _pick_duration_alias(tags, DILUTED_SHARES_TAGS, as_of=as_of)

    # Anchors: the fiscal year is the latest annual revenue period, the latest period the
    # newest revenue quarter after it (net income stands in when revenue is not filed).
    anchor_a = rev_a or ni_a
    anchor_q = rev_q or ni_q
    fy_end = max(anchor_a) if anchor_a else None
    ttm_reasons: list[str] = [] if fy_end is not None else ["no fiscal year filed"]
    if fy_end is not None:
        later_quarters = [end for end in anchor_q if end > fy_end]
        latest_end = max(later_quarters) if later_quarters else fy_end
        latest_is_annual = latest_end == fy_end
        fy1_end = _nearest(anchor_a, fy_end - _YEAR, _YEAR_TOLERANCE)
        fy2_end = _nearest(anchor_a, fy_end - 2 * _YEAR, _YEAR_TOLERANCE)
        prior_latest = (
            None if latest_is_annual else _nearest(anchor_q, latest_end - _YEAR, _YEAR_TOLERANCE)
        )

        def ttm(name: str, quarters: dict[date, float], annuals: dict[date, float]) -> float | None:
            value, reason = _ttm_detail(quarters, annuals, fy_end=fy_end, latest_end=latest_end)
            if reason is not None:
                ttm_reasons.append(f"{name}: {reason}")
            return value

        def ttm_prior(quarters: dict[date, float], annuals: dict[date, float]) -> float | None:
            if fy1_end is None:
                return None
            if latest_is_annual:
                return _annual_near(annuals, fy1_end)
            if prior_latest is None:
                return None
            return _ttm(quarters, annuals, fy_end=fy1_end, latest_end=prior_latest)

        revenue_ttm = ttm("revenue", rev_q, rev_a)
        revenue_ttm_prior = ttm_prior(rev_q, rev_a)
        revenue_q = rev_q.get(latest_end)
        q_prior_end = _nearest(rev_q, latest_end - _YEAR, _YEAR_TOLERANCE)
        revenue_q_prior = None if q_prior_end is None else rev_q[q_prior_end]
        revenue_fy = _annual_near(rev_a, fy_end)
        revenue_fy_prior = _annual_near(rev_a, fy1_end)
        revenue_fy_2 = _annual_near(rev_a, fy2_end)
        gross_profit_ttm = ttm("gross_profit", gp_q, gp_a)
        gross_profit_fy = _annual_near(gp_a, fy_end)
        gross_profit_fy_prior = _annual_near(gp_a, fy1_end)
        operating_income_ttm = ttm("operating_income", oi_q, oi_a)
        net_income_ttm = ttm("net_income", ni_q, ni_a)

        ocf_fy = _annual_near(ocf_a, fy_end)
        capex_fy = _annual_near(capex_a, fy_end)
        fcf_fy = _difference(ocf_fy, capex_fy)
        fcf_fy_prior = _difference(_annual_near(ocf_a, fy1_end), _annual_near(capex_a, fy1_end))
        fcf_fy_2 = _difference(_annual_near(ocf_a, fy2_end), _annual_near(capex_a, fy2_end))
        fcf_history = [fcf_fy, fcf_fy_prior, fcf_fy_2]
        fcf_consistent = (
            None if any(v is None for v in fcf_history) else all(v > 0 for v in fcf_history)
        )
        sbc_fy = _annual_near(sbc_a, fy_end)
        rd_fy = _annual_near(rd_a, fy_end)
        da_fy = _annual_near(da_a, fy_end)
        operating_income_fy = _annual_near(oi_a, fy_end)
        ebitda_fy = (
            None if operating_income_fy is None or da_fy is None else operating_income_fy + da_fy
        )

        row.update(
            {
                "fiscal_year_end": fy_end,
                "latest_period_end": latest_end,
                "latest_is_annual": latest_is_annual,
                "revenue_ttm": revenue_ttm,
                "revenue_ttm_prior": revenue_ttm_prior,
                "revenue_ttm_yoy": _growth(revenue_ttm, revenue_ttm_prior),
                "revenue_q": revenue_q,
                "revenue_q_prior": revenue_q_prior,
                "revenue_q_yoy": _growth(revenue_q, revenue_q_prior),
                "revenue_fy": revenue_fy,
                "revenue_fy_prior": revenue_fy_prior,
                "revenue_fy_2": revenue_fy_2,
                "revenue_fy_yoy": _growth(revenue_fy, revenue_fy_prior),
                "revenue_cagr_2y": _cagr(revenue_fy, revenue_fy_2, 2),
                "gross_profit_ttm": gross_profit_ttm,
                "gross_margin_ttm": _ratio(gross_profit_ttm, revenue_ttm),
                "gross_profit_fy": gross_profit_fy,
                "gross_profit_fy_prior": gross_profit_fy_prior,
                "gross_profit_fy_yoy": _growth(gross_profit_fy, gross_profit_fy_prior),
                "gross_margin_fy": _ratio(gross_profit_fy, revenue_fy),
                "gross_margin_fy_prior": _ratio(gross_profit_fy_prior, revenue_fy_prior),
                "operating_income_ttm": operating_income_ttm,
                "operating_margin_ttm": _ratio(operating_income_ttm, revenue_ttm),
                "net_income_ttm": net_income_ttm,
                "net_margin_ttm": _ratio(net_income_ttm, revenue_ttm),
                "ocf_fy": ocf_fy,
                "capex_fy": capex_fy,
                "fcf_fy": fcf_fy,
                "fcf_margin_fy": _ratio(fcf_fy, revenue_fy),
                "fcf_fy_prior": fcf_fy_prior,
                "fcf_fy_2": fcf_fy_2,
                "fcf_consistent": fcf_consistent,
                "sbc_fy": sbc_fy,
                "sbc_pct_revenue_fy": _ratio(sbc_fy, revenue_fy),
                "rd_fy": rd_fy,
                "rd_pct_revenue_fy": _ratio(rd_fy, revenue_fy),
                "da_fy": da_fy,
                "ebitda_fy": ebitda_fy,
                "dividends_fy": _annual_near(div_a, fy_end),
                "buybacks_fy": _annual_near(buy_a, fy_end),
                "operating_income_fy": operating_income_fy,
                "net_income_fy": _annual_near(ni_a, fy_end),
                "net_income_fy_prior": _annual_near(ni_a, fy1_end),
                "ocf_fy_prior": _annual_near(ocf_a, fy1_end),
                "pretax_income_fy": _annual_near(pretax_a, fy_end),
                "income_tax_fy": _annual_near(tax_a, fy_end),
                "interest_expense_fy": _annual_near(interest_a, fy_end),
                "diluted_shares_fy": _annual_near(diluted_a, fy_end),
                "diluted_shares_fy_prior": _annual_near(diluted_a, fy1_end),
            }
        )
        for suffix, end in zip(_FYE_SUFFIXES, (fy_end, fy1_end, fy2_end)):
            for field, aliases in FYE_BALANCE_FIELDS.items():
                row[f"{field}_{suffix}"] = _instant_near(tags, aliases, end)
            row[f"total_debt_{suffix}"] = _debt_near(tags, end)

    # Balance sheet instants at the as_of date.
    after = as_of - _INSTANT_LOOKBACK
    cash = _latest_instant(tags, CASH_TAGS, after=after, until=as_of)
    st_inv = _latest_instant(tags, ST_INVESTMENT_TAGS, after=after, until=as_of, freshest=False)
    combined = _latest_instant(tags, DEBT_COMBINED_TAGS, after=after, until=as_of, freshest=False)
    noncurrent = _latest_instant(tags, DEBT_NONCURRENT_TAGS, after=after, until=as_of)
    current = _latest_instant(tags, DEBT_CURRENT_TAGS, after=after, until=as_of, freshest=False)
    if combined is not None:
        total_debt, debt_source, debt_date = combined[1], "combined", combined[0]
    elif noncurrent is not None:
        total_debt = noncurrent[1] + (current[1] if current is not None else 0.0)
        debt_source, debt_date = "components", noncurrent[0]
    elif current is not None:
        # Only a current portion is filed (a short-term borrower): that is the debt, not zero.
        total_debt, debt_source, debt_date = current[1], "current_only", current[0]
    else:
        total_debt, debt_source, debt_date = 0.0, "none_reported", None
    balance_dates = [d for d in (cash and cash[0], st_inv and st_inv[0], debt_date) if d]
    net_cash = None
    if cash is not None:
        net_cash = cash[1] + (st_inv[1] if st_inv is not None else 0.0) - total_debt
    row.update(
        {
            "cash": None if cash is None else cash[1],
            "st_investments": None if st_inv is None else st_inv[1],
            "total_debt": total_debt,
            "debt_source": debt_source,
            "net_cash": net_cash,
            "balance_date": max(balance_dates) if balance_dates else None,
        }
    )

    shares = _shares_at(tags, after=as_of - _SHARES_LOOKBACK, until=as_of + _SHARES_LOOKAHEAD)
    if shares is not None:
        shares_date, shares_value = shares
        prior = _shares_at(
            tags,
            after=shares_date - _YEAR - _DILUTION_TOLERANCE - timedelta(days=1),
            until=shares_date - _YEAR + _DILUTION_TOLERANCE,
        )
        implausible = shares_value > SHARES_CEILING
        row.update(
            {
                "shares": None if implausible else shares_value,
                "shares_date": shares_date,
                "shares_prior": None if prior is None else prior[1],
                "dilution_yoy": None if prior is None else _growth(shares_value, prior[1]),
                "shares_filed": shares_value,
                "shares_reason": SHARES_REASON_IMPLAUSIBLE if implausible else None,
            }
        )
    row["ttm_reason"] = "; ".join(ttm_reasons) if ttm_reasons else None
    return row


def _derive(grouped: dict[str, tuple[str | None, TagMap]], *, as_of: date) -> pl.DataFrame:
    records = [
        _metrics_for_cik(cik, entity_name, tags, as_of=as_of)
        for cik, (entity_name, tags) in sorted(grouped.items())
    ]
    if not records:
        return pl.DataFrame(schema=FRAME_METRICS_SCHEMA)
    return pl.DataFrame(records, schema=FRAME_METRICS_SCHEMA)


def derive_frame_metrics(obs: pl.DataFrame, *, as_of: date) -> pl.DataFrame:
    """One :data:`FRAME_METRICS_SCHEMA` row per CIK from a frames long frame (pure).

    Durations ending after ``as_of`` are ignored; balance-sheet instants come from the 140
    days ending at ``as_of``; shares outstanding come from the 200 days before to 75 days
    after it (cover pages are dated at filing), falling back to the diluted weighted
    average for issuers whose share facts are dimensioned by class. Fiscal-year-end
    balances (``_fye``, ``_fye1``, ``_fye2``) take the instant within 20 days of each fiscal
    year end. Every growth and margin figure carries a positive-base guard, so a null
    means "not determinable", never "zero". A share count above :data:`SHARES_CEILING`
    stays in ``shares_filed`` while ``shares`` is null and ``shares_reason`` says why;
    ``dilution_yoy`` still compares the two filed counts, which share their units.
    """
    return _derive(_group_observations(obs), as_of=as_of)


# ------------------------------------------------------------------ valuation context


def valuation_snapshots(
    obs: pl.DataFrame,
    closes_by_date: pl.DataFrame,
    universe: pl.DataFrame,
    snapshot_dates: list[date],
) -> pl.DataFrame:
    """Universe-wide valuation multiples at each snapshot date (:data:`SNAPSHOT_SCHEMA`).

    ``closes_by_date`` has [ticker, snapshot, close]. Multiples use the statements as
    they stood at the snapshot (same alignment as :func:`derive_frame_metrics`), so the
    series is comparable across dates. EV/Sales needs positive EV and revenue, P/E
    positive net income; both are null otherwise rather than negative. A market cap
    above :data:`MARKET_CAP_CEILING` is null, like a count above :data:`SHARES_CEILING`.
    """
    grouped = _group_observations(obs)
    members = universe.select("cik", "ticker", "theme", "sector")
    frames = []
    for snapshot in snapshot_dates:
        metrics = _derive(grouped, as_of=snapshot).select(
            "cik", "shares", "revenue_ttm", "net_income_ttm", "fcf_fy", "net_cash"
        )
        closes = (
            closes_by_date.filter(pl.col("snapshot") == snapshot)
            .select("ticker", pl.col("close").alias("price"))
            .unique(subset=["ticker"], keep="last")
        )
        frames.append(
            members.join(metrics, on="cik", how="inner")
            .join(closes, on="ticker", how="left")
            .with_columns(pl.lit(snapshot).cast(pl.Date).alias("snapshot"))
        )
    if not frames:
        return pl.DataFrame(schema=SNAPSHOT_SCHEMA)
    snaps = pl.concat(frames, how="vertical")
    market_cap = pl.col("price") * pl.col("shares")
    return (
        snaps.with_columns(
            pl.when(market_cap <= MARKET_CAP_CEILING).then(market_cap).alias("market_cap")
        )
        .with_columns((pl.col("market_cap") - pl.col("net_cash")).alias("ev"))
        .with_columns(
            pl.when((pl.col("ev") > 0) & (pl.col("revenue_ttm") > 0))
            .then(pl.col("ev") / pl.col("revenue_ttm"))
            .otherwise(None)
            .alias("ev_sales"),
            pl.when(pl.col("net_income_ttm") > 0)
            .then(pl.col("market_cap") / pl.col("net_income_ttm"))
            .otherwise(None)
            .alias("pe"),
            pl.when(pl.col("market_cap") > 0)
            .then(pl.col("fcf_fy") / pl.col("market_cap"))
            .otherwise(None)
            .alias("fcf_yield"),
        )
        .select(list(SNAPSHOT_SCHEMA))
        .cast(SNAPSHOT_SCHEMA)
        .sort(["snapshot", "ticker"])
    )


def summarize_valuation_history(snaps: pl.DataFrame, *, by: str | None = None) -> pl.DataFrame:
    """Dispersion of multiples per snapshot (optionally per ``by`` column, e.g. sector).

    Columns: snapshot, (by), n, ev_sales_median, ev_sales_cap_weighted (sum of EV over sum
    of revenue where both are known), ev_sales_p25, ev_sales_p75, share_ev_sales_gt_10
    (share of names with a known EV/Sales above 10x), pe_median_positive, share_pe_gt_40
    (share of positive-earnings names above 40x), fcf_yield_median.
    """
    keys = ["snapshot"] + ([by] if by else [])
    weighted_rows = (pl.col("ev").is_not_null()) & (pl.col("revenue_ttm") > 0)
    return (
        snaps.group_by(keys, maintain_order=True)
        .agg(
            pl.len().alias("n"),
            pl.col("ev_sales").median().alias("ev_sales_median"),
            (
                pl.col("ev").filter(weighted_rows).sum()
                / pl.col("revenue_ttm").filter(weighted_rows).sum()
            ).alias("ev_sales_cap_weighted"),
            pl.col("ev_sales").quantile(0.25).alias("ev_sales_p25"),
            pl.col("ev_sales").quantile(0.75).alias("ev_sales_p75"),
            (pl.col("ev_sales") > 10).mean().alias("share_ev_sales_gt_10"),
            pl.col("pe").median().alias("pe_median_positive"),
            (pl.col("pe") > 40).mean().alias("share_pe_gt_40"),
            pl.col("fcf_yield").median().alias("fcf_yield_median"),
        )
        .sort(keys)
    )
