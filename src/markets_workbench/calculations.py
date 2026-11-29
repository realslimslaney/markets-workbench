"""Functions for financial calculations and metrics."""

import polars as pl


def percent_return(start: pl.Expr, end: pl.Expr, alias: str = "total_return") -> pl.Expr:
    """
    Calculate percentage return as a Polars expression.

    Computes: (end / start) - 1

    Args:
        start: Polars expression for starting value
        end: Polars expression for ending value
        alias: Name for the output column (default: "total_return")

    Returns:
        Polars expression for percentage return

    Example:
        >>> df = pl.DataFrame({"start_price": [100, 50], "end_price": [120, 45]})
        >>> df.with_columns(percent_return(pl.col("start_price"), pl.col("end_price")))
        shape: (2, 3)
        ┌─────────────┬───────────┬──────────────┐
        │ start_price ┆ end_price ┆ total_return │
        │ ---         ┆ ---       ┆ ---          │
        │ i64         ┆ i64       ┆ f64          │
        ╞═════════════╪═══════════╪══════════════╡
        │ 100         ┆ 120       ┆ 0.2          │
        │ 50          ┆ 45        ┆ -0.1         │
        └─────────────┴───────────┴──────────────┘
    """
    return end.truediv(start).sub(pl.lit(1.0)).alias(alias)


def safe_ratio(numerator: pl.Expr, denominator: pl.Expr) -> pl.Expr:
    """numerator / denominator, null unless the denominator is strictly positive.

    A ratio over a zero or negative base (negative equity, a pretax loss) is not
    meaningful, so it comes back null rather than as a misleading number.
    """
    return pl.when(denominator > 0).then(numerator / denominator).otherwise(None)


def weighted_mean(value: pl.Expr, weight: pl.Expr) -> pl.Expr:
    """Weighted average of ``value`` as an aggregation: sum(value x weight) / sum(weight).

    Only rows where both the value and the weight are present count, in the numerator
    and in the denominator alike, so a bond without a duration neither pulls the average
    toward zero nor inflates the base. Null when that weight sum is zero (no rows with
    both, or weights that cancel). Use it inside ``select`` or ``group_by().agg``, for
    example the market-value-weighted duration of a portfolio:
    ``weighted_mean(pl.col("effective_duration"), pl.col("market_value"))``.
    """
    both = value.is_not_null() & weight.is_not_null()
    total = pl.when(both).then(weight).otherwise(None).sum()
    product = pl.when(both).then(value * weight).otherwise(None).sum()
    return pl.when(total != 0).then(product / total).otherwise(None)


def weighted_share(mask: pl.Expr, weight: pl.Expr) -> pl.Expr:
    """Share of the total weight on rows where ``mask`` is true, as an aggregation.

    The denominator is every row with a weight; a null mask counts as false (the row
    stays in the base but adds nothing to the numerator), so unknown flags lower the
    share instead of silently shrinking the base. Null when the total weight is zero.
    For example the share of market value issued privately:
    ``weighted_share(pl.col("issuance_type") == "private", pl.col("market_value"))``.
    """
    total = weight.sum()
    hit = pl.when(mask.fill_null(False)).then(weight).otherwise(0.0).sum()
    return pl.when(total != 0).then(hit / total).otherwise(None)


def average_balance(current: pl.Expr, prior: pl.Expr, *, ending_fallback: bool = False) -> pl.Expr:
    """Average of the opening and closing balance; null when either is missing.

    Flow-over-stock ratios (turnover, ROE) should divide a year's flow by the balance
    held across that year. By default a missing prior balance yields null rather than
    silently falling back to the ending balance.

    With ``ending_fallback`` the two are averaged only when both are positive, and the
    ending (``current``) balance is used otherwise. A balance that crosses zero between
    year ends (equity turning from negative to positive) would put a near-zero average
    under ROE; a missing prior balance gives the ending one. A non-positive ending
    balance passes through, so :func:`safe_ratio` nulls the ratio on it.
    """
    average = (current + prior) / 2
    if not ending_fallback:
        return average
    return pl.when((current > 0) & (prior > 0)).then(average).otherwise(current)


def asset_turnover(revenue: pl.Expr, assets: pl.Expr, alias: str = "asset_turnover") -> pl.Expr:
    """
    Total asset turnover: revenue / total assets.

    Pass average total assets (see :func:`average_balance`), the standard denominator;
    ending assets also work if that is the convention in use. Null when assets are not
    positive.

    Args:
        revenue: Polars expression for revenue over the period
        assets: Polars expression for (average) total assets
        alias: Name for the output column (default: "asset_turnover")

    Returns:
        Polars expression for asset turnover, in times

    Example:
        >>> df = pl.DataFrame({"revenue": [580.0], "assets": [1000.0], "assets_prior": [900.0]})
        >>> avg = average_balance(pl.col("assets"), pl.col("assets_prior"))
        >>> df.select(asset_turnover(pl.col("revenue"), avg)).item()  # 580 / 950
        0.6105263157894737
    """
    return safe_ratio(revenue, assets).alias(alias)


def equity_multiplier(assets: pl.Expr, equity: pl.Expr, alias: str = "equity_multiplier") -> pl.Expr:
    """
    Equity multiplier: total assets / shareholders' equity, the DuPont leverage term.

    Pass average balances for both (see :func:`average_balance`). A multiplier of 2.0
    means half the assets are funded by liabilities. Null when equity is not positive.

    Args:
        assets: Polars expression for (average) total assets
        equity: Polars expression for (average) shareholders' equity
        alias: Name for the output column (default: "equity_multiplier")

    Returns:
        Polars expression for the equity multiplier, in times
    """
    return safe_ratio(assets, equity).alias(alias)


def dupont_three_step(
    *,
    net_income: pl.Expr,
    revenue: pl.Expr,
    assets: pl.Expr,
    equity: pl.Expr,
    suffix: str = "",
) -> list[pl.Expr]:
    """
    Three-step DuPont: ROE = net margin x asset turnover x equity multiplier.

    Columns: ``net_margin`` (net income / revenue), ``asset_turnover``,
    ``equity_multiplier`` and ``roe`` (net income / equity), each with ``suffix``
    appended. Pass average balances for ``assets`` and ``equity``. The three factors
    multiply back to ROE by construction whenever all are non-null.

    Args:
        net_income: Net income to the equity holders being measured (usually to common)
        revenue: Revenue over the same period
        assets: (Average) total assets
        equity: (Average) shareholders' equity matching ``net_income``
        suffix: Appended to every output name (e.g. "_fy")

    Returns:
        List of aliased expressions for ``df.with_columns(*...)``
    """
    return [
        safe_ratio(net_income, revenue).alias(f"net_margin{suffix}"),
        asset_turnover(revenue, assets, alias=f"asset_turnover{suffix}"),
        equity_multiplier(assets, equity, alias=f"equity_multiplier{suffix}"),
        safe_ratio(net_income, equity).alias(f"roe{suffix}"),
    ]


def dupont_five_step(
    *,
    net_income: pl.Expr,
    pretax_income: pl.Expr,
    ebit: pl.Expr,
    revenue: pl.Expr,
    assets: pl.Expr,
    equity: pl.Expr,
    suffix: str = "",
) -> list[pl.Expr]:
    """
    Five-step (extended) DuPont: ROE = tax burden x interest burden x EBIT margin x
    asset turnover x equity multiplier.

    Columns, each with ``suffix`` appended:

    - ``tax_burden`` = net income / pretax income (share of pretax profit kept)
    - ``interest_burden`` = pretax income / EBIT (share of operating profit left after
      financing). EBIT is commonly approximated by operating income, so this exceeds 1
      when non-operating income outweighs interest expense, as at cash-rich retailers.
    - ``ebit_margin`` = EBIT / revenue
    - ``net_margin`` = net income / revenue, the product of the first three, linking to
      :func:`dupont_three_step`
    - ``asset_turnover``, ``equity_multiplier`` and ``roe`` as in the three-step

    The five factors multiply back to ROE by construction. A burden ratio is null when
    its denominator (pretax income or EBIT) is not positive; ROE is still reported.
    When ``net_income`` excludes noncontrolling interests but ``pretax_income`` does not,
    the NCI share sits in the tax burden and the identity still holds.

    Args:
        net_income: Net income to the equity holders being measured (usually to common)
        pretax_income: Income before income taxes
        ebit: Earnings before interest and taxes (or operating income)
        revenue: Revenue over the same period
        assets: (Average) total assets
        equity: (Average) shareholders' equity matching ``net_income``
        suffix: Appended to every output name (e.g. "_fy")

    Returns:
        List of aliased expressions for ``df.with_columns(*...)``
    """
    return [
        safe_ratio(net_income, pretax_income).alias(f"tax_burden{suffix}"),
        safe_ratio(pretax_income, ebit).alias(f"interest_burden{suffix}"),
        safe_ratio(ebit, revenue).alias(f"ebit_margin{suffix}"),
        *dupont_three_step(
            net_income=net_income, revenue=revenue, assets=assets, equity=equity, suffix=suffix
        ),
    ]


def calculate_peg_ratio(pe_ratio: float | None, earnings_growth: float | None) -> float | None:
    """
    Calculate PEG ratio from P/E ratio and earnings growth.

    PEG Ratio = P/E / Earnings Growth %

    A PEG ratio of 1.0 means the P/E ratio equals the earnings growth rate.
    - PEG < 1.0: Stock may be undervalued relative to growth
    - PEG = 1.0: Fairly valued
    - PEG > 1.0: May be overvalued relative to growth

    Args:
        pe_ratio: Trailing P/E ratio
        earnings_growth: Earnings growth rate as decimal (e.g., 0.15 = 15% growth)

    Returns:
        PEG ratio as float, or None if inputs are invalid

    Example:
        >>> peg = calculate_peg_ratio(30.0, 0.15)  # P/E 30, 15% growth
        >>> print(f"PEG: {peg:.2f}")  # PEG = 30 / 15 = 2.0 (somewhat overvalued)
        PEG: 2.00
    """
    if pe_ratio is None or earnings_growth is None:
        return None

    if earnings_growth <= 0:
        return None  # Can't calculate PEG with negative/zero growth

    try:
        # Convert earnings growth from decimal to percentage
        # e.g., 0.15 becomes 15, so PEG = 30 / 15 = 2.0
        peg = pe_ratio / (earnings_growth * 100)

        # Sanity check - PEG > 10 is unrealistic
        if peg < 0 or peg > 10:
            return None

        return peg
    except (ValueError, TypeError, ZeroDivisionError):
        return None


def calculate_pe_score(pe_ratio: float | None, sector_median: float) -> float:
    """
    Score P/E ratio relative to sector median.

    Lower P/E ratios (relative to sector) get higher scores.
    Score is normalized to 0-100 scale.

    Args:
        pe_ratio: The stock's P/E ratio (None if not available)
        sector_median: Median P/E for the sector

    Returns:
        Float score from 0-100. Returns 0 if pe_ratio is None.
        Higher score = better (lower relative P/E)

    Example:
        >>> score = calculate_pe_score(15.0, 25.0)  # P/E below median
        >>> print(f"Score: {score:.1f}")  # Should be > 50
        Score: 83.3
    """
    if pe_ratio is None or sector_median is None or sector_median <= 0:
        return 0.0

    # Calculate ratio: lower P/E relative to median = higher score
    # If P/E is below median, score > 50
    # If P/E is above median, score < 50
    ratio = sector_median / pe_ratio

    # Scale to 0-100 range
    # Ratio of 1.0 (at median) = 50 points
    # Ratio of 2.0 (half the median P/E) = 100 points
    # Ratio of 0.5 (double the median P/E) = 25 points
    score = 50 * ratio

    # Cap at 0-100 range
    return max(0.0, min(100.0, score))
