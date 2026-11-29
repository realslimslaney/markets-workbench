"""Optional issuer credit context, using synthetic-testable screen inputs.

Standard credit ratios: leverage, interest coverage and cash
flow to debt. Ratios use safe_ratio, null on non-positive denominators. Passing
sector/lens peers and linear quartiles use one convention; ties count half in
percentiles. Rating grids are editable indicators, not agency rating estimates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date

import polars as pl

from markets_workbench.calculations import safe_ratio
from markets_workbench.fixed_income.curve import BUCKETS
from markets_workbench.equity.peer_groups import members as _members


@dataclass(frozen=True)
class CreditFactor:
    """Display unit and favorable direction of an issuer metric."""

    key: str
    label: str
    unit: str
    higher_is_better: bool


CREDIT_FACTORS = (
    CreditFactor("net_debt_to_ebitda", "Net debt / EBITDA", "x", False),
    CreditFactor("interest_coverage", "EBITDA / interest", "x", True),
    CreditFactor("ebit_coverage", "EBIT / interest", "x", True),
    CreditFactor("fcf_to_debt", "FCF / total debt", "pct", True),
    CreditFactor("debt_to_capital", "Debt / capital", "pct", False),
    CreditFactor("altman_z2", "Altman Z''", "num", True),
)
TREND_COLUMNS = ("debt_change_1y", "fcf_to_debt_prior", "f_leverage_falling")
_INPUTS = (
    "net_debt_to_ebitda",
    "ebitda_fy",
    "interest_expense_fy",
    "operating_income_fy",
    "fcf_fy",
    "fcf_fy_prior",
    "total_debt_fye",
    "total_debt_fye1",
    "cash_fye",
    "equity_fye",
    "altman_z2",
    "f_leverage_falling",
    "total_debt",
    "cash",
)
_IDS = ("ticker", "company_name", "sector", "theme", "as_of")


def credit_frame(scores: pl.DataFrame) -> pl.DataFrame:
    """Issuer metrics and trends, coercing absent or non-finite inputs to null."""
    frame = (
        scores.with_columns(
            *[pl.lit(None, dtype=pl.Float64).alias(c) for c in _INPUTS if c not in scores.columns],
            *[pl.lit(None, dtype=pl.String).alias(c) for c in _IDS if c not in scores.columns],
            *([] if "passes_filters" in scores.columns else [pl.lit(False).alias("passes_filters")]),
        )
        .with_columns(
            *[pl.col(c).cast(pl.Float64, strict=False) for c in _INPUTS],
            *[pl.col(c).cast(pl.String, strict=False) for c in _IDS],
            pl.col("passes_filters").cast(pl.String).str.to_lowercase().is_in(["true", "1"]),
        )
        .with_columns(
            *[
                pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
                for c in _INPUTS
            ],
            pl.col("ticker").str.to_uppercase(),
        )
    )
    frame = frame.with_columns(
        safe_ratio(pl.col("total_debt_fye") - pl.col("cash_fye"), pl.col("ebitda_fy")).alias(
            "net_debt_to_ebitda"
        ),
        safe_ratio(pl.col("ebitda_fy"), pl.col("interest_expense_fy")).alias("interest_coverage"),
        safe_ratio(pl.col("operating_income_fy"), pl.col("interest_expense_fy")).alias(
            "ebit_coverage"
        ),
        safe_ratio(pl.col("fcf_fy"), pl.col("total_debt_fye")).alias("fcf_to_debt"),
        safe_ratio(pl.col("total_debt_fye"), pl.col("total_debt_fye") + pl.col("equity_fye")).alias(
            "debt_to_capital"
        ),
        (safe_ratio(pl.col("total_debt_fye"), pl.col("total_debt_fye1")) - 1).alias("debt_change_1y"),
        safe_ratio(pl.col("fcf_fy_prior"), pl.col("total_debt_fye1")).alias("fcf_to_debt_prior"),
        pl.lit("edgar").alias("source"),
    )
    numeric = (*_INPUTS, *(f.key for f in CREDIT_FACTORS), *TREND_COLUMNS)
    return frame.with_columns(
        *[
            pl.when(pl.col(c).is_finite()).then(pl.col(c)).otherwise(None).alias(c)
            for c in dict.fromkeys(numeric)
        ]
    )


def available_as_of(scores: pl.DataFrame, as_of: date) -> pl.DataFrame:
    """Exclude future-dated issuer and peer rows; undated rows retain explicit unknown dates."""
    if "as_of" not in scores.columns:
        return scores
    observed = pl.col("as_of").cast(pl.String).str.to_date("%Y-%m-%d", strict=False)
    return scores.filter(observed.is_null() | (observed <= as_of))


def credit_comparison(scores: pl.DataFrame, ticker: str, *, stat: str = "median") -> pl.DataFrame:
    """Company versus passing sector/lens peers, excluding itself, with finite-value counts."""
    if stat not in ("median", "mean"):
        raise ValueError("credit comparison stat must be median or mean")
    frame = credit_frame(scores)
    own = frame.filter(pl.col("ticker") == ticker.upper())
    if own.is_empty():
        raise ValueError(f"{ticker} is not in the screen scores")
    company = own.row(0, named=True)
    peers = _members(frame, company["sector"], company["theme"]).filter(
        pl.col("ticker") != company["ticker"]
    )
    rows = []
    for factor in CREDIT_FACTORS:
        values = peers[factor.key].drop_nulls()
        value, count = company[factor.key], len(values)
        reference = (values.median() if stat == "median" else values.mean()) if count else None
        percentile = (
            100 * ((values < value).sum() + 0.5 * (values == value).sum()) / count
            if count and value is not None
            else None
        )
        rows.append(
            {
                "factor": factor.key,
                "label": factor.label,
                "unit": factor.unit,
                "higher_is_better": factor.higher_is_better,
                "company": value,
                "peer_q1": values.quantile(0.25, interpolation="linear") if count else None,
                "peer_median": values.median() if count else None,
                "peer_q3": values.quantile(0.75, interpolation="linear") if count else None,
                "peer_mean": values.mean() if count else None,
                "reference": stat,
                "gap": value - reference if value is not None and reference is not None else None,
                "percentile": percentile,
                "percentile_favorable": percentile
                if factor.higher_is_better or percentile is None
                else 100 - percentile,
                "peer_count": count,
                "source": "edgar",
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "factor": pl.String,
            "label": pl.String,
            "unit": pl.String,
            "higher_is_better": pl.Boolean,
            **{c: pl.Float64 for c in ("company", "peer_q1", "peer_median", "peer_q3", "peer_mean")},
            "reference": pl.String,
            "gap": pl.Float64,
            "percentile": pl.Float64,
            "percentile_favorable": pl.Float64,
            "peer_count": pl.Int64,
            "source": pl.String,
        },
    )


@dataclass(frozen=True)
class IssuerCredit:
    """Available issuer metrics and their optional peer context."""

    ticker: str
    name: str
    sector: str | None
    lens: str | None
    passes_filters: bool | None
    as_of: str | None
    metrics: dict[str, float | None]
    comparison: pl.DataFrame


def issuer_view(scores: pl.DataFrame, ticker: str) -> IssuerCredit:
    """Issuer context for a present ticker; callers handle an absent optional issuer."""
    comparison = credit_comparison(scores, ticker)
    row = credit_frame(scores).filter(pl.col("ticker") == ticker.upper()).row(0, named=True)
    keys = dict.fromkeys((*_INPUTS, *(f.key for f in CREDIT_FACTORS), *TREND_COLUMNS))
    return IssuerCredit(
        row["ticker"],
        row["company_name"] or row["ticker"],
        row["sector"],
        row["theme"],
        row["passes_filters"],
        row["as_of"],
        {k: row[k] for k in keys},
        comparison,
    )


def implied_bucket_from_leverage(
    leverage: float | None, leverage_max: Mapping[str, float]
) -> str | None:
    """First indicative bucket whose leverage ceiling contains a finite ratio."""
    if leverage is None or not math.isfinite(leverage):
        return None
    return next((b for b in BUCKETS if leverage <= leverage_max[b]), BUCKETS[-1])


def implied_bucket_from_coverage(
    coverage: float | None, coverage_min: Mapping[str, float]
) -> str | None:
    """First indicative bucket whose coverage floor is met by a finite ratio."""
    if coverage is None or not math.isfinite(coverage):
        return None
    return next((b for b in BUCKETS if coverage >= coverage_min[b]), BUCKETS[-1])


def implied_bucket_from_spread(
    spread_bp: float, oas_by_bucket: Mapping[str, float | None]
) -> str | None:
    """Nearest available rating-index OAS, breaking ties toward the better bucket."""
    if not math.isfinite(spread_bp):
        return None
    available = [
        b for b in BUCKETS if oas_by_bucket.get(b) is not None and math.isfinite(oas_by_bucket[b])
    ]
    return min(available, key=lambda b: abs(oas_by_bucket[b] - spread_bp)) if available else None


def rating_consistency(
    *,
    bucket: str,
    g_spread_bp: float,
    oas_by_bucket: Mapping[str, float | None],
    leverage: float | None,
    coverage: float | None,
    tolerance_bp: float,
    leverage_max: Mapping[str, float],
    coverage_min: Mapping[str, float],
) -> pl.DataFrame:
    """Three indicative checks, leaving missing inputs unavailable rather than inconsistent."""
    rows = []
    target = oas_by_bucket.get(bucket)
    implied = implied_bucket_from_spread(g_spread_bp, oas_by_bucket)
    gap = g_spread_bp - target if target is not None else None
    reading = (
        "n/a"
        if gap is None
        else (
            "in line"
            if abs(gap) <= tolerance_bp
            else f"{'wide' if gap > 0 else 'tight'} by {abs(gap):.0f} bp (market prices it nearer {implied})"
        )
    )
    rows.append(
        (
            "spread_vs_bucket",
            g_spread_bp,
            target,
            implied,
            abs(gap) <= tolerance_bp if gap is not None else None,
            reading,
            "fred_restricted",
        )
    )
    for key, value, grid, classify in (
        ("leverage_vs_bucket", leverage, leverage_max, implied_bucket_from_leverage),
        ("coverage_vs_bucket", coverage, coverage_min, implied_bucket_from_coverage),
    ):
        implied = classify(value, grid)
        rows.append(
            (
                key,
                value,
                grid[bucket],
                implied,
                implied == bucket if implied else None,
                "n/a"
                if implied is None
                else "consistent"
                if implied == bucket
                else f"metrics read as {implied}",
                "edgar",
            )
        )
    return pl.DataFrame(
        rows,
        schema={
            "check": pl.String,
            "value": pl.Float64,
            "bucket_value": pl.Float64,
            "implied_bucket": pl.String,
            "consistent": pl.Boolean,
            "reading": pl.String,
            "source": pl.String,
        },
        orient="row",
    )
