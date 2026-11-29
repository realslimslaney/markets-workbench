"""Synthetic bond inputs and issuer rows for tests and offline demos; never live data."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import polars as pl

from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income.curve import OAS_SCHEMA

SETTLEMENT = date(2026, 11, 15)


def raw_config() -> dict:
    """A synthetic 6% note of issuer ABC maturing 2031-11-15, as the tables a bond file
    parses to: terms, a quote, a flat 6% par curve, a view and a source for each input."""
    return {
        "bond": {
            "issuer_ticker": "ABC",
            "issuer_name": "Synthetic issuer",
            "description": "Synthetic 6% note",
            "coupon_rate": 0.06,
            "maturity": date(2031, 11, 15),
            "rating_sp": "BBB",
        },
        "market": {
            "settlement": SETTLEMENT,
            "clean_price": 91.88910422064497,
            "price_source": "Synthetic test quote",
        },
        "curve": {
            "as_of": SETTLEMENT,
            "par_yields": {"0.5": 0.06, "1": 0.06, "10": 0.06, "30": 0.06},
        },
        "view": {
            "direction": "for",
            "thesis": "Exact owner text.\nSecond line.",
            "risks": "Synthetic risk.",
        },
        "sources": {
            "bond.coupon_rate": "Synthetic coupon",
            "bond.maturity": "Synthetic maturity",
            "market.clean_price": "Synthetic quote",
            "bond.ratings": "Synthetic rating",
            "curve.par_yields": "Synthetic curve",
        },
    }


def config(**kwargs: Any) -> bc.BondConfig:
    """:func:`raw_config` parsed with the shipped defaults, named ABC_2031; each keyword
    replaces one whole top-level table, as in ``config(market={...})``."""
    raw = raw_config()
    raw.update(kwargs)
    return bc.config_from_dict(raw, defaults=bc.load_defaults(bc.default_path()), name="ABC_2031")


def scores() -> pl.DataFrame:
    """Screen rows for the issuer ABC and its peers: three passing Technology peers, one that
    fails the filters and one in another sector."""
    rows = []
    for ticker, coverage, fcf_ratio, sector, passes in (
        ("ABC", 10, 0.2, "Technology", True),
        ("P1", 5, 0.1, "Technology", True),
        ("P2", 8, 0.25, "Technology", True),
        ("P3", 12, 0.4, "Technology", True),
        ("FAIL", 30, 0.9, "Technology", False),
        ("OTHER", 30, 0.9, "Healthcare", True),
    ):
        rows.append(
            {
                "ticker": ticker,
                "company_name": ticker,
                "sector": sector,
                "theme": "corporate",
                "as_of": str(SETTLEMENT),
                "passes_filters": passes,
                "ebitda_fy": coverage * 10.0,
                "interest_expense_fy": 10.0,
                "operating_income_fy": 80.0,
                "fcf_fy": fcf_ratio * 300,
                "fcf_fy_prior": 50.0,
                "total_debt_fye": 300.0,
                "total_debt_fye1": 330.0,
                "equity_fye": 700.0,
                "net_debt_to_ebitda": 2.5,
                "altman_z2": 4.0,
                "f_leverage_falling": 1,
                "total_debt": 300.0,
                "cash": 50.0,
                "cash_fye": 50.0,
            }
        )
    return pl.DataFrame(rows)


def history() -> pl.DataFrame:
    """OAS index history for the A, BBB and BB buckets: 100 days before settlement, on
    settlement, and one day after, which an analysis as of settlement must ignore."""
    return pl.DataFrame(
        [
            {
                "date": SETTLEMENT - timedelta(days=delta),
                "bucket": bucket,
                "oas_bp": value,
                "source": "fred_restricted",
            }
            for bucket, latest in (("A", 80), ("BBB", 116), ("BB", 200))
            for delta, value in ((100, latest + 30), (0, latest), (-1, latest + 500))
        ],
        schema=OAS_SCHEMA,
    )
