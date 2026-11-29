"""Data provenance: which sources may appear in anything you share (pure).

Every metric frame that may leave your machine carries a ``source`` column. Public-domain
and synthetic data may be shared; quotes from Yahoo Finance, Databento, Schwab and OPRA are
licensed to you for your own analysis, and republishing them breaks their terms. Call
:func:`assert_publishable` before a frame goes into a shared report or a published page;
the documentation gallery runs on synthetic data and calls it on every labeled frame it
draws (:mod:`markets_workbench.gallery`).
"""

from __future__ import annotations

import polars as pl

#: Sources whose data may be shared.
PUBLISHABLE_SOURCES: frozenset[str] = frozenset(
    {
        "edgar",  # SEC filings: public domain
        "fred",  # only series without third-party copyright; see RESTRICTED_SOURCES
        "user",  # your own estimates and commentary
        "demo",  # the synthetic data bundled with the package
    }
)

#: Known sources that must not be republished, with the reason shown in the error.
RESTRICTED_SOURCES: dict[str, str] = {
    "yfinance": "Yahoo Finance terms of service",
    "databento": "Databento license: redistribution depends on your plan",
    "fred_restricted": "FRED series with third-party copyright (e.g. ICE, S&P)",
    "schwab": "Schwab Trader API terms: personal, non-commercial use",
    "opra": "OPRA options data: redistribution needs an OPRA agreement",
}


class ProvenanceError(ValueError):
    """Raised when a frame bound for sharing carries a non-publishable source."""


def publishable_mask(source: str = "source") -> pl.Expr:
    """True where the row's source is in :data:`PUBLISHABLE_SOURCES` (null is False)."""
    return pl.col(source).is_in(sorted(PUBLISHABLE_SOURCES)).fill_null(False)


def assert_publishable(df: pl.DataFrame, *, source: str = "source", what: str = "frame") -> None:
    """Raise :class:`ProvenanceError` unless every row has a publishable ``source``.

    A missing ``source`` column fails too: unlabeled data is not presumed public.
    """
    if source not in df.columns:
        raise ProvenanceError(f"{what} has no '{source}' column; label its provenance")
    bad = df.filter(~publishable_mask(source)).get_column(source).unique().to_list()
    if bad:
        reasons = [
            f"{s} ({RESTRICTED_SOURCES[s]})" if s in RESTRICTED_SOURCES else str(s) for s in bad
        ]
        raise ProvenanceError(
            f"{what} contains non-publishable sources: {', '.join(sorted(reasons))}"
        )


def filter_publishable(df: pl.DataFrame, *, source: str = "source") -> pl.DataFrame:
    """Rows with a publishable source only (for building a shareable view of a mixed frame)."""
    return df.filter(publishable_mask(source))
