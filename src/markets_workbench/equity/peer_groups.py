"""Lens names, peer-group columns and the peer filter shared across the workbench.

A screen frame groups companies by sector and lens (the ``theme`` column). The valuation
files, the credit view of a bond issuer and the DuPont comparison all name a lens and pick
a company's peers the same way, so the names and the filter live here. The module needs
only Polars: it imports nothing from the screen, the insurer statements or SEC EDGAR, and
:mod:`markets_workbench.equity.insurance`, :mod:`markets_workbench.equity.selection` and
:mod:`markets_workbench.equity.dupont` re-export what they used to define.
"""

from __future__ import annotations

import polars as pl

#: The corporate lens: free cash flow to the firm, EBIT margins and sales-to-capital.
LENS_CORPORATE = "corporate"
#: Life and annuity insurers: book value, return on equity and spread income.
LENS_LIFE = "insurance_life"
#: Managed-care insurers: premiums, medical loss ratio and statutory capital.
LENS_HEALTH = "insurance_health"
#: Every lens a company can carry.
LENSES: tuple[str, ...] = (LENS_CORPORATE, LENS_LIFE, LENS_HEALTH)

#: Columns that define a peer group in a screen frame: sector, then lens (``theme``).
PEER_GROUP: list[str] = ["sector", "theme"]
#: The sector column and the lens column of :data:`PEER_GROUP`.
SECTOR_COLUMN, LENS_COLUMN = PEER_GROUP


def members(frame: pl.DataFrame, sector: str | None, lens: str | None) -> pl.DataFrame:
    """Rows of ``frame`` that pass the filters in ``sector`` x ``lens`` (none for a null).

    Example:
        >>> frame = pl.DataFrame(
        ...     {"ticker": ["A", "B"], "sector": ["Energy"] * 2, "theme": ["corporate"] * 2,
        ...      "passes_filters": [True, None]}
        ... )
        >>> members(frame, "Energy", "corporate")["ticker"].to_list()
        ['A']
    """
    if sector is None or lens is None:
        return frame.clear()
    return frame.filter(
        pl.col("passes_filters").fill_null(False)
        & (pl.col(SECTOR_COLUMN) == sector)
        & (pl.col(LENS_COLUMN) == lens)
    )
