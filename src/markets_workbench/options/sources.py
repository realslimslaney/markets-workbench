"""Fetch a chain from a named source, and the Treasury curve that prices it (network).

The two network inputs of the Options page, so the rest of :mod:`markets_workbench.options`
stays pure and testable offline. With demo mode on (``MW_DEMO=1``) both come from
:mod:`markets_workbench.demo` instead, whatever source is asked for.
"""

from __future__ import annotations

import logging

from markets_workbench import settings
from markets_workbench.fixed_income import curve
from markets_workbench.options import opra, schwab, yahoo
from markets_workbench.options.snapshot import SOURCES, ChainSnapshot

logger = logging.getLogger(__name__)


def get_chain(ticker: str, source: str = "yfinance") -> ChainSnapshot:
    """Fetch ``ticker``'s chain from ``source`` (a key of :data:`SOURCES`)."""
    if source == "demo" or settings.demo_enabled():
        from markets_workbench import demo

        return demo.option_chain(ticker)
    if source == "yfinance":
        return yahoo.chain(ticker)
    if source == "schwab":
        return schwab.chain(ticker)
    if source == "opra":
        return opra.chain(ticker)
    raise ValueError(f"unknown options source {source!r}; expected one of {tuple(SOURCES)}")


def treasury_spots() -> curve.SpotCurve | None:
    """Treasury spot curve bootstrapped from FRED par yields; None without FRED or when
    the yields cannot be bootstrapped, so callers fall back to the flat rate.

    FRED's in-process memo never expires, so it is dropped first: a long-running page then
    rereads the 24-hour disk cache instead of keeping the curve it first loaded."""
    if settings.demo_enabled():
        from markets_workbench import demo

        return demo.treasury_spots()
    from markets_workbench import fred

    fred.forget_fred_series(list(curve.TREASURY_SERIES))
    par = curve.fetch_treasury_curve()
    if par is None:
        return None
    try:
        return curve.bootstrap_spots(par)
    except ValueError as exc:
        logger.warning("Treasury curve from %s not usable: %s", par.as_of, exc)
        return None
