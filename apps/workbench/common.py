"""Shared loaders and formatters for the workbench pages.

Every page reads your workspace (:func:`markets_workbench.settings.workspace_dir`): the
valuation, reverse-DCF, segment and bond files, ``options.toml`` and ``screen.csv``, the one
row per company that the Start page writes. :func:`option_chain` fetches an option chain for
the Options page, :func:`treasury_spots` is its risk-free curve from FRED, and
:func:`option_record` saves each fetch to the snapshot history once. In demo mode every one
of these reads the synthetic data of :mod:`markets_workbench.demo`.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl
import streamlit as st

from markets_workbench import settings
from markets_workbench.chart_theme import money  # noqa: F401  (re-exported)
from markets_workbench.equity.peer_groups import LENS_CORPORATE, LENS_HEALTH, LENS_LIFE
from markets_workbench.fixed_income import bond_config
from markets_workbench.fixed_income import data_inputs as bond_data
from markets_workbench.fixed_income.curve import ParCurve, SpotCurve
from markets_workbench.options import history as options_history
from markets_workbench.options import live as options_live
from markets_workbench.options import sources as option_sources
from markets_workbench.options.snapshot import ChainSnapshot

CONTENT_DIR = settings.workspace_dir()
#: Per-ticker valuation files (``markets_workbench.equity.valuation_config``).
VALUATION_DIR = CONTENT_DIR / "valuation"
BOND_DIR = CONTENT_DIR / "bonds"
#: One row per company added on the Start page (``markets_workbench.equity.start``).
SCREEN_CSV = CONTENT_DIR / "screen.csv"
#: Rates a scaffold uses when no company row carries its own (annual decimals).
DEFAULT_RISK_FREE = 0.042
DEFAULT_EQUITY_RISK_PREMIUM = 0.045
NO_LENS = "none"
LENS_LABELS = {
    LENS_CORPORATE: "Corporate",
    LENS_LIFE: "Life and annuity",
    LENS_HEALTH: "Managed care",
    NO_LENS: "No lens",
}


@st.cache_data(ttl="1m", max_entries=4)
def screen_scores() -> pl.DataFrame:
    """The Start page's company rows (``screen.csv``), or an empty frame before the first."""
    if not SCREEN_CSV.is_file():
        return pl.DataFrame()
    frame = pl.read_csv(SCREEN_CSV, infer_schema_length=None)
    if frame.is_empty():
        return frame
    return frame.with_columns(pl.col("ticker").cast(pl.Utf8))


@st.cache_data(ttl="10m", max_entries=8)
def dataset(name: str) -> pl.DataFrame:
    """A named dataset. Only ``screen`` exists here; any other name is an empty frame."""
    return screen_scores() if name == "screen" else pl.DataFrame()


@st.cache_data(ttl="1m", max_entries=1)
def manifest() -> dict:
    """The latest company row's date and rates, in the shape :func:`scaffold_rates` reads."""
    frame = screen_scores()
    if frame.is_empty() or "as_of" not in frame.columns:
        return {}
    latest = frame.sort("as_of").row(-1, named=True)
    stages = {
        key: latest[key]
        for key in ("risk_free", "equity_risk_premium")
        if latest.get(key) is not None
    }
    return {"as_of": str(latest["as_of"]), "stages": stages}


def scaffold_rates(run: dict) -> tuple[float, float]:
    """Risk-free rate and equity risk premium for a valuation scaffold: the latest company
    row's rates when it has them, else :data:`DEFAULT_RISK_FREE` and
    :data:`DEFAULT_EQUITY_RISK_PREMIUM`."""
    stages = run.get("stages", {})
    return (
        float(stages.get("risk_free", DEFAULT_RISK_FREE)),
        float(stages.get("equity_risk_premium", DEFAULT_EQUITY_RISK_PREMIUM)),
    )


def bond_files() -> list[Path]:
    """Saved bond inputs, excluding the shared defaults file; directory changes are immediate."""
    return sorted(p for p in BOND_DIR.glob("*.toml") if p.name != bond_config.DEFAULTS_FILENAME)


@st.cache_data(ttl="10m", max_entries=1, show_spinner=False)
def bond_issuer_scores() -> tuple[pl.DataFrame, str | None]:
    """Cached optional issuer inputs, including an explicit read-failure notice."""
    return bond_data.issuer_scores()


@st.cache_data(ttl="24h", max_entries=64, show_spinner=False)
def bond_sources(
    text: str, defaults_text: str, name: str, settlement: date, use_fred: bool
) -> tuple[ParCurve, pl.DataFrame]:
    """Bounded source cache keyed by actual input/default contents, date and FRED choice."""
    cfg = bond_config.config_from_dict(
        tomllib.loads(text), defaults=tomllib.loads(defaults_text), name=name
    )
    cfg = replace(cfg, market=replace(cfg.market, settlement=settlement))
    return bond_data.resolve(cfg, use_fred=use_fred)


@st.cache_data(ttl="15m", max_entries=8, show_spinner=False)
def option_chain(ticker: str, source: str, nonce: int = 0) -> ChainSnapshot:
    """An option chain (network, except in demo mode). ``nonce`` is the time of the page's
    last Refresh now, so a press always fetches again, in any browser tab. Exceptions (no
    listed options, no Schwab token, a network failure) are not cached, so the next rerun
    retries."""
    return option_sources.get_chain(ticker, source)


@st.cache_data(ttl="6h", max_entries=1, show_spinner=False)
def treasury_spots() -> SpotCurve | None:
    """Treasury spot curve bootstrapped from FRED par yields; None without FRED."""
    return option_sources.treasury_spots()


@st.cache_data(ttl="15m", max_entries=16, show_spinner=False)
def option_record(
    ticker: str, source: str, fetched_at: str, dividend_yield: float, _snapshot: ChainSnapshot
) -> options_history.Record:
    """Save one fetch to the snapshot history and return it with the earlier rows of its
    source (:func:`markets_workbench.options.history.record`), priced on the standard basis:
    the Treasury curve and the ticker's dividend yield from ``options.toml``.

    Cached on the fetch (ticker, source and fetch time), so each fetch is written once
    whichever session shows it; the snapshot itself is not hashed. Write failures are not
    cached. A synthetic chain (the demo source, in or out of demo mode) is saved under
    :func:`markets_workbench.demo.snapshot_dir`, never in your real history."""
    from markets_workbench import demo

    basis = options_history.standard_basis(treasury_spots(), dividend_yield)
    base = demo.snapshot_dir() if _snapshot.source == demo.SOURCE else None
    return options_history.record(_snapshot, basis, base=base)


def options_watch_list() -> options_live.WatchList:
    return options_live.load_watch_list(CONTENT_DIR / "options.toml")


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x * 100:.{digits}f}%"
