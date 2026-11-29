"""Explicit, optional FRED boundary for the shared bond analysis.

The math/configuration engine does not call this module. CLI and workbench use it
before run. Existing curve adapters share the FRED client's disk cache and degrade safely.
With demo mode on, the Treasury curve and the rating-index history are synthetic.
"""

from __future__ import annotations

from datetime import date

import polars as pl

from markets_workbench import fred, settings
from markets_workbench.fixed_income import curve
from markets_workbench.fixed_income.bond_config import BondConfig


def issuer_scores() -> tuple[pl.DataFrame, str | None]:
    """Issuer rows for the credit view, from ``screen.csv`` in the workspace (the Start page
    writes one row per company it adds). A missing file is no issuer data; a broken one is
    reported and never blocks a standalone bond."""
    path = settings.workspace_dir() / "screen.csv"
    if not path.is_file():
        return pl.DataFrame(), None
    try:
        frame = pl.read_csv(path, infer_schema_length=None)
        if frame.is_empty():
            return frame, None
        if "ticker" not in frame.columns:
            raise ValueError("screen.csv requires a ticker column")
        return frame.with_columns(pl.col("ticker").cast(pl.String)), None
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        return pl.DataFrame(), f"Optional issuer data unavailable: {exc}"


def resolve(
    config: BondConfig, *, use_fred: bool = True, curve_date: date | None = None
) -> tuple[curve.ParCurve, pl.DataFrame]:
    """Use the file's curve first; optional rating histories stay outside pure analysis."""
    par = config.curve
    if par is None and curve_date is not None and curve_date > config.market.settlement:
        raise ValueError("--curve-date must not be after settlement")
    if settings.demo_enabled():
        from markets_workbench import demo

        par = par or demo.treasury_par_curve(config.market.settlement)
        history = demo.oas_history() if config.terms.rating_bucket else None
        if history is None:
            history = pl.DataFrame(schema=curve.OAS_SCHEMA)
        return par, history.filter(pl.col("date") <= config.market.settlement)
    if use_fred:
        series = list(curve.TREASURY_SERIES) if par is None else []
        if config.terms.rating_bucket:
            series += list(curve.OAS_SERIES.values())
        fred.forget_fred_series(series)
    if par is None and use_fred:
        par = curve.fetch_treasury_curve(curve_date or config.market.settlement)
    if par is None:
        raise ValueError(
            "No Treasury curve: set FRED_API_KEY or add a [curve] table to the bond file"
        )
    if par.as_of > config.market.settlement:
        raise ValueError("Treasury curve date must not be after settlement")
    frames = []
    if use_fred and config.terms.rating_bucket:
        # Cross-bucket context is needed for nearest-index consistency, not only the own bucket.
        for bucket in curve.BUCKETS:
            frame = curve.fetch_oas_history(bucket)
            if not frame.is_empty():
                frames.append(frame)
    history = pl.concat(frames) if frames else pl.DataFrame(schema=curve.OAS_SCHEMA)
    return par, history.filter(pl.col("date") <= config.market.settlement)
