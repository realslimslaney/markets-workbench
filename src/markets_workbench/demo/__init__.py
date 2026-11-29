"""Synthetic data, so every page runs with no keys and no network (``just demo``).

Demo mode (``MW_DEMO=1``) swaps each network source for a fixed, made-up one: option chains
priced from a known volatility smile, a Treasury curve and rating-index spreads chosen to
look ordinary, and company facts for fictional companies. Nothing here is market data and
every frame is labeled ``source="demo"``, which :mod:`markets_workbench.provenance` allows
to be shared, so the documentation gallery is built from the same functions.
"""

from __future__ import annotations

import dataclasses
import math
import os
import shutil
from datetime import date, timedelta
from pathlib import Path

import polars as pl

from markets_workbench import settings, utils
from markets_workbench.fixed_income import curve
from markets_workbench.options import synthetic as option_synthetic
from markets_workbench.options.snapshot import ChainSnapshot

#: The provenance label of every demo frame.
SOURCE = "demo"
#: The date the demo data is "as of".
AS_OF = option_synthetic.FETCHED.date()
#: Par yields of the demo Treasury curve (annual decimals), by tenor in years.
PAR_YIELDS: dict[float, float] = {
    1 / 12: 0.0430,
    0.25: 0.0428,
    0.5: 0.0420,
    1.0: 0.0405,
    2.0: 0.0390,
    3.0: 0.0385,
    5.0: 0.0390,
    7.0: 0.0402,
    10.0: 0.0418,
    20.0: 0.0452,
    30.0: 0.0448,
}
#: Latest option-adjusted spread of each demo rating index, in basis points.
OAS_BP: dict[str, float] = {
    "AAA": 40.0,
    "AA": 55.0,
    "A": 80.0,
    "BBB": 116.0,
    "BB": 200.0,
    "B": 320.0,
    "CCC": 700.0,
}


def enabled() -> bool:
    """True in demo mode (see :func:`markets_workbench.settings.demo_enabled`)."""
    return settings.demo_enabled()


def option_chain(ticker: str) -> ChainSnapshot:
    """A synthetic chain for ``ticker``: spot 100, three expiries, a known smile."""
    name = ticker.strip().upper() or "DEMO"
    snap = option_synthetic.snapshot(source=SOURCE)
    return dataclasses.replace(
        snap, ticker=name, frame=snap.frame.with_columns(pl.lit(name).alias("ticker"))
    )


def treasury_par_curve(as_of: date | None = None) -> curve.ParCurve:
    """The demo Treasury par curve, dated ``as_of`` (default :data:`AS_OF`)."""
    return curve.ParCurve(
        as_of=as_of or AS_OF,
        tenors=tuple(PAR_YIELDS),
        yields=tuple(PAR_YIELDS.values()),
        source=SOURCE,
    )


def treasury_spots() -> curve.SpotCurve:
    """The demo curve bootstrapped to spot rates, as the Options page prices with."""
    return curve.bootstrap_spots(treasury_par_curve())


def oas_history(end: date | None = None, weeks: int = 104) -> pl.DataFrame:
    """Weekly option-adjusted spreads for every rating index, drifting gently to
    :data:`OAS_BP` at ``end`` (default :data:`AS_OF`)."""
    end = end or AS_OF
    rows = [
        {
            "date": end - timedelta(weeks=w),
            "bucket": bucket,
            "oas_bp": round(latest * (1 + 0.12 * math.sin(w / 9) * (w / weeks)), 1),
            "source": SOURCE,
        }
        for bucket, latest in OAS_BP.items()
        for w in range(weeks, -1, -1)
    ]
    return pl.DataFrame(rows, schema=curve.OAS_SCHEMA)


def examples_dir() -> Path:
    """The bundled example workspace (``examples/workspace/`` in the project root)."""
    return utils.get_project_root() / "examples" / "workspace"


def write_screen(workspace: Path) -> Path:
    """Add the fictional companies to ``<workspace>/screen.csv``, exactly as the Start page
    would: each row is built from :mod:`markets_workbench.demo.equity` with no network."""
    from markets_workbench.demo import equity as demo_equity
    from markets_workbench.equity import start

    sources = start.demo_sources()
    for ticker in demo_equity.TICKERS:
        start.add_company(ticker, workspace=workspace, sources=sources)
    return start.screen_path(workspace)


def snapshot_dir() -> Path:
    """Where demo option chains are saved: ``.data/demo/options/snapshots``, never the
    real history in ``.data/options/snapshots``."""
    return settings.data_dir() / "demo" / "options" / "snapshots"


def prepare_workspace(target: Path | None = None) -> Path:
    """Copy the example workspace to ``.data/demo/workspace`` (fresh each time), add the
    fictional companies to its ``screen.csv``, point ``MW_WORKSPACE`` at it and the option
    snapshot history at :func:`snapshot_dir`, and return it, so demo use never touches your
    own files or your saved chains."""
    from markets_workbench.options import history

    target = target or settings.data_dir() / "demo" / "workspace"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(examples_dir(), target)
    write_screen(target)
    os.environ[settings.WORKSPACE_ENV] = str(target)
    os.environ[history.ROOT_ENV] = str(snapshot_dir())
    return target
