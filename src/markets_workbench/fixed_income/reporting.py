"""Serializations of a supplied BondRun, without fetching or recalculating.

CSV numbers remain in the library's decimal/per-100 units. Markdown formats these
for display. Effective TOML embeds the actual curve and resolved defaults so moving
workbench controls cannot accidentally export the saved file's baseline instead.
"""

from __future__ import annotations

import io
import json
import math
import zipfile
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from markets_workbench.equity.excel_model import export_path

if TYPE_CHECKING:
    from markets_workbench.fixed_income.bond_config import BondRun


def safe_name(name: str) -> str:
    """Windows-safe artifact stem using the existing export filename convention."""
    return export_path(Path(), name).stem


def pdf_name(result: BondRun) -> str:
    """Windows-safe one-page PDF name keyed to the instrument and displayed settlement date.

    Here rather than in :mod:`markets_workbench.fixed_income.onepager` so that
    :func:`markets_workbench.fixed_income.bond_config.write_outputs` can name the file it
    replaces without importing the PDF builder.
    """
    return f"{safe_name(result.config.name)}_onepager_{result.settlement}.pdf"


def formatted(value: Any, unit: str = "") -> str:
    """Display numeric library units without changing the stored values."""
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float | int):
        if unit in ("decimal", "pct"):
            return f"{value:.1%}"
        if unit in ("bp", "percentile"):
            return f"{value:.0f}"
        return f"{value:,.3f}"
    return str(value)


def measure_display(result: BondRun) -> pl.DataFrame:
    """Human-readable measures for UI and Markdown, preserving every source label."""
    rows = []
    for row in result.measures_frame().iter_rows(named=True):
        key, value, unit = row["measure"], row["value"], row["unit"]
        if key in ("g_spread", "g_spread_to_worst", "z_spread"):
            value, unit = value * 10000 if value is not None else None, "bp"
        display = formatted(value, unit)
        if value is not None and key in ("ytm", "ytw", "current_yield", "horizon_end_yield"):
            display = f"{value:.2%}"
        if value is not None and key == "dv01":
            display = f"{value:.5f}"
        rows.append(
            {
                "measure": key.replace("_", " "),
                "value": display,
                "unit": unit,
                "source": row["source"],
            }
        )
    return pl.DataFrame(rows)


def _cell(value: Any) -> str:
    return formatted(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(frame: pl.DataFrame) -> str:
    """Portable Markdown table, including headers when a typed frame is empty."""
    if not frame.columns:
        return "n/a\n"
    lines = [
        "| " + " | ".join(frame.columns) + " |",
        "| " + " | ".join("---" for _ in frame.columns) + " |",
    ]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in frame.iter_rows()]
    return "\n".join(lines) + "\n"


def scenario_display(result: BondRun) -> pl.DataFrame:
    """Configured grid with bp axes and percentage total-return cells; unsolved cells are n/a."""
    rates = result.config.horizon.rate_shifts_bp
    shifts = result.config.horizon.spread_shifts_bp
    cells = {
        (r["rate_shift_bp"], r["spread_shift_bp"]): formatted(r["total_return"], "decimal")
        for r in result.scenarios.iter_rows(named=True)
    }
    return pl.DataFrame(
        [
            {
                "rate shift (bp)": f"{rate:g}",
                **{f"spread {s:g} bp": cells.get((rate, s), "n/a") for s in shifts},
            }
            for rate in rates
        ]
    )


def render_summary(result: BondRun) -> str:
    """Complete Markdown analysis, including the exact owner's view and current overrides."""
    cfg, h = result.config, result.horizon
    lines = [
        f"# {cfg.terms.description or cfg.name}",
        f"Issuer: {cfg.terms.issuer_name or 'not set'} ({cfg.terms.issuer_ticker or 'not set'}). Settlement: {result.settlement}.",
        f"Quote source: {cfg.market.price_source or 'not set'}. All quoted money is per 100 face.",
        f"Treasury curve: {result.par_curve.as_of} ({result.par_curve.source}). OAS: {result.oas.as_of if result.oas and result.oas.latest_bp is not None else 'n/a'}.",
    ]
    if cfg.overrides:
        lines += ["## What-if overrides", *(f"- {key}: {value}" for key, value in cfg.overrides)]
    lines += [
        "## Price and yield, spreads and risk",
        markdown_table(measure_display(result)),
        f"Worst redemption: {result.spreads.ytw_kind}, {result.spreads.ytw_date}; yield {result.spreads.ytw:.2%}.",
        "## Horizon return",
        f"Horizon: {h.horizon_date} ({h.horizon_years:g} years).",
        markdown_table(scenario_display(result)),
        "Callable horizon returns assume no call exercise. Z-spread and curve risk use promised maturity flows; OAS is not computed. A callable's Z-spread is an upper-bound comparison to its option-adjusted spread.",
        "End duration and convexity are baseline aged risk for breakevens, not risk at the shifted scenario yield.",
        "## Issuer credit vs sector peers",
    ]
    if result.issuer:
        i = result.issuer
        lines += [
            f"{i.name}: {i.sector or 'n/a'} / {i.lens or 'n/a'}, screen date {i.as_of or 'n/a'}.",
            markdown_table(i.comparison),
            "Trends: "
            + "; ".join(
                f"{k}: {formatted(i.metrics.get(k))}"
                for k in ("debt_change_1y", "fcf_to_debt_prior", "f_leverage_falling")
            ),
        ]
    else:
        lines += [
            "n/a: issuer absent from the optional equity screen, or no screen supplied. Bond analytics remain available."
        ]
    lines += [
        "## Rating consistency",
        markdown_table(result.consistency) if result.consistency is not None else "n/a",
        "Indicative editable grids, not agency ratings. Missing inputs remain unavailable.",
        "## Driver flags",
        markdown_table(result.flags()),
        "## View",
        cfg.view.direction or "not set",
        "### Thesis",
        cfg.view.thesis or "not set",
        "### Risks",
        cfg.view.risks or "not set",
        "## Sources",
        *(f"- {k}: {v}" for k, v in cfg.sources.items()),
        "ICE BofA OAS observations and derived index comparisons are fred_restricted. Keep them out of anything you share.",
    ]
    return "\n\n".join(lines) + "\n"


def _toml(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, float | int):
        if not math.isfinite(value):
            raise ValueError("Cannot serialize a non-finite effective input")
        return repr(value)
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml(v) for v in value) + "]"
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(f"{_toml(str(k))} = {_toml(v)}" for k, v in value.items() if v is not None)
            + " }"
        )
    raise ValueError(f"Cannot serialize effective input of type {type(value).__name__}")


def effective_inputs(result: BondRun) -> str:
    """Reloadable effective TOML, with frozen defaults, actual curve and what-if source notes."""
    cfg = result.config
    terms = asdict(cfg.terms)
    bond = terms.pop("bond")
    terms.update(bond)
    terms["calls"] = [{"date": c.date, "price": c.price} for c in cfg.terms.bond.calls]
    market = asdict(cfg.market)
    market["yield"] = market.pop("yield_")
    sources = dict(cfg.sources)
    if not sources.get("curve.par_yields"):
        sources["curve.par_yields"] = (
            f"Resolved Treasury curve {result.par_curve.as_of}, source {result.par_curve.source}"
        )
    tables = {
        "bond": terms,
        "market": market,
        "curve": {
            "as_of": result.par_curve.as_of,
            "source": result.par_curve.source,
            "par_yields": {
                str(t): y
                for t, y in zip(result.par_curve.tenors, result.par_curve.yields, strict=True)
            },
        },
        "horizon": asdict(cfg.horizon),
        "thresholds": asdict(cfg.thresholds),
        "view": asdict(cfg.view),
        "sources": sources,
    }
    lines = ["# Effective inputs for the displayed run. Monetary quotes are per 100 face."]
    lines += [f"# What-if override: {k} = {v}" for k, v in cfg.overrides]
    for table, values in tables.items():
        lines += ["", f"[{table}]"]
        lines += [f"{_toml(k)} = {_toml(v)}" for k, v in values.items() if v is not None]
    return "\n".join(lines) + "\n"


def output_files(result: BondRun) -> dict[str, bytes]:
    """All data/summary/snapshot bytes of this run, without disk I/O or new calculations."""
    stamp = result.settlement.isoformat()
    curves = pl.concat(
        [
            result.par_curve.frame()
            .rename({"par_yield": "yield"})
            .with_columns(pl.lit("par").alias("kind")),
            result.spot_curve.frame()
            .rename({"spot_rate": "yield"})
            .with_columns(pl.lit("spot").alias("kind")),
        ],
        how="diagonal_relaxed",
    ).with_columns(pl.lit(result.par_curve.as_of).alias("as_of"))
    frames = {
        "cash_flows": result.cash_flows(),
        "measures": result.measures_frame(),
        "yields": result.yields,
        "scenarios": result.scenarios,
        "curve": curves,
        "flags": result.flags(),
    }
    if result.issuer:
        frames["credit"] = result.issuer.comparison
    if result.consistency is not None:
        frames["consistency"] = result.consistency
    files = {f"{key}_{stamp}.csv": frame.write_csv().encode("utf-8") for key, frame in frames.items()}
    files[f"summary_{stamp}.md"] = render_summary(result).encode("utf-8")
    files[f"inputs_{stamp}.toml"] = effective_inputs(result).encode("utf-8")
    return files


def zip_bytes(result: BondRun) -> bytes:
    """ZIP of the current run's tables, Markdown and effective inputs, built in memory."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in output_files(result).items():
            archive.writestr(name, data)
    return buffer.getvalue()
