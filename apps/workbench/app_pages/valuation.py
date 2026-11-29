"""Valuation page: the forward models on one company's assumptions file, moved live.

Reads ``workspace/valuation/<TICKER>.toml`` on every rerun and can seed a
new file from the screen row. The models are :mod:`markets_workbench.equity.valuation_config`,
the slider overrides :mod:`markets_workbench.equity.valuation_live`, the charts
:mod:`markets_workbench.equity.implied_charts` and the download files
:mod:`markets_workbench.equity.downloads`; this page only lays them out.
"""

from __future__ import annotations

import hashlib
import tomllib
from datetime import date
from typing import Any

import polars as pl
import streamlit as st

import common
from markets_workbench.equity import consistency, downloads
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import lines
from markets_workbench.equity import paths as ps
from markets_workbench.equity import terminal
from markets_workbench.equity import valuation_config as vc
from markets_workbench.equity import valuation_live as live

VALUATION_DIR = common.VALUATION_DIR
DOLLAR = st.column_config.NumberColumn(format="dollar")
PERCENT = st.column_config.NumberColumn(format="percent")
COMPACT = st.column_config.NumberColumn(format="compact")
MULTIPLE = st.column_config.NumberColumn(format="%.2fx")
#: Path builder: field -> (label, usual slider low, usual slider high, pad around the file value).
PATH_LAYOUT: dict[str, tuple[str, float, float, float]] = {
    "revenue_growth": ("Revenue growth", -0.30, 0.60, 0.10),
    "ebit_margin": ("EBIT margin", -0.30, 0.60, 0.10),
    "tax_rate": ("Tax rate", 0.0, 0.40, 0.0),
    "capex_pct_revenue": ("Capex % of revenue", 0.0, 0.60, 0.0),
    "da_pct_revenue": ("D&A % of revenue", 0.0, 0.60, 0.0),
    "nwc_pct_revenue": ("NWC % of revenue", 0.0, 0.60, 0.0),
}
#: Builders shown open; the rest start collapsed.
PATH_OPEN = ("revenue_growth", "ebit_margin")
#: The shape modes of a path builder; File keeps the file's own path.
PATH_MODES = ("File", "Flat", "Linear", "Curve", "Table")
MODE_OF_SHAPE = {"flat": "Flat", "linear": "Linear", "curve": "Curve", "table": "Table"}
#: Usual bounds of the horizon slider, widened to hold the file's horizon.
HORIZON_RANGE = (3, 15)
#: Largest rise the tax rate increase slider allows, in decimal (0.10 is ten points).
TAX_STEP_MAX = 0.10
#: Calendar year the tax rate increase starts in when the file's years reach it: the first
#: year of the next presidential term.
TAX_STEP_YEAR = 2029


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}%}"


def _times(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}x"


def _span(
    default: float, low: float, high: float, pad: float, floor: float | None = None
) -> tuple[float, float]:
    """Slider bounds: the usual range, widened so the file's value sits inside it.

    With ``floor`` the lower bound stays at or above it, or at the value when that is lower.
    """
    lo, hi = min(low, default - pad), max(high, default + pad)
    if floor is not None:
        lo = max(lo, min(floor, default))
    return lo, hi


def _fingerprint(frame: pl.DataFrame | None) -> str | None:
    """SHA-256 of a frame's schema and every row, to key the cache.

    Streamlit's own hash of a polars frame reads a printout that skips the middle rows,
    so a change to a middle peer would return a stale run.
    """
    if frame is None:
        return None
    digest = hashlib.sha256(str(frame.schema).encode("utf-8"))
    digest.update(frame.write_csv().encode("utf-8"))
    return digest.hexdigest()


def _step_year(options: tuple[int, ...]) -> int:
    """The year the tax rate increase starts in by default: 2029 when offered, else the first."""
    return TAX_STEP_YEAR if TAX_STEP_YEAR in options else options[0]


def _tax_increase(
    base: tuple[float, ...], start: date, options: tuple[int, ...]
) -> tuple[float, date] | None:
    """The tax rate increase controls: the rise and the day it starts, or None at zero.

    ``base`` is the tax path chosen in the builder above, shown with the rise laid over
    it; ``start`` is the valuation date the model years count from and ``options`` the
    calendar years the rise can start in. The model gets the rise and its date, not the
    path shown, so a scenario with its own horizon takes it over its own years.
    """
    # The years on offer follow the horizon, so bring an earlier choice back inside them.
    if st.session_state.get("v_tax_step_year") not in options:
        st.session_state["v_tax_step_year"] = _step_year(options)
    with st.expander("Tax rate increase", expanded=True):
        rise = st.slider(
            "Increase",
            0.0,
            TAX_STEP_MAX,
            step=0.005,
            format="%.3f",
            key="v_tax_step",
            help="Added to the tax rate path above from the date below: 0.030 takes a 21% "
            "rate to 24%. Every scenario takes the same rise from the same date, whatever "
            "tax rate or horizon it sets.",
        )
        year = st.selectbox(
            "From 1 January",
            options,
            key="v_tax_step_year",
            help="Model years count from the file's as_of date. A model year that straddles "
            "1 January takes the increase for its days after that date, the way US tax law "
            "prorates a rate change inside a tax year.",
        )
        if rise <= 0:
            st.caption("At zero the tax rate path above is used as it is.")
            return None
        effective = date(year, 1, 1)
        shares = live.year_shares(start, effective, len(base))
        stepped = live.step_up(base, rise, shares)
        first = next(i for i, share in enumerate(shares) if share > 0)
        straddle = (
            f" Model year {first + 1} straddles that date and takes {shares[first]:.0%} of it."
            if shares[first] < 1
            else ""
        )
        st.caption(
            f"Adds {rise * 100:.1f} points from 1 January {year}, starting in model year "
            f"{first + 1}.{straddle} " + ", ".join(f"{x:.1%}" for x in stepped)
        )
        st.code(f"tax_rate = {ps.to_toml(ps.PathSpec('table', values=stepped))}", language="toml")
    return rise, effective


@st.cache_data(max_entries=64, show_spinner=False)
def _run(
    text: str,
    overrides: tuple[tuple[str, Any], ...],
    peers_key: str | None,
    _peers: pl.DataFrame | None,
) -> vc.ValuationRun:
    """Every model on the file ``text`` with the moved sliders and the peers.

    Keyed on ``text``, ``overrides`` and ``peers_key`` (:func:`_fingerprint` of the peers);
    the leading underscore keeps Streamlit from hashing ``_peers`` itself.
    """
    return live.run_live(vc.config_from_dict(tomllib.loads(text)), overrides, _peers)


@st.cache_data(max_entries=16, show_spinner=False)
def _download(
    suffix: str,
    text: str,
    peers_key: str | None,
    row_key: str | None,
    _config: vc.ValuationConfig,
    _base: vc.ValuationRun,
    _peers: pl.DataFrame | None,
    _row: dict | None,
) -> tuple[bytes | None, str | None]:
    """The download with ``suffix`` built on the file's base run: (bytes, None) or (None, error).

    Keyed like :func:`_run` with no moved inputs, plus ``row_key`` (:func:`_fingerprint`
    of the company's own screen row, which the Excel Historical sheet reads and the peer
    frame leaves out). A ValueError, the builder's rejection of the file, is cached as
    ``(None, message)`` so it is not rebuilt on every slider move; editing the file changes
    ``text`` and retries. Any other error is raised and so not cached: a transient failure
    such as a full temporary folder is retried on the next rerun.
    """
    item = next(d for d in downloads.DOWNLOADS if d.suffix == suffix)
    try:
        data = item.build(_config, _base, peers=_peers, source_text=text, historical=_row)
    except ValueError as exc:
        return None, str(exc) or type(exc).__name__
    return data, None


scores = common.screen_scores()
run_manifest = common.manifest()
files = {p.stem.upper(): p for p in sorted(VALUATION_DIR.glob("*.toml"))}

if scores.is_empty():
    screen_order: list[str] = []
else:
    ranked = scores.filter(pl.col("passes_filters")).sort("composite", descending=True)
    screen_order = ranked["ticker"].to_list() + sorted(
        set(scores["ticker"].to_list()) - set(ranked["ticker"].to_list())
    )


def _scaffold() -> None:
    """Seed a valuation file for the chosen screen name and switch the page to it."""
    ticker = st.session_state["valuation_scaffold_ticker"]
    row = scores.filter(pl.col("ticker") == ticker).row(0, named=True)
    from markets_workbench.equity import start

    try:
        # The company's own row seeds it: its rates, its date and its price source.
        path, notes = start.write_valuation_file(row, VALUATION_DIR)
    except FileExistsError as exc:
        st.session_state["_valuation_flash"] = ("error", str(exc), [])
        return
    st.session_state["valuation_ticker"] = ticker
    st.session_state["_valuation_flash"] = ("success", f"Wrote {path.name}.", notes)


with st.sidebar:
    st.header("Company")
    ticker = None
    if files:
        options = list(files)
        if st.session_state.get("valuation_ticker") not in options:
            preferred = st.session_state.get("company_ticker") or st.session_state.get(
                "_valuation_last"
            )
            st.session_state["valuation_ticker"] = preferred if preferred in options else options[0]
        ticker = st.selectbox(
            "Valuation file",
            options,
            key="valuation_ticker",
            help="Companies with a file in workspace/valuation/",
        )
        st.session_state["_valuation_last"] = ticker
    # Filled once the file has run, so the download sits under the file picker.
    download_slot = st.container()

    candidates = [t for t in screen_order if t not in files]
    if candidates:
        if st.session_state.get("valuation_scaffold_ticker") not in candidates:
            preferred = st.session_state.get("company_ticker")
            st.session_state["valuation_scaffold_ticker"] = (
                preferred if preferred in candidates else candidates[0]
            )
        st.selectbox(
            "Screen name to scaffold",
            candidates,
            key="valuation_scaffold_ticker",
            help="Names in the screen without a valuation file, passing names first by composite",
        )
        st.button(
            "Scaffold from the screen",
            icon=":material/add_notes:",
            on_click=_scaffold,
            width="stretch",
            help="Writes <TICKER>.toml seeded from the screen row, as "
            "`just valuation TICKER --scaffold` does",
        )
    elif scores.is_empty():
        st.caption("No companies to scaffold from yet; add one on the Start page first.")

flash = st.session_state.pop("_valuation_flash", None)
if flash is not None:
    kind, message, notes = flash
    if kind == "error":
        st.error(message, icon=":material/error:")
    else:
        st.success(
            f"{message} Check each value against the filings and replace its comment with "
            "the source.",
            icon=":material/check:",
        )
        if notes:
            with st.expander(f"Not seeded or set to a default ({len(notes)})"):
                st.markdown("\n".join(f"- {n}" for n in notes))

if ticker is None:
    st.info(
        "No valuation files yet. Pick a screen name in the sidebar and scaffold one, or run "
        "`just valuation TICKER --scaffold`.",
        icon=":material/folder_off:",
    )
    st.stop()

path = files[ticker]
file_label = f"workspace/valuation/{path.name}"
text = path.read_text(encoding="utf-8")
try:
    config = vc.config_from_dict(tomllib.loads(text))
except ValueError as exc:
    st.error(f"`{file_label}`: {exc}", icon=":material/error:")
    st.caption("Fix the file and rerun the page; the scaffold comments out what it could not seed.")
    st.stop()

peers = None if scores.is_empty() else vc.peers_for(scores, ticker)
peers_key = _fingerprint(peers)
try:
    base_run = _run(text, (), peers_key, peers)
except ValueError as exc:
    st.error(f"`{file_label}` does not run: {exc}", icon=":material/error:")
    st.stop()

own_row = None if scores.is_empty() else scores.filter(pl.col("ticker") == ticker)
historical = own_row.row(0, named=True) if own_row is not None and own_row.height else None
row_key = _fingerprint(own_row)
with download_slot:
    # Built on first render and cached; on_click="ignore" downloads without a rerun.
    for item in downloads.DOWNLOADS:
        file_name = downloads.download_name(ticker, item.suffix)
        try:
            data, problem = _download(
                item.suffix, text, peers_key, row_key, config, base_run, peers, historical
            )
        except Exception as exc:  # uncached, so the next rerun retries; never a page crash
            data, problem = None, str(exc) or type(exc).__name__
        if problem is not None:
            st.warning(f"Cannot build {file_name}: {problem}", icon=":material/warning:")
            continue
        st.download_button(
            item.label,
            data=data,
            file_name=file_name,
            mime=item.mime,
            on_click="ignore",
            icon=":material/download:",
            width="stretch",
            key="valuation_download_" + item.suffix.replace(".", "_").strip("_"),
        )
    st.caption("Downloads use the file as saved, not the slider values.")

start = live.defaults(config, base_run)
file_years = int(start["horizon"])
file_shapes = live.path_defaults(config)
defaults: dict[str, Any] = {
    f"v_{k}": v
    for k, v in start.items()
    if v is not None and k not in ("revenue_growth", "ebit_margin")
}
for name, spec in file_shapes.items():
    if spec is None:
        continue
    seeded = live.file_path(config, name, file_years)
    # A shape the file wrote seeds its own mode; a number or a list stays in File mode.
    defaults[f"p_{name}_mode"] = (
        MODE_OF_SHAPE[spec.shape] if name in config.dcf_shapes else PATH_MODES[0]
    )
    defaults[f"p_{name}_start"] = seeded[0]
    defaults[f"p_{name}_end"] = seeded[-1]
    defaults[f"p_{name}_curve"] = spec.curvature if spec.shape == "curve" else 1.0
# The tax rate increase starts at zero, so the page opens on the file as written.
step_from = live.valuation_date(config)
if file_shapes.get("tax_rate") is not None and step_from is not None:
    defaults["v_tax_step"] = 0.0
    file_step_years = live.step_years(step_from, file_years)
    # A one-year file offers no start year until the horizon slider adds years.
    if file_step_years:
        defaults["v_tax_step_year"] = _step_year(file_step_years)
insurer = live.is_insurer(config)
market = config.market

with st.sidebar:
    st.header("Assumptions")
    st.caption(
        "Controls start at the file's values; moving one leaves the file unchanged. Each "
        "path shows the TOML line that would write it into `[dcf]`."
    )

    def _reset() -> None:
        for k, v in defaults.items():
            st.session_state[k] = v
        # A new key gives each year-by-year table a fresh editor seeded from the file.
        st.session_state["_valuation_resets"] = st.session_state.get("_valuation_resets", 0) + 1

    # Reseed when the company or the file's text changes.
    loaded = (ticker, hashlib.sha256(text.encode("utf-8")).hexdigest())
    if st.session_state.get("_valuation_loaded") != loaded:
        _reset()
        st.session_state["_valuation_loaded"] = loaded
    # A visit to another page drops the slider keys but keeps `_valuation_loaded`, so
    # refill them from the file, or each slider would come back at its minimum.
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.button(
        "Reset assumptions",
        icon=":material/restart_alt:",
        on_click=_reset,
        width="stretch",
        help="Back to the file's values",
    )
    values: dict[str, Any] = {}
    years = st.slider(
        "Explicit forecast years",
        min(HORIZON_RANGE[0], file_years),
        max(HORIZON_RANGE[1], file_years),
        step=1,
        key="v_horizon",
        help="The horizon of the FCFF projection. A path the file lists is stretched or "
        "shrunk to it by linear interpolation, and so is each scenario's own path.",
    )
    values["horizon"] = years
    if years != file_years:
        st.code(f"horizon = {years}", language="toml")
    for name, spec in file_shapes.items():
        if spec is None:
            continue
        label, low, high, pad = PATH_LAYOUT[name]
        at_file = live.file_path(config, name, years)
        with st.expander(f"{label} path", expanded=name in PATH_OPEN):
            mode = st.selectbox(
                "Shape",
                PATH_MODES,
                key=f"p_{name}_mode",
                help="File keeps the file's path. Flat holds the start value. Linear runs "
                "from start to end in equal steps. Curve bends that line by its curvature. "
                "Table sets each year. A scenario that sets this input keeps its spread "
                "over the base in every year.",
            )
            first = st.slider(
                "Start (year 1)",
                *_span(defaults[f"p_{name}_start"], low, high, pad),
                step=0.005,
                format="%.3f",
                key=f"p_{name}_start",
                disabled=mode not in ("Flat", "Linear", "Curve"),
            )
            last = st.slider(
                f"End (year {years})",
                *_span(defaults[f"p_{name}_end"], low, high, pad),
                step=0.005,
                format="%.3f",
                key=f"p_{name}_end",
                disabled=mode not in ("Linear", "Curve"),
            )
            curvature = st.slider(
                "Curvature",
                0.25,
                4.0,
                step=0.25,
                key=f"p_{name}_curve",
                disabled=mode != "Curve",
                help="1 is the straight line. Above 1 the path moves slowly at first and "
                "fast at the end; below 1 it moves fast at first.",
            )
            if mode == "File":
                built = None
                # A listed path at another horizon needs new values in the file.
                listed = years != file_years and isinstance(config.dcf[name], tuple)
                shown = ps.PathSpec("table", values=at_file) if listed else None
            elif mode == "Table":
                resets = st.session_state.get("_valuation_resets", 0)
                edited = st.data_editor(
                    pl.DataFrame({"year": range(1, years + 1), "value": at_file}).to_pandas(),
                    key=f"p_{name}_table_{years}_{resets}",
                    hide_index=True,
                    num_rows="fixed",
                    disabled=["year"],
                    column_config={
                        "year": st.column_config.NumberColumn("Year", format="%d"),
                        "value": st.column_config.NumberColumn(label, format="%.4f", step=0.0001),
                    },
                )
                typed = edited["value"].tolist()
                # An emptied cell falls back to the file's value for that year.
                shown = ps.PathSpec(
                    "table",
                    values=tuple(
                        at_file[i] if x is None or x != x else float(x) for i, x in enumerate(typed)
                    ),
                )
                built = ps.expand(shown, years)
            else:
                shown = ps.PathSpec(mode.lower(), start=first, end=last, curvature=curvature)
                built = ps.expand(shown, years)
            st.caption(", ".join(f"{x:.1%}" for x in (built or at_file)))
            if shown is not None:
                st.code(f"{name} = {ps.to_toml(shown)}", language="toml")
        values[name] = built
        if name == "tax_rate":
            step_options = () if step_from is None else live.step_years(step_from, years)
            if step_options:
                values[live.STEP_FIELD] = _tax_increase(built or at_file, step_from, step_options)
            elif step_from is None:
                st.caption(
                    "Tax rate increase: add as_of (YYYY-MM-DD) to [company] to date the model years."
                )
    if "v_sales_to_capital" in defaults:
        values["sales_to_capital"] = st.slider(
            "Sales to capital",
            *_span(start["sales_to_capital"], 0.25, 4.0, 0.0),
            step=0.05,
            format="%.2f",
            key="v_sales_to_capital",
            help="Revenue added per dollar of net reinvestment (capital spending less "
            "depreciation, plus working capital). Each year's reinvestment is the revenue "
            "increase divided by this ratio, so a low ratio makes growth expensive. A "
            "scenario that sets its own keeps it.",
        )
    values["wacc"] = st.slider(
        "WACC",
        *_span(start["wacc"], 0.03, 0.20, 0.02),
        step=0.0025,
        format="%.4f",
        key="v_wacc",
    )
    w = base_run.wacc
    st.caption(
        f"From [wacc]: cost of equity {w.cost_of_equity:.2%} (Blume beta {w.beta:.2f}), "
        f"after-tax cost of debt {w.after_tax_cost_of_debt:.2%}, debt weight "
        f"{w.debt_weight:.0%}, WACC {w.wacc:.2%}."
        + (" The file's [dcf] sets its own WACC." if "wacc" in config.dcf else "")
    )
    values["terminal_growth"] = st.slider(
        "Terminal growth",
        *_span(start["terminal_growth"], 0.0, 0.06, 0.01),
        step=0.0025,
        format="%.4f",
        key="v_terminal_growth",
        help="Must stay below WACC.",
    )
    exit_seed = start["exit_ev_ebitda"]
    from_live = False
    if exit_seed is None and live.exit_available(config):
        # The file's own run implies no multiple (a terminal cash flow at or below zero);
        # the paths above may, so seed the slider from the run they give.
        try:
            trial = _run(text, live.changes(config, base_run, values), peers_key, peers)
        except ValueError:
            trial = None
        implied_live = None if trial is None else live.implied_exit(trial)
        if implied_live is not None:
            exit_seed, from_live = max(implied_live, live.EXIT_FLOOR), True
            st.session_state.setdefault("v_exit_ev_ebitda", exit_seed)
    if exit_seed is not None:
        exit_low, exit_high = _span(exit_seed, 2.0, 40.0, 5.0, floor=live.EXIT_FLOOR)
        if from_live:
            # The seed follows the live run, so keep an earlier choice inside the new bounds.
            st.session_state["v_exit_ev_ebitda"] = min(
                max(st.session_state["v_exit_ev_ebitda"], exit_low), exit_high
            )
        values["exit_ev_ebitda"] = st.slider(
            "Exit EV/EBITDA",
            exit_low,
            exit_high,
            step=0.5,
            format="%.1fx",
            key="v_exit_ev_ebitda",
        )
        if from_live:
            st.caption(
                "The file's own run implies no exit multiple; the slider starts at the "
                "multiple the Gordon value implied when these paths first gave one."
            )
        elif config.dcf.get("exit_ev_ebitda") is None:
            implied_exit = live.implied_exit(base_run)
            if implied_exit is not None and implied_exit < live.EXIT_FLOOR:
                st.caption(
                    "The file sets no exit multiple, and the Gordon value implies "
                    f"{_times(base_run.fcff.implied_exit_multiple)}, so the slider starts at "
                    f"its {live.EXIT_FLOOR:.1f}x floor and the exit value differs from the "
                    "Gordon value."
                )
            else:
                st.caption(
                    "The file sets no exit multiple, so the slider starts at the multiple the "
                    "Gordon value implies, where both terminal methods agree."
                )
    elif live.exit_available(config):
        st.caption(
            "Exit multiple: none to offer. The final year's cash flow or EBITDA is at or below "
            "zero, so the Gordon value implies no multiple. The slider appears once the paths "
            "above give one."
        )
    else:
        st.caption("Exit multiple: add da_pct_revenue to [dcf] to value an exit on EBITDA.")

overrides = live.changes(config, base_run, values)
try:
    result = _run(text, overrides, peers_key, peers)
except ValueError as exc:
    st.error(
        f"These assumptions do not solve: {exc}. Move the sliders or reset them.",
        icon=":material/error:",
    )
    st.stop()

# ------------------------------------------------------------------ header

st.subheader(f"{config.company.name} ({ticker})")
lens_label = common.LENS_LABELS.get(config.company.lens, config.company.lens)
st.caption(
    f"{lens_label} lens. Price {_usd(market.price)} ({config.company.price_source}"
    f"{', ' + market.price_date if market.price_date else ''}). Assumptions in "
    f"`{file_label}`"
    + (f", as of {config.company.as_of}" if config.company.as_of else "")
    + "; edit the file and rerun the page."
)
note_label = f"workspace/notes/{ticker}.md"
if (common.CONTENT_DIR / "notes" / f"{ticker}.md").exists():
    st.caption(f"Note: `{note_label}`.")
else:
    st.caption(f"No note yet; write one at `{note_label}`.")
if insurer:
    st.caption(
        "Insurer lens: residual income and justified P/B lead. The FCFF values are a "
        "cross-check only, because an insurer's debt, float and reserves are operating items."
    )

top = live.headline(result)
summary = live.ordered_summary(result)
fcff_target = result.target.target if result.target is not None else result.fcff.per_share_gordon
with st.container(horizontal=True):
    if insurer and result.residual_income is not None:
        st.metric(
            "Target price (residual income)",
            _usd(top.value) if top else "n/a",
            delta=None if top is None else f"{top.upside:+.0%} vs price",
            border=True,
        )
        st.metric("Justified P/B", _times(result.residual_income.value_to_book), border=True)
        st.metric("Current P/B", _times(live.price_to_book(result)), border=True)
        st.metric("FCFF target (cross-check)", _usd(fcff_target), border=True)
    else:
        st.metric(
            "Target price",
            _usd(top.value) if top else "n/a",
            delta=None if top is None else f"{top.upside:+.0%} vs price",
            delta_description=None if top is None else charts.MODEL_LABELS.get(top.model, top.model),
            border=True,
        )
        st.metric("Price", _usd(market.price), border=True)
        st.metric("FCFF value per share", _usd(result.fcff.per_share_gordon), border=True)
    st.metric("WACC", _pct(result.inputs.wacc, 2), border=True)

for caution in live.cautions(result):
    st.warning(caution, icon=":material/warning:")
implied_file = consistency.implied_path(ticker, common.CONTENT_DIR)
try:
    shared = consistency.for_ticker(config, common.CONTENT_DIR)
except (ValueError, KeyError, OSError) as exc:
    shared = None
    st.caption(f"Could not compare with `implied/{implied_file.name}`: {exc}")
if shared is not None:
    differing = consistency.differences(shared).height
    if differing:
        with st.expander(
            f"{differing} shared input{'s differ' if differing != 1 else ' differs'} "
            "from the reverse DCF file "
            f"(implied/{implied_file.name})",
            icon=":material/compare_arrows:",
        ):
            st.caption(
                "Both files describe the same company, so these inputs should agree or "
                "differ on purpose. The comparison reads the two files as saved, not the "
                "controls in the sidebar."
            )
            st.dataframe(
                consistency.display(shared),
                hide_index=True,
                alt="Shared inputs in the valuation file and the reverse DCF file",
            )
    else:
        st.caption(f"Shared inputs agree with the reverse DCF file (`implied/{implied_file.name}`).")
reinvested = (
    result.projection.get_column("reinvestment").sum()
    if "reinvestment" in result.projection.columns
    else None
)
if reinvested is not None and not insurer:
    added = result.projection.get_column("revenue")[-1] - result.inputs.revenue
    # Escaped: two bare dollar signs in one caption would render the text between them as math.
    st.caption(
        f"Over the {result.projection.height} explicit years revenue "
        f"{'rises' if added >= 0 else 'falls'} by {charts.money(abs(added))} and reinvestment "
        f"totals {charts.money(reinvested)}.".replace("$", "\\$")
    )

views = ["Summary", "Projection", "Scenarios", "Sensitivity", "Peers", "Quality"]
if result.lbo is not None:
    views.append("LBO")
# Clicking the selected view clears the control; show the summary rather than a blank page.
view = (
    st.segmented_control("View", views, default="Summary", label_visibility="collapsed") or "Summary"
)

cross_checks = live.FCFF_MODELS if insurer else ()


def _projection_charts(
    frame: pl.DataFrame, money: dict[str, str], rates: dict[str, str], *, what: str
) -> None:
    """Dollar lines and percent lines of a projection frame, side by side."""
    scale, unit = lines.money_unit(frame, money)
    money_points = lines.long_lines(frame, "year", money, scale=scale)
    rate_points = lines.long_lines(frame, "year", rates, scale=100.0)
    dollars, percents = st.columns(2)
    dollars.vega_lite_chart(
        money_points,
        lines.line_spec(
            money_points, "year", y_title=f"${unit}" if unit else "$", x_title="Forecast year"
        ),
        width="stretch",
        alt=f"{what} in dollars by forecast year",
    )
    percents.vega_lite_chart(
        rate_points,
        lines.line_spec(rate_points, "year", y_title="Percent", x_title="Forecast year"),
        width="stretch",
        alt=f"{what} rates by forecast year",
    )


if view == "Summary":
    st.plotly_chart(
        charts.valuation_summary_figure(
            summary, price=market.price, cross_checks=cross_checks, theme=terminal.CHARTS
        ),
        width="stretch",
        alt="Dot per model at its value per share, with the share price as a dashed line",
    )
    labeled = summary.with_columns(
        pl.when(pl.col("model").is_in(list(cross_checks)))
        .then(pl.col("model").replace(charts.MODEL_LABELS) + " (cross-check)")
        .otherwise(pl.col("model").replace(charts.MODEL_LABELS))
        .alias("model")
    )
    st.dataframe(
        labeled,
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "value_per_share": st.column_config.NumberColumn("Value per share", format="dollar"),
            "upside_vs_price": st.column_config.NumberColumn("Upside", format="percent"),
        },
        hide_index=True,
        alt="Value per share and upside for each model",
    )
    st.caption(
        "Peer values apply the median multiple of the screen's passing names in the same "
        "sector and lens. The scenario target weights each scenario's FCFF Gordon value."
    )

elif view == "Projection":
    if insurer and result.residual_income_projection is not None:
        ri = result.residual_income
        st.markdown("**Residual income**")
        _projection_charts(
            result.residual_income_projection,
            {"earnings": "Earnings", "dividends": "Dividends", "residual_income": "Residual income"},
            {"roe": "ROE"},
            what="Residual income",
        )
        st.dataframe(
            result.residual_income_projection,
            column_config={
                "roe": PERCENT,
                "discount_factor": st.column_config.NumberColumn(format="%.4f"),
                **{
                    c: COMPACT
                    for c in (
                        "beginning_book",
                        "earnings",
                        "dividends",
                        "ending_book",
                        "equity_charge",
                        "residual_income",
                        "pv_residual_income",
                    )
                },
            },
            hide_index=True,
            alt="Residual income projection",
        )
        with st.container(horizontal=True):
            st.metric("Book value", charts.money(ri.book_value), border=True)
            st.metric("PV of residual income", charts.money(ri.pv_residual_income), border=True)
            st.metric("PV of the terminal", charts.money(ri.pv_terminal), border=True)
            st.metric("Equity value", charts.money(ri.value), border=True)
        st.markdown("**FCFF (cross-check)**")
    _projection_charts(
        result.projection,
        {"revenue": "Revenue", "ebit": "EBIT", "fcff": "FCFF"},
        {"revenue_growth": "Revenue growth", "ebit_margin": "EBIT margin"},
        what="FCFF projection",
    )
    st.dataframe(
        result.projection,
        column_config={
            **{
                c: PERCENT
                for c in ("revenue_growth", "ebit_margin", "tax_rate")
                if c in result.projection.columns
            },
            "discount_factor": st.column_config.NumberColumn(format="%.4f"),
            **{
                c: COMPACT
                for c in (
                    "revenue",
                    "ebit",
                    "nol_used",
                    "tax",
                    "nopat",
                    "nol_balance",
                    "depreciation",
                    "ebitda",
                    "capex",
                    "nwc_investment",
                    "reinvestment",
                    "fcff",
                    "pv_fcff",
                )
            },
        },
        hide_index=True,
        alt="Year-by-year FCFF projection at the slider assumptions",
    )
    f = result.fcff
    with st.container(horizontal=True):
        st.metric("PV of explicit FCFF", charts.money(f.pv_explicit), border=True)
        st.metric("PV of terminal (Gordon)", charts.money(f.pv_terminal_gordon), border=True)
        st.metric("Enterprise value", charts.money(f.enterprise_value_gordon), border=True)
        st.metric("Equity value", charts.money(f.equity_value_gordon), border=True)
        st.metric("Terminal share of EV", _pct(f.terminal_share_gordon, 0), border=True)
    with st.container(horizontal=True):
        st.metric("Implied exit EV/EBITDA", _times(f.implied_exit_multiple), border=True)
        st.metric("Value per share, exit multiple", _usd(f.per_share_exit), border=True)
        st.metric("Implied terminal growth", _pct(f.implied_terminal_growth, 2), border=True)
    if result.ddm_projection is not None and result.ddm is not None:
        with st.expander(f"Dividend discount ({result.ddm.model}): {_usd(result.ddm.value)}"):
            st.dataframe(result.ddm_projection, hide_index=True, alt="Dividend projection")

elif view == "Scenarios":
    if result.target is None:
        st.info("The file has no [scenarios.<name>] tables.", icon=":material/alt_route:")
    else:
        t = result.target
        with st.container(horizontal=True):
            st.metric(
                "Probability-weighted target",
                _usd(t.target),
                delta=f"{t.upside:+.0%} vs price",
                border=True,
            )
            st.metric("Lowest scenario", _usd(t.low), border=True)
            st.metric("Highest scenario", _usd(t.high), border=True)
        st.dataframe(
            result.scenarios,
            column_config={
                "probability": PERCENT,
                "value": st.column_config.NumberColumn("Value per share", format="dollar"),
                "upside": PERCENT,
                "contribution": DOLLAR,
            },
            hide_index=True,
            alt="Scenario values, probabilities and contributions to the target",
        )
        st.caption(
            "Each scenario re-runs the FCFF model with its overrides on top of the sliders; "
            "the growth and margin sliders also shift each scenario's own path."
        )
        with st.expander("Scenario overrides"):
            for name, s in result.config.scenarios.items():
                moved = ", ".join(
                    f"{k} = {[round(x, 4) for x in val] if isinstance(val, tuple) else round(val, 4)}"
                    for k, val in s.overrides.items()
                )
                st.markdown(f"**{name}** ({s.probability:.0%}): {moved or 'no overrides'}")

elif view == "Sensitivity":
    if not result.grids:
        st.info("The file has no [[grids]] tables.", icon=":material/grid_off:")
    else:
        names = list(result.grids)
        if st.session_state.get("valuation_grid") not in names:
            st.session_state["valuation_grid"] = names[0]
        name = st.selectbox("Grid", names, key="valuation_grid")
        spec = next(g for g in result.config.grids if g.name == name)
        row_field, col_field = spec.rows[0], spec.cols[0]
        base_cell = (
            live.grid_base(result.inputs, row_field),
            live.grid_base(result.inputs, col_field),
        )
        st.plotly_chart(
            charts.value_heatmap(
                result.grids[name],
                row_field=row_field,
                col_field=col_field,
                value="per_share",
                fmt=lambda x: f"${x:,.0f}",
                base=None if None in base_cell else base_cell,
                title=f"FCFF value per share by {charts.field_label(row_field)} and "
                f"{charts.field_label(col_field)}",
                current=market.price,
                theme=terminal.CHARTS,
            ),
            width="stretch",
            alt=f"Heatmap of the FCFF value per share over {row_field} and {col_field}",
        )
        st.caption(
            "Each cell re-runs the FCFF Gordon value per share with the two inputs at the "
            "cell's values and every other input at the sliders; a flat rate replaces a "
            f"per-year path. Red cells sit below the price of {_usd(market.price)}, teal "
            "above; the outlined cell is the one nearest the sliders. Grid values are fixed "
            "in the file, so recenter them there after a large change."
        )

elif view == "Peers":
    if peers is None:
        st.info("No screen outputs, so no peers.", icon=":material/groups:")
    else:
        st.caption(f"{peers.height} peers: the screen's passing names in the same sector and lens.")
        st.dataframe(
            peers,
            column_config={c: MULTIPLE for c in ("ev_ebitda", "ev_sales", "pe", "pb")},
            hide_index=True,
            alt="Peer companies and their multiples",
        )
        if result.peers is not None:
            st.dataframe(
                result.peers,
                column_config={
                    "metric_value": COMPACT,
                    **{c: MULTIPLE for c in ("peer_q1", "peer_median", "peer_q3")},
                    **{f"equity_value_{s}": COMPACT for s in ("low", "mid", "high")},
                    **{f"per_share_{s}": DOLLAR for s in ("low", "mid", "high")},
                },
                hide_index=True,
                alt="Company value at the peers' quartile multiples",
            )
            st.caption(
                "Low, mid and high apply the peers' first quartile, median and third "
                "quartile to the company's trailing metric from [multiples]."
            )

elif view == "Quality":
    if result.beneish is None:
        st.caption(
            "No [beneish.current] and [beneish.prior] tables in the file. Add them to score "
            "earnings quality with the Beneish M-score (methodology section on valuation models)."
        )
    else:
        b = result.beneish
        with st.container(horizontal=True):
            st.metric("M-score", "n/a" if b.m_score is None else f"{b.m_score:.2f}", border=True)
            st.metric("Model probability", _pct(b.probability), border=True)
            st.metric(
                "Flag at -1.78",
                "n/a" if b.flag is None else ("flagged" if b.flag else "clear"),
                border=True,
            )
            st.metric(
                "Flag at -2.22",
                "n/a"
                if b.flag_conservative is None
                else ("flagged" if b.flag_conservative else "clear"),
                border=True,
            )
        st.dataframe(
            b.components(),
            column_config={
                "value": st.column_config.NumberColumn(format="%.3f"),
                "coefficient": st.column_config.NumberColumn(format="%.3f"),
                "contribution": st.column_config.NumberColumn(format="%.3f"),
            },
            hide_index=True,
            alt="Beneish index values, coefficients and contributions",
        )
        st.caption(
            "The probability is a model score for ranking, not a calibrated likelihood: the "
            "probit was fitted on a sample that oversampled manipulators."
        )

elif view == "LBO" and result.lbo is not None:
    lbo = result.lbo
    with st.container(horizontal=True):
        st.metric("Equity IRR", _pct(lbo.irr), border=True)
        st.metric("Multiple of money", _times(lbo.multiple_of_money), border=True)
        st.metric("Entry EV", charts.money(lbo.entry_ev), border=True)
        st.metric("Exit EV", charts.money(lbo.exit_ev), border=True)
        st.metric("Exit equity", charts.money(lbo.exit_equity), border=True)
    if result.lbo_schedule is not None:
        st.dataframe(
            result.lbo_schedule,
            column_config={c: COMPACT for c in result.lbo_schedule.columns if c != "year"},
            hide_index=True,
            alt="LBO debt schedule",
        )
