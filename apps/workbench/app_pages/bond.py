"""Bond analysis over saved inputs; temporary controls and downloads share one BondRun.

Bond files live in ``workspace/bonds/``; ``just bond NAME --scaffold`` writes a template.
"""

from __future__ import annotations

import hashlib
from datetime import timedelta

import streamlit as st

import common
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.equity import terminal
from markets_workbench.fixed_income import charts, reporting
from markets_workbench.fixed_income.bond import price_from_yield


st.title("Bond analysis")
st.caption(
    "Saved bond inputs with temporary what-if controls. Quotes and cash components are per 100 face."
)
paths = common.bond_files()
if not paths:
    st.info(
        "No bond files yet. Create a template, fill its inputs and source notes, then rerun this page."
    )
    st.code("just bond NAME --scaffold\njust bond NAME --no-fred")
    st.stop()

by_name = {
    p.stem if sum(other.stem == p.stem for other in paths) == 1 else f"{p.stem} ({p.parent})": p
    for p in paths
}
if st.session_state.get("bond_name") not in by_name:
    st.session_state["bond_name"] = next(iter(by_name))
name = st.selectbox("Bond", list(by_name), key="bond_name")
path = by_name[name]
try:
    text = path.read_text(encoding="utf-8")
    defaults_path = path.parent / bc.DEFAULTS_FILENAME
    if not defaults_path.exists():
        defaults_path = bc.default_path()
    defaults_text = defaults_path.read_text(encoding="utf-8")
    cfg = bc.load_config(path, defaults_path=defaults_path)
    saved_price = (
        cfg.market.clean_price
        if cfg.market.clean_price is not None
        else price_from_yield(cfg.terms.bond, cfg.market.yield_, cfg.market.settlement).clean
    )
except (ValueError, OSError) as exc:
    st.error(f"Cannot load {path.name}: {exc}")
    st.stop()

loaded = hashlib.sha256(
    (str(path.resolve()) + "\0" + text + "\0" + defaults_text).encode()
).hexdigest()
defaults = {
    "bond_settlement": cfg.market.settlement,
    "bond_price": saved_price,
    "bond_horizon": round(cfg.horizon.years * 12),
}
st.session_state.setdefault("bond_use_fred", True)


def _reset() -> None:
    for key, value in defaults.items():
        st.session_state[key] = value


if st.session_state.get("_bond_loaded") != loaded:
    _reset()
    st.session_state["_bond_loaded"] = loaded
for key, value in defaults.items():
    st.session_state.setdefault(key, value)

st.button("Reset to saved inputs", on_click=_reset, key="bond_reset")
left, middle, right = st.columns(3)
with left:
    settlement = st.date_input(
        "Settlement", max_value=cfg.terms.bond.maturity - timedelta(days=1), key="bond_settlement"
    )
with middle:
    price = st.number_input(
        "Clean price per 100", min_value=0.001, step=0.001, format="%.3f", key="bond_price"
    )
with right:
    months = st.number_input("Horizon (months)", min_value=1, step=1, key="bond_horizon")
use_fred = st.toggle(
    "Use FRED data",
    key="bond_use_fred",
    help="File curves always take priority. Turning this off disables all FRED calls.",
)
if st.button("Refresh source data", key="bond_refresh"):
    common.bond_sources.clear()
    common.bond_issuer_scores.clear()

try:
    effective = bc.live_config(cfg, settlement=settlement, clean_price=price, horizon_months=months)
    par, oas = common.bond_sources(text, defaults_text, name, settlement, use_fred)
    scores, screen_warning = common.bond_issuer_scores()
    result = bc.run(effective, scores=scores, par_curve=par, oas_history=oas)
    files = reporting.output_files(result)
except (ValueError, OSError) as exc:
    st.error(f"These inputs do not solve: {exc}. Adjust the controls or fix the file.")
    st.stop()

if screen_warning:
    st.warning(screen_warning)

st.caption(
    f"Curve: {result.par_curve.as_of} ({result.par_curve.source}). Quote source: {result.config.market.price_source or 'see source notes'}."
)
if effective.overrides:
    st.info("What-if overrides: " + "; ".join(f"{k} = {v}" for k, v in effective.overrides))

st.subheader("Price, yield and risk")
st.dataframe(
    reporting.measure_display(result),
    hide_index=True,
    alt="Bond prices, yields, spreads, risk and horizon measures with units and sources",
)
st.caption(
    f"Worst redemption: {result.spreads.ytw_kind} {result.spreads.ytw_date}, yield {result.spreads.ytw:.2%}."
)
c1, c2 = st.columns(2)
with c1:
    st.plotly_chart(
        charts.price_yield(result, theme=terminal.CHARTS),
        key="bond_price_yield",
        alt="Clean price per 100 against annual maturity yield, with the displayed quote",
    )
with c2:
    st.plotly_chart(
        charts.scenario_heatmap(result, theme=terminal.CHARTS),
        key="bond_scenarios",
        alt="Horizon total return by Treasury-rate and spread shifts in basis points",
    )
st.dataframe(
    reporting.scenario_display(result),
    hide_index=True,
    alt="Scenario total returns; n/a cells are unsolved",
)
st.caption(
    "Callable horizons assume no exercise. Z-spread and curve risk hold maturity flows fixed; OAS is not computed. End duration and convexity are baseline aged risk for breakevens."
)

st.subheader("Issuer credit vs sector peers")
if result.issuer:
    st.caption(
        f"{result.issuer.name}: {result.issuer.sector or 'n/a'} / {result.issuer.lens or 'n/a'}, screen {result.issuer.as_of or 'n/a'}."
    )
    st.dataframe(
        result.issuer.comparison,
        hide_index=True,
        alt="Issuer credit factors compared with passing sector and lens peers",
    )
else:
    st.info(
        "Issuer comparisons unavailable: no matching optional screen row dated on or before settlement. Bond analysis remains available."
    )
if result.consistency is not None:
    st.dataframe(result.consistency, hide_index=True, alt="Indicative rating consistency checks")
st.caption("Rating grids are editable indicative comparisons, not agency ratings.")
st.subheader("Driver flags")
st.dataframe(result.flags(), hide_index=True, alt="Six neutral driver flags and their thresholds")
st.subheader("View")
st.write(effective.view.direction or "not set")
st.markdown(effective.view.thesis or "Thesis not set")
st.markdown(effective.view.risks or "Risks not set")
with st.expander("Sources and inputs"):
    st.code(reporting.effective_inputs(result), language="toml")
    st.caption(
        "ICE BofA OAS data and derived comparisons are labeled fred_restricted: keep them out "
        "of anything you share."
    )

st.subheader("Download displayed analysis")
stem = reporting.safe_name(result.config.name)
stamp = result.settlement.isoformat()
st.download_button(
    "Download Markdown",
    files[f"summary_{stamp}.md"],
    file_name=f"{stem}_summary_{stamp}.md",
    mime="text/markdown",
    on_click="ignore",
    key="bond_download_md",
)
st.download_button(
    "Download tables and inputs ZIP",
    reporting.zip_bytes(result),
    file_name=f"{stem}_{stamp}.zip",
    mime="application/zip",
    on_click="ignore",
    key="bond_download_zip",
)
st.caption(
    "Downloads use the displayed inputs, including temporary overrides. The saved bond file is not changed."
)
