"""Reverse DCF page: the growth, margin, or discount rate a market value implies.

Reads the configs in ``workspace/implied/`` and lets the assumptions be
moved live. All math is in :mod:`markets_workbench.equity.implied`; charts come from
:mod:`markets_workbench.equity.implied_charts` so the app and the HTML report agree.
"""

from __future__ import annotations

import tomllib
from dataclasses import replace
from pathlib import Path

import polars as pl
import streamlit as st

import common
from markets_workbench.equity import commitments as cm
from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import implied_report as report
from markets_workbench.equity import terminal

# Read from `common` on every run, so a test can point the page at a temporary folder.
CONTENT_DIR = common.CONTENT_DIR / "implied"
SOLVE_FIELDS = ("high_growth", "target_margin", "cost_of_capital", "sales_to_capital")
SOLVE_LABELS = {
    "high_growth": "growth in the high-growth phase",
    "target_margin": "target operating margin",
    "cost_of_capital": "cost of capital",
    "sales_to_capital": "sales to capital",
}

#: Non-widget session key that holds the funding view's state, so it survives a view
#: switch (Streamlit drops the keys of widgets a run does not draw).
FUNDING_STATE = "_funding"
#: Fields of an offering row; each is drawn as the widget ``fo_<id>_<field>``.
OFFERING_FIELDS = ("year", "amount", "basis", "discount", "price", "label")
BILLION = 1e9
#: Usual top of the funding view's rate sliders: one 0.0025 step below 1, the open upper
#: bound `FundingInputs` sets on a rate, so every rate the model accepts can be drawn.
RATE_TOP = 0.9975


def _md(text: str) -> str:
    """Config text for Streamlit Markdown, with dollar signs escaped so they stay literal."""
    return text.replace("$", "\\$")


def _offering_key(i: int, name: str) -> str:
    return f"fo_{i}_{name}"


def _funding_from_file(stem: str, file: fd.FundingInputs, price: float) -> dict:
    """The funding view's state as the config file sets it, in widget units: dollars in
    billions and discounts in percent. Offerings take ids 0, 1, ... in file order."""
    offerings = {
        i: {
            "year": int(o.year),
            "amount": o.amount / BILLION,
            "basis": o.basis,
            "discount": o.discount * 100,
            "price": float(o.price if o.price is not None else price),
            "label": o.label,
        }
        for i, o in enumerate(file.offerings)
    }
    return {
        "config": stem,
        "settings": {
            "f_minimum_cash": file.minimum_cash / BILLION,
            "f_debt_share": file.debt_share,
            "f_auto_discount": file.auto_discount,
            "f_cash_yield": file.cash_yield,
            "f_cost_of_debt": file.cost_of_debt,
            "f_issue_cost": file.issue_cost,
            "f_debt_cap": None if file.debt_cap is None else file.debt_cap / BILLION,
            "f_auto_fund": file.auto_fund,
        },
        "offerings": offerings,
        "next": len(offerings),
    }


def _restore(key: str, value: object) -> str:
    """Refill a funding widget's key from the saved state, just before the widget is drawn.

    Keys are only ever written in the run that draws their widget: a value written to a
    key whose widget is not drawn would outlive the widget's own state and come back stale
    after a view switch.
    """
    if key not in st.session_state:
        st.session_state[key] = value
    return key


def _held(key: str, saved: object) -> list[float]:
    """A funding widget's saved value and the value its key holds now, when it holds one:
    what the widget's bounds must contain. A number input whose value is outside its bounds
    falls back to its minimum without a word, and a slider stops the page."""
    return [float(v) for v in (saved, st.session_state.get(key)) if v is not None]


def _slider_top(key: str, usual: float) -> float:
    """Top of a funding slider: ``usual``, widened to hold the saved value (the file's until
    it is moved) and the slider's own, and never lowered while the funding state lives.

    A slider whose bounds change between runs is a new widget and comes back at its
    minimum, so a top that fell as the value moved down would lose the value. The top is
    kept in the state's ``tops``; Reset to the file and a change of config start a new
    state, and with it the file's values.
    """
    state = st.session_state[FUNDING_STATE]
    tops = state.setdefault("tops", {})
    tops[key] = max([usual, tops.get(key, usual), *_held(key, state["settings"][key])])
    return tops[key]


def _sync_funding() -> None:
    """Copy the widget values that exist now back into the saved state."""
    state = st.session_state[FUNDING_STATE]
    for key in state["settings"]:
        if key in st.session_state:
            state["settings"][key] = st.session_state[key]
    for i, row in state["offerings"].items():
        for name in OFFERING_FIELDS:
            key = _offering_key(i, name)
            if key in st.session_state:
                row[name] = st.session_state[key]


def _drop_funding_keys(state: dict) -> None:
    """Delete every widget key of the funding view, so the next draw refills it."""
    keys = list(state["settings"])
    keys += [_offering_key(i, name) for i in state["offerings"] for name in OFFERING_FIELDS]
    for key in keys:
        if key in st.session_state:
            del st.session_state[key]


def _add_offering(first_year: int, last_year: int, price: float) -> None:
    """New row after the last one's year, at fair value, with no amount until one is set."""
    _sync_funding()
    state = st.session_state[FUNDING_STATE]
    years = [int(row["year"]) for row in state["offerings"].values()]
    year = min(max(years) + 1, last_year) if years else first_year
    i = state["next"]
    state["next"] += 1
    state["offerings"][i] = {
        "year": year,
        "amount": 0.0,
        "basis": "model",
        "discount": 0.0,
        "price": price,
        "label": "",
    }


def _remove_offering(i: int) -> None:
    _sync_funding()
    state = st.session_state[FUNDING_STATE]
    for name in OFFERING_FIELDS:
        key = _offering_key(i, name)
        if key in st.session_state:
            del st.session_state[key]
    state["offerings"].pop(i, None)


def _reset_funding(stem: str, file: fd.FundingInputs, price: float) -> None:
    _drop_funding_keys(st.session_state[FUNDING_STATE])
    st.session_state[FUNDING_STATE] = _funding_from_file(stem, file, price)


def _funding_inputs(state: dict) -> tuple[fd.FundingInputs, list[str]]:
    """FundingInputs from the saved state, and a note for each row that was left out: a
    row with no amount raises nothing, and a row the model rejects is named."""
    settings = state["settings"]
    offerings, notes = [], []
    for n, row in enumerate(state["offerings"].values(), start=1):
        if not row["amount"] or row["amount"] <= 0:
            continue
        fixed = row["basis"] == "fixed"
        try:
            offerings.append(
                fd.Offering(
                    year=int(row["year"]),
                    amount=float(row["amount"]) * BILLION,
                    basis=row["basis"],
                    discount=0.0 if fixed else float(row["discount"]) / 100,
                    price=float(row["price"]) if fixed else None,
                    label=str(row["label"] or ""),
                )
            )
        except ValueError as exc:
            notes.append(f"Offering {n} is left out: {exc}.")
    cap = settings["f_debt_cap"]
    funding = fd.FundingInputs(
        minimum_cash=float(settings["f_minimum_cash"]) * BILLION,
        cash_yield=float(settings["f_cash_yield"]),
        cost_of_debt=float(settings["f_cost_of_debt"]),
        debt_share=float(settings["f_debt_share"]),
        debt_cap=None if cap is None else float(cap) * BILLION,
        auto_fund=bool(settings["f_auto_fund"]),
        auto_discount=float(settings["f_auto_discount"]),
        issue_cost=float(settings["f_issue_cost"]),
        offerings=tuple(offerings),
    )
    return funding, notes


def _load(path: str, price: float | None = None) -> report.ImpliedConfig:
    """Parse the config on every rerun: plain TOML, so edits show up at once.

    A file that does not load stops the page with its error in the main area, as the
    Valuation page does, instead of a traceback.
    """
    try:
        return report.load_config(Path(path), price=price)
    except (ValueError, KeyError, TypeError, tomllib.TOMLDecodeError) as exc:
        # The file's fault: KeyError is a missing table, TypeError a [base] missing an input.
        detail = f"missing {exc}" if isinstance(exc, KeyError) else str(exc)
        if path not in detail:
            detail = f"{Path(path).name}: {detail}"
        _problem.error(detail, icon=":material/error:")
        _problem.caption("Fix the file and rerun the page.")
        st.stop()


@st.cache_data(max_entries=256)
def _solve(inputs: im.DcfInputs, target: float, field: str) -> float | None:
    try:
        return im.solve(inputs, target_equity=target, field=field)
    except im.NoSolutionError:
        return None


@st.cache_data(max_entries=64)
def _grid(
    inputs: im.DcfInputs, target: float, solve_for: str, rows: tuple, cols: tuple
) -> pl.DataFrame:
    return im.implied_grid(
        inputs,
        target_equity=target,
        solve_for=solve_for,
        rows=(rows[0], list(rows[1])),
        cols=(cols[0], list(cols[1])),
    )


configs = sorted(CONTENT_DIR.glob("*.toml"))
if not configs:
    st.error(f"No configs found in {CONTENT_DIR}", icon=":material/folder_off:")
    st.stop()

# Where a config that does not load says why (`_load`), above the page's content.
_problem = st.container()

# Sidebar: which company, which market value, and the assumptions to move.
with st.sidebar:
    st.header("Company")
    chosen = st.selectbox("Config", configs, format_func=lambda p: p.stem.upper())
    cfg = _load(str(chosen))
    base = cfg.base
    price = None
    if base.shares:
        price = st.number_input(
            "Share price ($)",
            min_value=0.01,
            value=float(cfg.price or 100.0),
            step=1.0,
            help=f"Config price {cfg.price} on {cfg.price_date}" if cfg.price else None,
        )
        cfg = _load(str(chosen), price)
        base = cfg.base
    market_label = st.selectbox("Market value to back into", list(cfg.market))
    target = cfg.market[market_label]

    st.header("Assumptions")
    st.caption("Base values come from the config file; move them to see what changes.")

    defaults = {
        "a_target_margin": float(base.target_margin),
        "a_margin_years": int(base.margin_years),
        "a_cost_of_capital": float(base.cost_of_capital),
        "a_mature_coc": float(base.mature_cost_of_capital_value),
        "a_sales_to_capital": float(base.sales_to_capital),
        "a_high_growth": float(base.high_growth),
        "a_high_years": int(base.high_years),
        "a_terminal_growth": float(base.terminal_growth),
        "a_failure": float(base.failure_probability),
    }
    commitments = cfg.commitments
    if commitments is not None:
        defaults["a_conditional_weight"] = float(commitments.conditional_weight)
        defaults["a_compute_ratio"] = float(commitments.compute_ratio)

    def _reset() -> None:
        for k, v in defaults.items():
            st.session_state[k] = v

    # Sliders are keyed so a reset (or a change of company) can rewrite them.
    if st.session_state.get("_implied_config") != chosen.stem:
        _reset()
        st.session_state["_implied_config"] = chosen.stem
    # A visit to another page drops the slider keys but keeps `_implied_config`, so the
    # check above does not fire. Refill them from the config, or each slider would come
    # back at its minimum.
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    st.button(
        "Reset assumptions",
        icon=":material/restart_alt:",
        on_click=_reset,
        width="stretch",
        help="Back to the config file's values",
    )
    target_margin = st.slider(
        "Target operating margin",
        min_value=-0.20,
        max_value=0.60,
        step=0.005,
        format="%.3f",
        key="a_target_margin",
    )
    margin_years = st.slider(
        "Years to reach the target margin", 1, base.horizon, key="a_margin_years"
    )
    cost_of_capital = st.slider(
        "Cost of capital (years 1 to %d)" % base.high_years,
        min_value=0.05,
        max_value=0.20,
        step=0.0025,
        format="%.4f",
        key="a_cost_of_capital",
    )
    mature_coc = st.slider(
        "Mature cost of capital",
        min_value=0.05,
        max_value=0.15,
        step=0.0025,
        format="%.4f",
        key="a_mature_coc",
    )
    # A config that omits mature_cost_of_capital ties the mature rate to the cost of
    # capital (implied.DcfInputs). Keep that link, as the CLI report does, until the
    # slider is moved off the config value; otherwise grids and solves over the cost of
    # capital would hold the mature rate fixed.
    mature_linked = (
        base.mature_cost_of_capital is None and abs(mature_coc - defaults["a_mature_coc"]) < 1e-12
    )
    if mature_linked:
        st.caption("No mature rate in the config: it follows the cost of capital until moved.")
    sales_to_capital = st.slider(
        "Sales to capital", min_value=0.25, max_value=6.0, step=0.25, key="a_sales_to_capital"
    )
    high_growth = st.slider(
        "Growth in the high-growth phase",
        min_value=0.0,
        max_value=1.50,
        step=0.005,
        format="%.3f",
        key="a_high_growth",
        help="Annual revenue growth in each high-growth year, before the fade to "
        "terminal growth. The config value is a placeholder, not a forecast.",
    )
    # Filled once `live` exists: where this growth rate lands revenue by year 10.
    growth_note = st.empty()
    high_years = st.slider("High-growth years", 1, base.horizon, key="a_high_years")
    terminal_growth = st.slider(
        "Terminal growth",
        min_value=0.0,
        max_value=0.08,
        step=0.0025,
        format="%.4f",
        key="a_terminal_growth",
        help="Must stay below the mature cost of capital. Above the risk-free rate is "
        "aggressive for a perpetuity; pair it with a higher failure probability.",
    )
    failure = st.slider(
        "Probability of failure",
        min_value=0.0,
        max_value=0.90,
        step=0.01,
        key="a_failure",
    )
    c_weight = c_ratio = None
    if commitments is not None:
        st.subheader("Compute commitments")
        # Both levers span 0 to 1, the range the config and the engine accept, so any file
        # value sits inside them: a slider raises when its value is outside its bounds.
        c_weight = st.slider(
            "Share of conditional commitments counted",
            min_value=0.0,
            max_value=1.0,
            step=0.05,
            key="a_conditional_weight",
            help="The share counted of the dollars the filing says are subject to "
            "termination rights or unmet conditions. More weight commits more capacity, so "
            "it never raises value. The share is applied inside the take-or-pay test, so "
            "between 0 and 1 the cost it gives is a lower bound on the expected cost of "
            "conditional amounts that bind in full or not at all.",
        )
        c_ratio = st.slider(
            "Compute share of revenue (cost split)",
            min_value=0.0,
            max_value=1.0,
            step=0.005,
            format="%.3f",
            key="a_compute_ratio",
            help="Compute need is revenue times this share. The file's value is the latest "
            "reported quarter.",
        )
        st.caption(
            "The compute share splits a fixed cost total: with the target margin held, a "
            "higher share raises compute need, shrinks the take-or-pay shortfall and so "
            "raises value. It is not a unit-economics lever; to model worse unit economics, "
            "lower the target margin."
            + (
                ""
                if commitments.in_value
                else " The config sets in_value = false, so these feed the Commitments view only."
            )
        )
    solve_for = st.selectbox(
        "Solve for", SOLVE_FIELDS, format_func=lambda f: SOLVE_LABELS[f].capitalize()
    )
    st.caption(
        f"The solver replaces {SOLVE_LABELS[solve_for]} for the implied case. Its slider "
        'still sets the "your assumptions" scenario and is the starting point for '
        "root selection."
    )

# The commitment levers enter the value only when the config puts the schedule there
# (`in_value`, the default); otherwise they feed the Commitments view alone.
commitment_levers = (
    {"conditional_weight": c_weight, "compute_ratio": c_ratio} if base.carries_commitments else {}
)
try:
    live = replace(
        base,
        target_margin=target_margin,
        margin_years=margin_years,
        cost_of_capital=cost_of_capital,
        mature_cost_of_capital=None if mature_linked else mature_coc,
        sales_to_capital=sales_to_capital,
        high_growth=high_growth,
        high_years=high_years,
        terminal_growth=terminal_growth,
        failure_probability=failure,
        **commitment_levers,
    )
except ValueError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

forward = im.value(live)
growth_note.caption(
    f"At your assumptions: 10-year CAGR {forward.revenue_cagr:.1%}, year-10 revenue "
    f"{charts.money(forward.terminal_revenue)}."
)

st.subheader(f"{cfg.name} ({cfg.ticker})")
st.caption(
    f"Model structure after [Aswath Damodaran's approach]({report.DAMODARAN_URL}); "
    "implementation and extensions are the author's and not endorsed by him. "
    "See the Methodology page for sources, limits and disclosures."
)
st.caption(
    _md(
        f"Filing data as of {cfg.as_of}; base revenue {charts.money(base.revenue)} at a "
        f"{base.operating_margin:.1%} operating margin. Backing into {market_label} of "
        f"{charts.money(target)}."
    )
)

solved = _solve(live, target, solve_for)
if solved is None:
    st.warning(
        f"No {SOLVE_LABELS[solve_for]} inside the search bracket reproduces {charts.money(target)} "
        "with these assumptions. Move the other inputs.",
        icon=":material/search_off:",
    )
    implied_case = None
else:
    implied_case = replace(live, **{solve_for: solved})
    v = im.value(implied_case)
    with st.container(horizontal=True):
        st.metric(
            f"Implied {SOLVE_LABELS[solve_for]}",
            f"{solved:.1%}" if solve_for != "sales_to_capital" else f"{solved:.2f}",
            border=True,
        )
        st.metric("Implied 10-year revenue CAGR", f"{v.revenue_cagr:.1%}", border=True)
        st.metric("Implied year-10 revenue", charts.money(v.terminal_revenue), border=True)
        st.metric(
            "Value at your assumptions",
            charts.money(forward.equity_value),
            delta=f"{forward.equity_value / target - 1:+.0%} vs market",
            delta_description=f"at {live.high_growth:.0%} growth",
            border=True,
        )

view = st.segmented_control(
    "View",
    [
        "Scenarios",
        "Expected value",
        "Revenue paths",
        "Grid",
        "Regulation shock",
        "Projection",
        "Statements",
        "Commitments",
        "Funding and dilution",
    ],
    default="Scenarios",
    label_visibility="collapsed",
)

your_assumptions = {
    k: getattr(live, k)
    for k in (
        "high_growth",
        "target_margin",
        "margin_years",
        "cost_of_capital",
        "mature_cost_of_capital",
        "sales_to_capital",
        "high_years",
        "terminal_growth",
        "failure_probability",
        *commitment_levers,
    )
}
scenario_inputs = dict(cfg.scenarios)
if implied_case is not None:
    # The headline case: every slider as set, with the solved input swapped in. The
    # solved value alone would run on the config's other inputs instead.
    scenario_inputs[f"implied at {market_label}"] = {**your_assumptions, solve_for: solved}
scenario_inputs["your assumptions"] = your_assumptions

if view == "Scenarios":
    table = im.scenario_table(base, scenario_inputs)
    st.plotly_chart(
        charts.scenario_ladder_figure(
            table, market=cfg.market, title="Scenario equity values", theme=terminal.CHARTS
        ),
        width="stretch",
        alt="Dot per scenario on an equity-value axis with market values as dashed lines",
    )
    with st.expander("Scenario table"):
        st.dataframe(
            table.select(
                "scenario",
                "high_growth",
                "high_years",
                "target_margin",
                "sales_to_capital",
                "cost_of_capital",
                "failure_probability",
                *commitment_levers,
                "terminal_revenue",
                "revenue_cagr",
                "equity_value",
                "per_share",
            ),
            column_config={
                "conditional_weight": st.column_config.NumberColumn(
                    "Conditional counted", format="percent"
                ),
                "compute_ratio": st.column_config.NumberColumn("Compute share", format="percent"),
                "high_growth": st.column_config.NumberColumn("Growth", format="percent"),
                "target_margin": st.column_config.NumberColumn("Target margin", format="percent"),
                "cost_of_capital": st.column_config.NumberColumn("Cost of capital", format="percent"),
                "failure_probability": st.column_config.NumberColumn("P(failure)", format="percent"),
                "revenue_cagr": st.column_config.NumberColumn("10y CAGR", format="percent"),
                "terminal_revenue": st.column_config.NumberColumn(
                    "Year-10 revenue", format="compact"
                ),
                "equity_value": st.column_config.NumberColumn("Equity value", format="compact"),
                "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
            },
            alt="Scenario inputs and valuation outputs",
        )

elif view == "Revenue paths":
    groups = [scenario_inputs]
    if len(scenario_inputs) > charts.MAX_SERIES:
        named = {k: v for k, v in scenario_inputs.items() if k in cfg.scenarios}
        rest = {k: v for k, v in scenario_inputs.items() if k not in cfg.scenarios}
        first = next(iter(named), None)
        if first is not None:
            rest = {first: named[first], **rest}
        groups = [named, rest]
    for group in groups:
        st.plotly_chart(
            charts.revenue_path_figure(base, group, title="Revenue by year", theme=terminal.CHARTS),
            width="stretch",
            alt="Revenue paths by scenario, year 0 to 10",
        )

elif view == "Grid":
    if not cfg.grids:
        st.info("The config has no [[grids]] section.", icon=":material/grid_off:")
    for spec in cfg.grids:
        rf, cf = spec["rows"]["field"], spec["cols"]["field"]
        if solve_for in (rf, cf):
            st.caption(f"Skipping the {rf} x {cf} grid: it already varies {SOLVE_LABELS[solve_for]}.")
            continue
        frame = _grid(
            live,
            target,
            solve_for,
            (rf, tuple(float(v) for v in spec["rows"]["values"])),
            (cf, tuple(float(v) for v in spec["cols"]["values"])),
        )
        value_col = "revenue_cagr" if solve_for == "high_growth" else solve_for
        st.plotly_chart(
            charts.implied_growth_heatmap(
                frame,
                row_field=rf,
                col_field=cf,
                value=value_col,
                base=(getattr(live, rf), getattr(live, cf)),
                title=f"{SOLVE_LABELS[solve_for].capitalize()} implied by {market_label}",
                theme=terminal.CHARTS,
            ),
            width="stretch",
            alt=f"Heatmap of the implied {SOLVE_LABELS[solve_for]} over {rf} and {cf}",
        )

elif view == "Regulation shock":
    if cfg.tree is None:
        st.info("The config has no [regulation] section.", icon=":material/gavel:")
    else:
        tree0 = cfg.tree
        names = list(tree0.branches)
        when = f"year {tree0.event_year}"
        if cfg.base_year:
            when += f" ({cfg.base_year + tree0.event_year})"
        st.caption(
            f"One event in {when}. Branch changes (growth, margin, cost of capital deltas and "
            "any input overrides) come from the config; the probabilities can be moved here."
        )
        with st.container(horizontal=True, vertical_alignment="bottom"):
            p_event = st.slider(
                "Probability the event happens",
                0.0,
                1.0,
                float(tree0.probability),
                0.05,
                key="t_p_event",
            )
            if len(names) == 2:
                q_first = st.slider(
                    f"Given an event, probability of '{names[0]}'",
                    0.0,
                    1.0,
                    float(tree0.branches[names[0]][0]),
                    0.05,
                    key="t_q_first",
                )
                branches = {
                    names[0]: (q_first, tree0.branches[names[0]][1]),
                    names[1]: (1 - q_first, tree0.branches[names[1]][1]),
                }
            else:
                branches = tree0.branches
        tree = im.EventTree(event_year=tree0.event_year, probability=p_event, branches=branches)
        table = im.event_tree_table(live, tree)
        weighted = table.row(-1, named=True)["equity_value"]
        try:
            g_tree = im.solve(
                live,
                target_equity=target,
                field="high_growth",
                objective=lambda i: im.weighted_equity(i, tree),
            )
        except im.NoSolutionError:
            g_tree = None
        with st.container(horizontal=True):
            st.metric("Probability-weighted equity", charts.money(weighted), border=True)
            st.metric(
                f"Gap to {market_label}",
                f"{weighted / target - 1:+.0%}",
                border=True,
            )
            st.metric(
                "Growth the price implies with the tree counted",
                "no solution" if g_tree is None else f"{g_tree:.1%}",
                delta=None
                if g_tree is None or solved is None or solve_for != "high_growth"
                else f"{g_tree - solved:+.1%} vs no tree",
                border=True,
            )
        st.plotly_chart(
            charts.scenario_ladder_figure(
                table,
                market=cfg.market,
                title="Outcomes and the probability-weighted value",
                theme=terminal.CHARTS,
            ),
            width="stretch",
            alt="Dot per outcome on an equity-value axis with market values as dashed lines",
        )
        st.dataframe(
            table,
            column_config={
                "probability": st.column_config.NumberColumn("Probability", format="percent"),
                "equity_value": st.column_config.NumberColumn("Equity value", format="compact"),
                "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
                "terminal_revenue": st.column_config.NumberColumn(
                    "Year-10 revenue", format="compact"
                ),
                "revenue_cagr": st.column_config.NumberColumn("10y CAGR", format="percent"),
                "terminal_margin": st.column_config.NumberColumn("Year-10 margin", format="percent"),
                "target_margin": None,
            },
            hide_index=True,
            alt="Event-tree outcomes with probabilities and values",
        )
        with st.expander("Branch definitions"):
            for name, (q, overrides) in tree.branches.items():
                st.markdown(f"**{name}** (conditional probability {q:.0%}): `{overrides}`")

elif view == "Expected value":
    st.caption(
        "Weight each named scenario; weights are normalized to 100%. The expected value is the "
        "weighted average of the scenario equity values, each run on your current assumptions "
        "plus its own overrides. Each scenario already carries its own failure probability, so "
        "no separate failure scenario is weighted."
    )
    file_weights = cfg.weights or {}
    file_pct = {name: float(file_weights.get(name, 0.0)) * 100 for name in cfg.scenarios}
    # Streamlit drops the keys of widgets a run does not draw, so the weight inputs lose
    # their values while another view shows. The weights live in a plain key, `_weights`,
    # which restores the inputs on entry and takes their values back after they render.
    saved = st.session_state.get("_weights")
    if saved is None or saved["config"] != chosen.stem:
        saved = {"config": chosen.stem, "values": dict(file_pct)}
        for name, pct in file_pct.items():
            st.session_state[f"w_{name}"] = pct
    for name in cfg.scenarios:
        if f"w_{name}" not in st.session_state:
            st.session_state[f"w_{name}"] = saved["values"].get(name, file_pct[name])

    def _reset_weights() -> None:
        st.session_state["_weights"] = {"config": chosen.stem, "values": dict(file_pct)}
        for name, pct in file_pct.items():
            st.session_state[f"w_{name}"] = pct

    with st.container(border=True):
        cols = st.columns(min(4, max(1, len(cfg.scenarios))))
        for i, name in enumerate(cfg.scenarios):
            description = cfg.scenario_notes.get(name, {}).get("description")
            with cols[i % len(cols)]:
                st.number_input(
                    name,
                    min_value=0.0,
                    max_value=100.0,
                    step=5.0,
                    key=f"w_{name}",
                    format="%.0f",
                    help=None if description is None else _md(description),
                )
        st.button(
            "Reset weights",
            icon=":material/restart_alt:",
            on_click=_reset_weights,
            help="Back to the config file's weights",
        )
    weights = {name: float(st.session_state[f"w_{name}"]) for name in cfg.scenarios}
    st.session_state["_weights"] = {"config": chosen.stem, "values": dict(weights)}
    live_overrides = dict(scenario_inputs["your assumptions"])
    live_scenarios = {name: {**live_overrides, **ov} for name, ov in cfg.scenarios.items()}
    if sum(weights.values()) <= 0:
        st.warning("Give at least one scenario a positive weight.", icon=":material/balance:")
    else:
        table = im.weighted_scenarios(base, live_scenarios, weights)
        expected = table.row(-1, named=True)
        try:
            g_w = im.solve(
                live,
                target_equity=target,
                field="high_growth",
                objective=lambda i: im.weighted_scenario_equity(
                    i, live_scenarios, weights, shift_from=live
                ),
            )
        except (im.NoSolutionError, ValueError):
            g_w = None
        with st.container(horizontal=True):
            st.metric("Expected equity value", charts.money(expected["equity_value"]), border=True)
            st.metric(
                "Expected per share",
                "n/a" if expected["per_share"] is None else f"${expected['per_share']:,.2f}",
                border=True,
            )
            st.metric(
                f"Gap to {market_label}",
                f"{expected['equity_value'] / target - 1:+.0%}",
                border=True,
            )
            st.metric(
                "Growth the price implies against the expected value",
                "no solution" if g_w is None else f"{g_w:.1%}",
                border=True,
            )
        st.plotly_chart(
            charts.scenario_ladder_figure(
                table,
                market=cfg.market,
                title="Scenario values and their weighted average",
                theme=terminal.CHARTS,
            ),
            width="stretch",
            alt="Dot per scenario with the expected value as the last row and market values as dashed lines",
        )
        st.dataframe(
            table,
            column_config={
                "probability": st.column_config.NumberColumn("Weight", format="percent"),
                "equity_value": st.column_config.NumberColumn("Equity value", format="compact"),
                "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
                "terminal_revenue": st.column_config.NumberColumn(
                    "Year-10 revenue", format="compact"
                ),
                "revenue_cagr": st.column_config.NumberColumn("10y CAGR", format="percent"),
                "terminal_margin": st.column_config.NumberColumn("Year-10 margin", format="percent"),
                "target_margin": None,
            },
            hide_index=True,
            alt="Weighted scenario table",
        )
        st.plotly_chart(
            charts.scenario_distribution_figure(
                table,
                market=cfg.market,
                title="Weight by scenario equity value",
                theme=terminal.CHARTS,
            ),
            width="stretch",
            alt="Bar per scenario at its equity value, as tall as its weight, with the expected "
            "value as a dotted line and market values as dashed lines",
        )
        st.caption(
            "The weighted scenarios read as a discrete distribution. Quantiles are lower "
            "quantiles: the smallest scenario value whose cumulative weight reaches 10%, 50% or "
            "90%. The standard deviation is taken around the weighted mean. Each P(above) row "
            "is the weight of the scenarios worth more than that market value. The regulation "
            "tree is not part of this set."
        )
        st.dataframe(
            im.scenario_distribution(table, market=cfg.market),
            column_config={
                "statistic": st.column_config.TextColumn("Statistic"),
                "equity_value": st.column_config.NumberColumn("Equity value", format="compact"),
                "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
                "probability": st.column_config.NumberColumn("Probability", format="percent"),
            },
            hide_index=True,
            alt="Distribution statistics of the weighted scenarios",
        )
    with st.expander("Scenario definitions"):
        for name, overrides in cfg.scenarios.items():
            note = cfg.scenario_notes.get(name, {})
            description = note.get("description")
            st.markdown(
                f"**{name}**: "
                + ("no description in the config." if description is None else _md(description))
            )
            if "source" in note:
                st.caption(f"Source: {_md(note['source'])}")
            st.caption(
                f"Overrides on the base inputs: `{overrides}`"
                if overrides
                else "No overrides: the base inputs as they stand."
            )

elif view == "Projection":
    case = implied_case if implied_case is not None else live
    st.caption(
        (
            "Year-by-year projection at the implied case"
            if implied_case is not None
            else "Year-by-year projection at your assumptions"
        )
        + (
            ". The margin is the full-use target path; EBIT is net of the take-or-pay "
            "shortfall, which the Statements view breaks out."
            if case.carries_commitments
            else ""
        )
    )
    proj = im.project(case)
    st.dataframe(
        proj,
        column_config={
            "growth": st.column_config.NumberColumn(format="percent"),
            "margin": st.column_config.NumberColumn(format="percent"),
            "cost_of_capital": st.column_config.NumberColumn(format="percent"),
            "discount_factor": st.column_config.NumberColumn(format="%.4f"),
            **{
                c: st.column_config.NumberColumn(format="compact")
                for c in (
                    "revenue",
                    "ebit",
                    "nol_used",
                    "tax",
                    "nopat",
                    "reinvestment",
                    "fcff",
                    "pv_fcff",
                )
            },
        },
        hide_index=True,
        alt="Projection table",
    )
    val = im.value(case)
    with st.container(horizontal=True):
        st.metric("PV of cash flows", charts.money(val.pv_fcff), border=True)
        st.metric("PV of terminal value", charts.money(val.pv_terminal), border=True)
        if case.carries_commitments:
            st.metric(
                "PV of shortfalls after year %d" % case.horizon,
                charts.money(-val.pv_tail_shortfall),
                border=True,
                help="After tax; deducted before the failure haircut.",
            )
        st.metric("After failure haircut", charts.money(val.failure_adjusted_value), border=True)
        st.metric("Equity value", charts.money(val.equity_value), border=True)

elif view == "Statements":
    if commitments is None:
        st.info("The config has no [commitments] section.", icon=":material/receipt_long:")
    elif not live.carries_commitments:
        st.info(
            "The [commitments] table sets in_value = false, so the commitments stay out of the "
            "value. The Commitments view sets them beside the revenue path.",
            icon=":material/receipt_long:",
        )
    else:
        case = implied_case if implied_case is not None else live
        st.caption(
            (
                "Operating lines at the implied case. "
                if implied_case is not None
                else "Operating lines at your assumptions. "
            )
            + "The target margin is the margin when committed capacity is used. Compute need "
            "is revenue times the compute share; committed spend above it is a take-or-pay "
            "shortfall charged against operating income. Other operating costs are the rest "
            "of the full-use cost total."
        )
        statement = im.statements(case)
        val = im.value(case)
        without = im.value(replace(case, committed_firm=(), committed_conditional=()))
        overlay = cm.overlay(case, commitments.schedule)
        with st.container(horizontal=True):
            st.metric(
                "Shortfall, years 1 to %d" % case.horizon,
                charts.money(statement.get_column("shortfall").sum()),
                border=True,
                help="Committed spend above compute need, before tax.",
            )
            st.metric(
                "PV of shortfalls after year %d" % case.horizon,
                charts.money(val.pv_tail_shortfall),
                border=True,
                help="After tax, deducted from operating value. The terminal value stays on "
                "the full-use margin.",
            )
            st.metric(
                "Equity value",
                charts.money(val.equity_value),
                delta=charts.money(val.equity_value - without.equity_value),
                delta_description="vs commitments out of the value",
                border=True,
            )
        st.plotly_chart(
            charts.commitments_figure(overlay, theme=terminal.CHARTS),
            width="stretch",
            alt="Committed compute by calendar year against the compute the revenue path needs",
        )
        base_year = commitments.schedule.base_year
        st.dataframe(
            statement.with_columns((pl.col("year") + base_year).alias("calendar_year")).select(
                "calendar_year", pl.exclude("calendar_year")
            ),
            column_config={
                "calendar_year": st.column_config.NumberColumn("calendar year", format="%d"),
                "capped": st.column_config.CheckboxColumn("capped"),
                **{
                    c: st.column_config.NumberColumn(format="compact")
                    for c in (
                        "revenue",
                        "compute_need",
                        "committed",
                        "compute_cost",
                        "shortfall",
                        "other_costs",
                        "ebit",
                        "tax",
                        "nopat",
                        "reinvestment",
                        "committed_capital",
                        "reinvestment_floor",
                        "fcff",
                    )
                },
            },
            hide_index=True,
            alt="Operating statement by year: revenue, compute need, committed and other costs",
        )
        if statement.get_column("reinvestment_floor").sum() > 0:
            st.caption(_md(" ".join(report.floor_lines(case, base_year=base_year))))
        capped = statement.filter(pl.col("capped")).get_column("year").to_list()
        if capped:
            st.warning(
                "Compute need was capped at the cost total the target margin leaves in "
                + ", ".join(str(base_year + t) for t in capped)
                + ": the compute share and the margin together exceed revenue there.",
                icon=":material/flag:",
            )
        else:
            st.caption("No year needed more compute than the target margin leaves room for.")
        if commitments.discount_rate is None:
            st.caption(
                "Set discount_rate in [commitments] to compare equity with the commitments "
                "valued as debt."
            )
        else:
            claim = im.commitment_claim(case, discount_rate=commitments.discount_rate)
            st.markdown("**Commitments as debt**")
            st.caption(
                "The committed operating payments, firm plus weighted conditional over the "
                "whole schedule, valued inside operating costs at the model's cost of capital "
                f"and as a claim ahead of equity at {commitments.discount_rate:.1%}. Taxes are "
                "the same in both rows. The debt row applies the failure haircut before "
                "deducting the claim, so it pays the claim in full under failure."
            )
            st.dataframe(
                report.claim_table(
                    claim, discount_rate=commitments.discount_rate, shares=case.shares
                ),
                column_config={
                    "treatment": st.column_config.TextColumn("Commitments"),
                    "discounted_at": st.column_config.TextColumn("Discounted at"),
                    "pv_committed": st.column_config.NumberColumn(
                        "PV of committed payments", format="compact"
                    ),
                    "equity_value": st.column_config.NumberColumn("Equity value", format="compact"),
                    "per_share": st.column_config.NumberColumn("Per share", format="dollar"),
                    "equity_change": st.column_config.NumberColumn(
                        "Change in equity", format="compact"
                    ),
                    "rate_effect": st.column_config.NumberColumn("From the rate", format="compact"),
                    "failure_effect": st.column_config.NumberColumn("From failure", format="compact"),
                },
                hide_index=True,
                alt="Equity with the commitments inside operating costs and valued as debt, "
                "with the change split into the effect of the rate and of failure",
            )
            for line in report.claim_lines(claim, case, commitments):
                st.caption(line)

elif view == "Commitments":
    if commitments is None:
        st.info("The config has no [commitments] section.", icon=":material/receipt_long:")
    else:
        in_value = live.carries_commitments
        st.caption(
            "Committed compute and lease payments from the filing, set beside the compute "
            "your revenue path needs. "
            + (
                "The shortfall is inside every value on this page; the Statements view shows "
                "the operating lines. "
                if in_value
                else "Nothing here changes a value on this page: the config sets in_value = "
                "false, so the commitments sit inside the margin. "
            )
            + "The sidebar sets the weight and the compute share. Rows the research file marks "
            "assumed have no filed years."
        )
        if in_value:
            overlay = cm.overlay(live, commitments.schedule)
        else:
            overlay = cm.overlay(
                live,
                commitments.schedule,
                compute_ratio=c_ratio,
                target_compute_ratio=commitments.target_compute_ratio,
                conditional_weight=c_weight,
            )
        low = overlay.sort("cumulative_cash").row(0, named=True)
        with st.container(horizontal=True):
            st.metric(
                "Committed, years 1 to %d" % live.horizon,
                charts.money(overlay.get_column("committed").sum()),
                border=True,
            )
            st.metric(
                "Compute the path needs",
                charts.money(overlay.get_column("compute_need").sum()),
                border=True,
            )
            st.metric(
                "Committed above need",
                charts.money(overlay.get_column("shortfall").sum()),
                border=True,
                help="Capacity paid for under take-or-pay terms and not used by the revenue "
                "path, before tax.",
            )
            st.metric(
                "Lowest cash after the shortfall",
                charts.money(low["cumulative_cash"]),
                delta=f"in {low['calendar_year']}",
                delta_color="off",
                border=True,
                help=(
                    "Opening cash plus free cash flow to date, which carries the shortfall after tax."
                    if in_value
                    else "Opening cash plus free cash flow to date less the shortfall to date."
                ),
            )
        st.plotly_chart(
            charts.commitments_figure(overlay, theme=terminal.CHARTS),
            width="stretch",
            alt="Committed compute by calendar year against the compute the revenue path needs",
        )
        st.dataframe(
            overlay,
            column_config={
                "calendar_year": st.column_config.NumberColumn("calendar year", format="%d"),
                "compute_ratio": st.column_config.NumberColumn(format="percent"),
                **{
                    c: st.column_config.NumberColumn(format="compact")
                    for c in (
                        "revenue",
                        "compute_need",
                        "committed_firm",
                        "committed_conditional",
                        "committed",
                        "shortfall",
                        "fcff",
                        "cumulative_cash",
                    )
                },
            },
            hide_index=True,
            alt="Commitments overlay table",
        )
        sched = commitments.schedule
        stub = sched.stub_firm + sched.stub_conditional + sched.stub_capital
        st.caption(
            _md(
                f"{charts.money(stub)} of the schedule falls in {sched.base_year} or earlier and "
                f"is outside the projection. Finance leases are left out of the comparison"
                + (
                    "; they floor reinvestment instead, which the Statements view shows."
                    if live.committed_capital
                    else "."
                )
            )
        )
        with st.expander("Schedule rows from the research file"):
            st.dataframe(commitments.rows, hide_index=True, alt="Commitment rows as filed")

elif view == "Funding and dilution":
    funding_file = cfg.funding
    if not base.shares:
        st.info(
            "The config sets no share count ([base] shares), so dilution cannot be counted.",
            icon=":material/account_balance:",
        )
    elif funding_file is None or cfg.base_year is None:
        st.info("The config has no [funding] section.", icon=":material/account_balance:")
    else:
        stem = chosen.stem
        default_price = float(cfg.price or 1.0)
        first_year, last_year = cfg.base_year + 1, cfg.base_year + live.horizon
        # The settings and offerings live in a plain key, `_funding`, keyed by config: it
        # refills each widget just before it is drawn, takes the values back after they
        # render, and is what the add, remove and reset buttons change.
        saved = st.session_state.get(FUNDING_STATE)
        if saved is None or saved["config"] != stem:
            if saved is not None:
                _drop_funding_keys(saved)
            saved = _funding_from_file(stem, funding_file, default_price)
            st.session_state[FUNDING_STATE] = saved
        settings = saved["settings"]

        st.caption(
            "Year by year: cash after free cash flow and interest, the borrowing and offerings "
            "that keep it at the minimum, and what they do to the share count. Today's equity "
            "value never changes here. The view runs on the sidebar assumptions."
        )
        cases = {"your assumptions": live}
        if implied_case is not None:
            cases[f"implied at {market_label}"] = implied_case
        for name, overrides in cfg.scenarios.items():
            try:
                cases[name] = replace(base, **{**your_assumptions, **overrides})
            except ValueError:
                continue  # the scenario's overrides do not fit these assumptions
        if st.session_state.get("f_case") not in cases:
            st.session_state.pop("f_case", None)
        case_name = st.selectbox(
            "Case",
            list(cases),
            key="f_case",
            help="Your assumptions, the price-implied case, or a named scenario on top of "
            "your assumptions, as in the Expected value view.",
        )
        case = cases[case_name]

        # Each widget's range holds every value FundingInputs accepts (rates to one step
        # below 1, the debt share to 1) and is widened to hold the saved and drawn values,
        # so a file value outside the usual range neither stops the page nor is reset.
        with st.container(border=True):
            st.markdown("**Funding settings**")
            left, middle, right = st.columns(3)
            with left:
                st.slider(
                    "Minimum cash ($B)",
                    min_value=0.0,
                    max_value=_slider_top("f_minimum_cash", 50.0),
                    step=0.5,
                    key=_restore("f_minimum_cash", settings["f_minimum_cash"]),
                    help="Year-end cash to keep. The file's value is the filing's covenant.",
                )
                st.slider(
                    "Debt share of a gap",
                    min_value=0.0,
                    max_value=1.0,
                    step=0.05,
                    key=_restore("f_debt_share", settings["f_debt_share"]),
                    help="The rest of a gap is raised in an automatic offering.",
                )
                st.number_input(
                    "Debt cap ($B)",
                    min_value=0.0,
                    value=None,
                    step=1.0,
                    key=_restore("f_debt_cap", settings["f_debt_cap"]),
                    placeholder="No cap",
                    help="Most total debt may reach; empty for no cap.",
                )
            with middle:
                st.slider(
                    "Discount on automatic offerings",
                    min_value=0.0,
                    max_value=_slider_top("f_auto_discount", 0.99),
                    step=0.01,
                    key=_restore("f_auto_discount", settings["f_auto_discount"]),
                    help="Below fair value, new holders gain what existing holders lose.",
                )
                st.slider(
                    "Issue cost (share of gross proceeds)",
                    min_value=0.0,
                    max_value=_slider_top("f_issue_cost", RATE_TOP),
                    step=0.0025,
                    format="%.4f",
                    key=_restore("f_issue_cost", settings["f_issue_cost"]),
                )
                st.toggle(
                    "Fund gaps automatically",
                    key=_restore("f_auto_fund", settings["f_auto_fund"]),
                    help="Off: a gap is reported and cash may fall below the minimum.",
                )
            with right:
                st.slider(
                    "Cash yield (pre-tax)",
                    min_value=0.0,
                    max_value=_slider_top("f_cash_yield", RATE_TOP),
                    step=0.0025,
                    format="%.4f",
                    key=_restore("f_cash_yield", settings["f_cash_yield"]),
                    help="A placeholder, not a neutral setting: zero is the conservative end. "
                    "The plan values cash as the model does only where cash earns the cost of "
                    "capital after tax.",
                )
                st.slider(
                    "Cost of debt (pre-tax)",
                    min_value=0.0,
                    max_value=_slider_top("f_cost_of_debt", RATE_TOP),
                    step=0.0025,
                    format="%.4f",
                    key=_restore("f_cost_of_debt", settings["f_cost_of_debt"]),
                    help="Zero with a positive debt share makes borrowing free.",
                )
            st.button(
                "Reset to the file",
                icon=":material/restart_alt:",
                on_click=_reset_funding,
                args=(stem, funding_file, default_price),
                help="Back to the [funding] table's settings and offerings",
            )

        with st.container(border=True):
            st.markdown("**Offerings set by hand**")
            if not saved["offerings"]:
                st.caption("None yet. An offering with no amount raises nothing.")
            for n, (i, row) in enumerate(list(saved["offerings"].items()), start=1):
                with st.container(horizontal=True, vertical_alignment="bottom"):
                    # a saved year outside the projection stays, and the plan says so
                    years = _held(_offering_key(i, "year"), row["year"])
                    st.number_input(
                        f"Year ({n})",
                        min_value=int(min(first_year, *years)),
                        max_value=int(max(last_year, *years)),
                        step=1,
                        key=_restore(_offering_key(i, "year"), row["year"]),
                    )
                    st.number_input(
                        "Amount ($B)",
                        min_value=0.0,
                        step=5.0,
                        key=_restore(_offering_key(i, "amount"), row["amount"]),
                    )
                    st.selectbox(
                        "Price",
                        fd.BASES,
                        format_func={"model": "Fair value", "fixed": "Fixed price"}.get,
                        key=_restore(_offering_key(i, "basis"), row["basis"]),
                    )
                    if st.session_state[_offering_key(i, "basis")] == "fixed":
                        # any positive price, as the model takes
                        prices = _held(_offering_key(i, "price"), row["price"])
                        st.number_input(
                            "Price per share ($)",
                            min_value=min(0.01, *prices),
                            step=1.0,
                            key=_restore(_offering_key(i, "price"), row["price"]),
                        )
                    else:
                        # up to just under 100%, as the model takes
                        discounts = _held(_offering_key(i, "discount"), row["discount"])
                        st.number_input(
                            "Discount (%)",
                            min_value=0.0,
                            max_value=max(99.0, *discounts),
                            step=1.0,
                            key=_restore(_offering_key(i, "discount"), row["discount"]),
                        )
                    st.text_input("Label", key=_restore(_offering_key(i, "label"), row["label"]))
                    st.button(
                        "Remove",
                        key=f"fo_{i}_remove",
                        icon=":material/delete:",
                        on_click=_remove_offering,
                        args=(i,),
                    )
            st.button(
                "Add offering",
                icon=":material/add:",
                on_click=_add_offering,
                args=(first_year, last_year, default_price),
            )
        _sync_funding()
        # the settings are checked with the plan, so a combination the model rejects shows
        # as an error on the page rather than stopping it
        try:
            funding, notes = _funding_inputs(st.session_state[FUNDING_STATE])
            plan = fd.funding_plan(case, funding, base_year=cfg.base_year, price=cfg.price)
        except ValueError as exc:
            st.error(_md(str(exc)), icon=":material/error:")
            st.stop()
        for note in notes:
            st.warning(_md(note), icon=":material/error:")
        s = plan.summary
        today, after = s.value_per_share_today, s.value_per_share_after_terms
        if funding.borrows_free:
            st.warning(_md(fd.FREE_DEBT_NOTE), icon=":material/warning:")
        with st.container(horizontal=True):
            st.metric("Value per share today", f"${today:,.2f}", border=True)
            st.metric(
                "After the issuance terms",
                "n/a" if after is None else f"${after:,.2f}",
                # a change from a value that is not positive means nothing (and from zero
                # divides by zero)
                delta=None if after is None or today <= 0 else f"{after / today - 1:+.1%}",
                border=True,
                help="Today's value per share restated for the offerings' terms: discounts, "
                "prices below fair value and fees.",
            )
            st.metric(
                "Cost to today's holders",
                "n/a" if s.cost_to_holders_today is None else charts.money(s.cost_to_holders_today),
                border=True,
                help=_md(
                    "Shares today x (value per share today - value per share after the terms), "
                    "in today's dollars. Not what new investors gain at the offering dates, "
                    f"{charts.money(s.value_transferred)} in dollars of each year after their "
                    "share of the fees; the two are not added."
                ),
            )
            st.metric("Equity raised", charts.money(s.equity_raised), border=True)
            st.metric("Debt issued", charts.money(s.debt_issued), border=True)
            st.metric(
                f"Shares in {last_year}",
                f"{s.shares_at_horizon / BILLION:,.2f}B",
                delta=f"{s.ownership_retained:.1%} kept",
                delta_color="off",
                border=True,
                help="A holder today keeps this share of the firm.",
            )
            st.metric(
                "Below the minimum before funding",
                "never" if s.first_shortfall_year is None else f"from {s.first_shortfall_year}",
                border=True,
            )
        if after is None:
            st.caption(_md(report.missing_terms_line(s)))
        st.caption(
            "An offering at fair value with no fee changes ownership, not value per share: new "
            "holders pay what their shares are worth. A discount, or a fixed price below fair "
            "value, moves value from existing holders to new ones. Fees cost both: at fair "
            "value new holders bear their stake's share of the fee. " + report.BURN_IN_VALUE
        )
        st.caption(_md(report.funding_settings_line(funding, case) + " " + report.BORROWING_NOTE))
        st.plotly_chart(
            charts.funding_figure(
                plan.frame, minimum_cash=funding.minimum_cash, theme=terminal.CHARTS
            ),
            width="stretch",
            alt="Year-end cash as a line over the equity raised and debt issued each year, "
            "with the minimum cash as a dashed line",
        )
        st.plotly_chart(
            charts.shares_figure(plan.frame, theme=terminal.CHARTS),
            width="stretch",
            alt="Shares outstanding from today to the horizon",
        )
        st.dataframe(
            plan.frame,
            column_config={
                "year": None,
                "calendar_year": st.column_config.NumberColumn("calendar year", format="%d"),
                "ownership_retained": st.column_config.NumberColumn(format="percent"),
                **{
                    c: st.column_config.NumberColumn(format="dollar")
                    for c in ("fair_value_per_share", "issue_price", "value_per_share")
                },
                **{
                    c: st.column_config.NumberColumn(format="compact")
                    for c in fd.FUNDING_SCHEMA
                    if c
                    not in (
                        "year",
                        "calendar_year",
                        "ownership_retained",
                        "fair_value_per_share",
                        "issue_price",
                        "value_per_share",
                    )
                },
            },
            hide_index=True,
            alt="Funding plan by year: cash, funding, operating value, shares and value per share",
        )
        if s.unfunded_years:
            st.warning(
                _md(
                    "Cash ends below the minimum after funding in "
                    + ", ".join(str(y) for y in s.unfunded_years)
                    + f", by up to {charts.money(s.largest_unfunded)}."
                ),
                icon=":material/flag:",
            )
        if s.unpriced:
            st.warning(_md(report.unpriced_line(s)), icon=":material/flag:")
        if s.thin_equity_years:
            st.warning(_md(report.thin_equity_line(s)), icon=":material/flag:")
        if s.return_from_price is not None and s.price is not None:
            st.caption(
                _md(report.return_line(s, horizon=case.horizon, cash_yield=funding.cash_yield))
            )
        st.caption(report.NO_COMPENSATION_LEVER)
