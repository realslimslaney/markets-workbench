"""Options: a live option chain with our own implied volatility and greeks.

Thin page over :mod:`markets_workbench.options`. The chain comes from yfinance, the Schwab
Trader API or Databento OPRA at the last released close (:func:`common.option_chain`); IV is solved from each contract's bid-ask mid and
every greek computed with Black-Scholes-Merton, whatever the source. The status bar keeps
the data time, the load time and the data's age in view, with a Refresh now button and an
optional auto refresh during market hours; a failed refresh keeps the last good chain on
screen. Each fetch is saved once to ``.data/options/snapshots/`` on a fixed pricing basis
(:func:`common.option_record`) for the cards' changes and the History view. The
quotes are for your own analysis: the yfinance, Schwab and OPRA terms forbid republishing.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

import common
import polars as pl
import streamlit as st

from markets_workbench.options import charts, chains, history, live, pricing, quality, schwab
from markets_workbench.options.snapshot import SOURCES, ChainSnapshot, ChainUnavailable
from markets_workbench.equity import terminal

THEME = terminal.CHARTS
#: The companies added on the Start page, placed second, after the first group.
SHORTLIST_GROUP = "Your companies"
#: Default chain table band around the spot.
TABLE_BAND = 0.30
VIEWS = ("Smile and term structure", "Greeks", "Surface and chain", "Liquidity", "History")
QUALITY_STYLE = {
    "reliable": ("green", ":material/check_circle:"),
    "use with care": ("orange", ":material/error:"),
    "not reliable": ("red", ":material/dangerous:"),
}
PRICE_MODES = {"auto": "Auto", "quotes": "Quotes", "closing trades": "Closing trades"}
STATUS_TICK = timedelta(seconds=10)
IPO_NOTE = "Options on a new listing usually start 2 to 3 business days after the IPO."

st.session_state.setdefault("opt_nonce", 0)
st.session_state.setdefault("opt_last_good", {})
st.session_state.setdefault("opt_last_auto", 0.0)

st.title("Options")
try:
    watch = common.options_watch_list()
except live.WatchListError as exc:
    st.error(f"{exc}. Fix workspace/options.toml.", icon=":material/error:")
    st.stop()
try:  # optional: the page works before any company is added
    shortlist = common.dataset("screen")
except Exception as exc:  # a CSV still being written, or a malformed one
    shortlist = pl.DataFrame()
    st.caption(f"No {SHORTLIST_GROUP} group: {exc}")
if "ticker" in shortlist.columns:
    watch = watch.with_group(
        SHORTLIST_GROUP, shortlist.get_column("ticker").drop_nulls().to_list(), position=1
    )

# ------------------------------------------------------------------ sidebar inputs
with st.sidebar:
    st.subheader("Options")
    groups = list(watch.groups)
    group = st.selectbox(
        "Group",
        groups,
        index=groups.index(watch.group_of(watch.default) or groups[0]),
        key="opt_group",
        persist_state="session",
        help="Groups from workspace/options.toml, plus the companies added on the Start page.",
    )
    members = watch.groups[group]
    ticker = st.selectbox(
        "Ticker",
        members,
        index=members.index(watch.default) if watch.default in members else 0,
        accept_new_options=True,
        key=f"opt_ticker_{group}",
        # Each group keeps its pick while another group is shown, and across page visits.
        persist_state="session",
        help="Pick from the group or type any optionable ticker.",
    )
    ticker = (ticker or members[0]).strip().upper()
    source = st.segmented_control(
        "Source",
        list(SOURCES),
        format_func=lambda key: SOURCES[key].label,
        default="yfinance",
        required=True,
        key="opt_source",
    )
    rate_mode = st.segmented_control(
        "Risk-free rate",
        ["Treasury curve", "Flat"],
        default="Treasury curve",
        required=True,
        key="opt_rate_mode",
        help="Treasury curve: FRED spot rate at each expiry, continuously compounded.",
    )
    flat_rate = st.number_input(
        "Flat rate",
        value=pricing.DEFAULT_RATE,
        step=0.0025,
        format="%.4f",
        key="opt_flat_rate",
        disabled=rate_mode != "Flat",
    )
    q_mode = st.segmented_control(
        "Dividend yield",
        ["Watch list", "Put-call parity", "Fixed"],
        default="Watch list",
        required=True,
        key="opt_q_mode",
        help=f"Watch list: the ticker's yield in workspace/options.toml "
        f"({watch.yield_for(ticker):.2%}), the basis of the saved history. Put-call parity "
        "backs out a yield per expiry; on a new listing it mostly measures the cost of "
        "borrowing the stock.",
    )
    q_value = st.number_input(
        "Fixed yield",
        value=0.0,
        step=0.0025,
        format="%.4f",
        key="opt_q_value",
        disabled=q_mode != "Fixed",
    )
    price_mode = st.segmented_control(
        "Prices from",
        list(PRICE_MODES),
        format_func=PRICE_MODES.get,
        default="auto",
        required=True,
        key="opt_price_mode",
        help="Auto: the bid-ask quotes while the market is open or while they stay usable, "
        "else the trades of the last 30 minutes before the close (Yahoo drops most quotes "
        "overnight).",
    )
    st.divider()
    auto = st.toggle("Auto refresh in market hours", value=False, key="opt_auto")
    minutes = st.segmented_control(
        "Every (minutes)",
        list(live.REFRESH_MINUTES),
        default=5,
        required=True,
        key="opt_minutes",
        disabled=not auto,
    )


def _refresh() -> None:
    # A time, not a counter: the chain cache is shared by every session, so a counter
    # would let a second tab's first press reuse the first tab's fetch.
    st.session_state["opt_nonce"] = time.time_ns()


# ------------------------------------------------------------------ load the chain
status = st.container(border=True)
failure: Exception | None = None
try:
    with st.spinner(f"Loading the {ticker} chain from {SOURCES[source].label}..."):
        snapshot: ChainSnapshot | None = common.option_chain(
            ticker, source, st.session_state["opt_nonce"]
        )
    st.session_state["opt_last_good"][(ticker, source)] = snapshot
except Exception as exc:  # errors are not cached: the next rerun or refresh retries
    failure = exc
    snapshot = st.session_state["opt_last_good"].get((ticker, source))


@st.fragment(run_every=STATUS_TICK)
def status_bar(shown: ChainSnapshot | None) -> None:
    """Data time, load time and age, ticking every few seconds, plus the refresh controls.
    It runs even when nothing has loaded, so auto refresh keeps retrying."""
    now = datetime.now(UTC)
    with st.container(horizontal=True, vertical_alignment="center"):
        text = live.status_line(shown, now) if shown else f"No {ticker} chain loaded."
        st.markdown(":material/schedule: " + text, width="stretch")
        if st.button("Refresh now", icon=":material/refresh:", type="primary", key="opt_refresh"):
            _refresh()
            st.rerun()
    if not auto:
        return
    if not live.market_open(now):
        st.caption("Auto refresh is paused: the market is closed.")
        return
    st.caption(f"Auto refresh every {minutes} min while the market is open.")
    last = max(shown.fetched_at.timestamp() if shown else 0.0, st.session_state["opt_last_auto"])
    if now.timestamp() - last >= minutes * 60:
        st.session_state["opt_last_auto"] = now.timestamp()
        _refresh()
        st.rerun()


with status:
    status_bar(snapshot)
quality_box = st.container()

if snapshot is None:
    if isinstance(failure, ChainUnavailable):
        st.info(
            f"{failure} {watch.notes.get(ticker, IPO_NOTE)}",
            icon=":material/hourglass_empty:",
            title=f"No listed options for {ticker} yet",
        )
    elif isinstance(failure, schwab.SchwabAuthNeeded):
        st.warning(f"{failure} Switch the source to yfinance meanwhile.", icon=":material/key:")
    else:
        st.error(
            f"Could not load the {ticker} chain from {SOURCES[source].label}: {failure}",
            icon=":material/cloud_off:",
        )
    st.stop()
if failure is not None:
    st.warning(
        f"Refresh failed ({failure}); showing the chain fetched at "
        f"{live.eastern(snapshot.fetched_at)} ET.",
        icon=":material/sync_problem:",
    )

# ------------------------------------------------------------------ record and price
now = datetime.now(UTC)
# What is priced: the fetch as returned, or its closing trades after hours (quality.choose).
shown = quality.choose(snapshot, mode=price_mode, now=now)
spots = common.treasury_spots()
if rate_mode == "Treasury curve" and spots is None:
    st.caption("No Treasury curve from FRED (FRED_API_KEY?): using the flat rate.")
try:
    rec = common.option_record(
        snapshot.ticker,
        snapshot.source,
        snapshot.fetched_at.isoformat(),
        watch.yield_for(snapshot.ticker),
        snapshot,
    )
except Exception as exc:  # the page still works without the history
    rec = None
    st.caption(f"History not updated: {exc}")

on_basis = rate_mode == "Treasury curve" and spots is not None and q_mode == "Watch list"
if rec is not None and on_basis and shown is snapshot:
    priced, term = rec.priced, rec.term
else:
    rate = (
        chains.rate_from_curve(spots, float(flat_rate))
        if rate_mode == "Treasury curve"
        else float(flat_rate)
    )
    dividend = {
        "Watch list": watch.yield_for(snapshot.ticker),
        "Put-call parity": "parity",
        "Fixed": float(q_value),
    }[q_mode]
    priced = chains.enrich(shown, rate=rate, dividend_yield=dividend)
    term = chains.term_structure(priced)
headline = chains.summary(priced, term)
frame = priced.frame
previous = None if rec is None else rec.previous

grade = quality.assess(priced, market_open=live.market_open(now))
with quality_box:
    color, icon = QUALITY_STYLE[grade.verdict]
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge(f"Data quality: {grade.verdict}", color=color, icon=icon)
        st.caption("; ".join(grade.reasons).capitalize() + ".")
    if shown is not snapshot:
        st.info(
            "Priced from the trades of the last 30 minutes before the "
            f"{live.eastern(shown.fetched_at, '%Y-%m-%d %H:%M')} ET close, because the quotes "
            "fetched now are not usable. Choose Quotes under Prices from to see them anyway.",
            icon=":material/history:",
        )
    elif grade.verdict == "not reliable":
        st.warning(
            "The numbers and charts below rest on quotes that are not reliable; read them as "
            "a sketch, not a market. The Liquidity view shows where quotes are missing. After "
            "hours, choose Closing trades under Prices from.",
            icon=":material/warning:",
        )


def _change(key: str, fmt: str = "{:+.1f} pts", scale: float = 100.0) -> str | None:
    """This fetch against the previous one, both on the standard basis."""
    if previous is None or rec.current.get(key) is None or previous.get(key) is None:
        return None
    # Adding 0.0 turns a rounded -0.0 into 0.0, so a flat change never reads "-0.0".
    return fmt.format(round((rec.current[key] - previous[key]) * scale, 2) + 0.0)


def _vol_pts(x: float | None) -> str:
    return "n/a" if x is None else f"{x * 100:+.1f} vol pts"


def _move(x: float | None) -> str:
    return "n/a" if x is None else f"±{x * 100:.1f}%"


trusted = (
    pl.DataFrame(schema=history.HISTORY_SCHEMA)
    if rec is None
    else rec.rows.filter(pl.col("quality").is_in(history.TRUSTED))
)
iv_trail = trusted.get_column("atm_iv_30d").drop_nulls().tail(60).to_list()
with st.container(horizontal=True):
    st.metric(
        "Underlying",
        f"${snapshot.underlying:,.2f}",
        _change("underlying", "{:+,.2f}", 1.0),
        border=True,
        height="stretch",
    )
    st.metric(
        "30-day ATM IV",
        common.pct(headline["atm_iv_30d"]),
        _change("atm_iv_30d"),
        help="At the forward, interpolated to 30 days in total variance.",
        border=True,
        height="stretch",
        delta_color="off",
        chart_data=iv_trail if len(iv_trail) >= 2 else None,
    )
    st.metric(
        "Front expected move",
        _move(headline["front_expected_move_pct"]),
        help=f"At-the-money straddle over spot, to {headline['front_expiry']}: the move either "
        "way that breaks a long straddle even. One standard deviation, IV x sqrt(days/365), is "
        f"{_move(headline['front_one_sd_move_pct'])}; the straddle runs about 0.8 of it.",
        border=True,
        height="stretch",
    )
    st.metric(
        "25-delta risk reversal",
        _vol_pts(headline["risk_reversal_25d_30d"]),
        _change("risk_reversal_25d_30d"),
        help="Call IV less put IV at 25 delta, expiry nearest 30 days. Negative: puts are "
        "priced richer.",
        border=True,
        height="stretch",
        delta_color="off",
    )
    st.metric(
        "Put-call open interest",
        "n/a" if headline["put_call_oi"] is None else f"{headline['put_call_oi']:.2f}",
        border=True,
        height="stretch",
    )
    st.metric(
        "Contracts",
        f"{headline['contracts']:,}",
        f"{headline['expiries']} expiries",
        delta_color="off",
        delta_arrow="off",
        border=True,
        height="stretch",
    )
if q_mode == "Watch list" and not watch.has_yield(snapshot.ticker):
    implied = chains.nearest_expiry(term, chains.CONSTANT_MATURITY_DAYS, column="parity_q")
    if implied is not None:
        parity = term.filter(pl.col("expiry") == implied).item(0, "parity_q")
        st.caption(
            f"No dividend yield is set for {snapshot.ticker} in options.toml, so the Watch "
            f"list pricing and the saved history use 0%. Put-call parity implies "
            f"{parity:.2%} at the {implied:%Y-%m-%d} expiry: dividends and any borrow cost, net "
            "of any gap between the market's financing rate and the Treasury curve."
        )
if previous is not None:
    st.caption(
        f"Changes compare this fetch with the one at "
        f"{live.eastern(previous['fetched_at'], '%Y-%m-%d %H:%M')} ET from {snapshot.label}, "
        "both priced on the standard basis (Treasury curve, dividend yield from options.toml)."
    )

view = st.segmented_control(
    "View", VIEWS, default=VIEWS[0], required=True, key="opt_view", label_visibility="collapsed"
)
expiries = term.get_column("expiry").to_list()
if not expiries:
    st.info("The chain has no unexpired contracts with quotes.", icon=":material/info:")
    st.stop()
month = chains.nearest_expiry(term, chains.CONSTANT_MATURITY_DAYS) or expiries[0]
days_by_expiry = dict(zip(expiries, term.get_column("days").to_list(), strict=True))


def _label(expiry) -> str:
    return f"{expiry:%Y-%m-%d} ({days_by_expiry[expiry]:.0f}d)"


if view == VIEWS[0]:
    chosen = st.multiselect(
        "Expiries",
        expiries,
        default=chains.default_expiries(term),
        format_func=_label,
        key=f"opt_smile_expiries_{ticker}",
    )
    axis = st.segmented_control(
        "X axis",
        ["log_moneyness", "strike"],
        default="log_moneyness",
        required=True,
        format_func={"log_moneyness": "Log-moneyness", "strike": "Strike"}.get,
        key="opt_axis",
    )
    wings = st.toggle(
        "Full wings",
        value=False,
        key="opt_wings",
        help=f"Off: strikes with |ln(K/F)| at most {charts.SMILE_BAND:.1f}.",
    )
    st.plotly_chart(
        charts.smile_figure(
            frame,
            chosen,
            x=axis,
            underlying=snapshot.underlying,
            band=None if wings else charts.SMILE_BAND,
            theme=THEME,
        ),
        width="stretch",
        alt=f"{ticker} implied volatility smile by expiry",
    )
    st.plotly_chart(
        charts.term_figure(term, theme=THEME),
        width="stretch",
        alt=f"{ticker} at-the-money implied volatility by days to expiry",
    )
    st.dataframe(
        term.with_columns(pl.col("risk_reversal_25d") * 100),
        hide_index=True,
        column_config={
            "expiry": st.column_config.DateColumn("Expiry"),
            "days": st.column_config.NumberColumn("Days", format="%.1f"),
            "atm_iv": st.column_config.NumberColumn("ATM IV", format="percent"),
            "risk_reversal_25d": st.column_config.NumberColumn("25d RR", format="%+.1f pts"),
            "straddle": st.column_config.NumberColumn("ATM straddle", format="dollar"),
            "expected_move_pct": st.column_config.NumberColumn("Expected move", format="percent"),
            "one_sd_move_pct": st.column_config.NumberColumn("One s.d. move", format="percent"),
            "parity_q": st.column_config.NumberColumn("Parity yield", format="percent"),
            "call_volume": st.column_config.NumberColumn("Call volume", format="compact"),
            "put_volume": st.column_config.NumberColumn("Put volume", format="compact"),
            "call_oi": st.column_config.NumberColumn("Call OI", format="compact"),
            "put_oi": st.column_config.NumberColumn("Put OI", format="compact"),
        },
        alt=f"{ticker} term structure by expiry",
    )
    st.caption(
        "At the money means at the forward. The smile and ATM IV use out-of-the-money "
        "contracts only (puts below the forward, calls above): a European model leaves out "
        "the early-exercise value of in-the-money American contracts. 25d RR is call less put "
        "IV in volatility points. Expected move is the ATM straddle over spot; one s.d. move "
        "is ATM IV x sqrt(days/365). Parity yield is the dividend yield put-call parity implies "
        "at the strike nearest the spot; on a new listing it mostly reflects borrow cost."
    )

elif view == VIEWS[1]:
    expiry = st.selectbox(
        "Expiry",
        expiries,
        index=expiries.index(month),
        format_func=_label,
        key=f"opt_greeks_expiry_{ticker}",
    )
    st.plotly_chart(
        charts.greeks_figure(
            frame,
            expiry,
            compare_source=snapshot.source == "schwab",
            underlying=snapshot.underlying,
            theme=THEME,
        ),
        width="stretch",
        alt=f"{ticker} greeks by strike for {expiry}",
    )
    st.caption(
        "Greeks use one volatility per strike, the out-of-the-money contract's IV, for the "
        f"call and the put alike; strikes with |ln(K/F)| at most {charts.GREEKS_BAND:.1f}."
        + (" Dotted lines: Schwab's own greeks." if snapshot.source == "schwab" else "")
    )
    st.plotly_chart(
        charts.open_interest_figure(frame, expiry, underlying=snapshot.underlying, theme=THEME),
        width="stretch",
        alt=f"{ticker} open interest by strike for {expiry}",
    )

elif view == VIEWS[2]:
    kind = st.segmented_control(
        "Surface",
        ["heatmap", "3d"],
        default="heatmap",
        required=True,
        format_func={"heatmap": "Heatmap", "3d": "3D"}.get,
        key="opt_surface_kind",
    )
    # IV is a plain magnitude: the dim-teal-to-cyan scale, not a risk ramp.
    st.plotly_chart(
        charts.surface_figure(frame, kind=kind, stops=terminal.ORDINAL, theme=THEME),
        width="stretch",
        alt=f"{ticker} implied volatility surface by log-moneyness and expiry",
    )
    pick = st.selectbox(
        "Chain for expiry",
        ["All", *expiries],
        index=1 + expiries.index(month),
        format_func=lambda e: e if e == "All" else _label(e),
        key=f"opt_chain_expiry_{ticker}",
    )
    with st.container(horizontal=True):
        near = st.toggle(
            f"Strikes within ±{TABLE_BAND:.0%} of spot", value=True, key="opt_near_money"
        )
        otm_only = st.toggle("Out-of-the-money only", value=False, key="opt_otm_only")
    table = frame if pick == "All" else frame.filter(pl.col("expiry") == pick)
    if near:
        moneyness = (pl.col("strike") / snapshot.underlying - 1).abs()
        table = table.filter(moneyness <= TABLE_BAND + 1e-9)  # a strike on the edge counts
    if otm_only:
        table = table.filter(pl.col("otm"))
    table = table.select(
        "expiry", "strike", "right", "bid", "ask", "mid", "spread_pct", "usable", "last",
        "iv", "strike_iv", "source_iv", *chains.GREEKS, "volume", "open_interest", "otm",
        "quote_time",
    )  # fmt: skip
    st.dataframe(
        table,
        hide_index=True,
        height=520,
        column_config={
            "expiry": st.column_config.DateColumn("Expiry"),
            "strike": st.column_config.NumberColumn("Strike", format="%.2f"),
            "right": st.column_config.TextColumn("Type"),
            "bid": st.column_config.NumberColumn("Bid", format="%.2f"),
            "ask": st.column_config.NumberColumn("Ask", format="%.2f"),
            "mid": st.column_config.NumberColumn("Mid", format="%.3f"),
            "spread_pct": st.column_config.NumberColumn("Spread", format="percent"),
            "usable": st.column_config.CheckboxColumn("Usable"),
            "last": st.column_config.NumberColumn("Last", format="%.2f"),
            "iv": st.column_config.NumberColumn("IV (own)", format="percent"),
            "strike_iv": st.column_config.NumberColumn("IV (strike, OTM)", format="percent"),
            "source_iv": st.column_config.NumberColumn("IV (source)", format="percent"),
            "delta": st.column_config.NumberColumn("Delta", format="%.3f"),
            "gamma": st.column_config.NumberColumn("Gamma", format="%.4f"),
            "vega": st.column_config.NumberColumn("Vega", format="%.3f"),
            "theta": st.column_config.NumberColumn("Theta/day", format="%.3f"),
            "rho": st.column_config.NumberColumn("Rho", format="%.3f"),
            "volume": st.column_config.NumberColumn("Volume", format="%d"),
            "open_interest": st.column_config.NumberColumn("OI", format="%d"),
            "otm": st.column_config.CheckboxColumn("OTM"),
            "quote_time": st.column_config.DatetimeColumn("Quote time (UTC)"),
        },
        alt=f"{ticker} option chain with implied volatility and greeks",
    )
    st.download_button(
        "Download chain (CSV)",
        table.write_csv(),
        file_name=f"{ticker}_chain.csv",
        mime="text/csv",
        icon=":material/download:",
        key="opt_download",
    )
    st.caption(
        "IV (own) is solved from each contract's bid-ask mid when the quote is usable: both "
        f"sides quoted and a spread of at most {chains.MAX_SPREAD:.0%} of the mid. Other "
        "contracts have none. IV (strike, OTM) is the out-of-the-money contract's IV at that "
        "strike; the greeks use it for the call and the put alike. IV (source) is the "
        "source's own number, kept for comparison."
    )

elif view == VIEWS[3]:
    # The market's liquidity: always the quotes as fetched, never the closing-trades view.
    raw = priced if shown is snapshot else chains.enrich(snapshot)
    st.dataframe(
        quality.by_expiry(raw),
        hide_index=True,
        column_config={
            "expiry": st.column_config.DateColumn("Expiry"),
            "days": st.column_config.NumberColumn("Days", format="%.1f"),
            "contracts": st.column_config.NumberColumn("Contracts", format="%d"),
            "usable_share": st.column_config.NumberColumn("Usable quotes", format="percent"),
            "near_usable_share": st.column_config.NumberColumn(
                "Usable near the money", format="percent"
            ),
            "near_median_spread": st.column_config.NumberColumn(
                "Median spread near the money", format="percent"
            ),
            "volume": st.column_config.NumberColumn("Volume", format="compact"),
            "open_interest": st.column_config.NumberColumn("Open interest", format="compact"),
            "status": st.column_config.TextColumn("Status"),
        },
        alt=f"{ticker} quote liquidity by expiry",
    )
    expiry = st.selectbox(
        "Spreads for expiry",
        expiries,
        index=expiries.index(month),
        format_func=_label,
        key=f"opt_liquidity_expiry_{ticker}",
    )
    st.plotly_chart(
        charts.spread_figure(raw.frame, expiry, underlying=snapshot.underlying, theme=THEME),
        width="stretch",
        alt=f"{ticker} bid-ask spread by strike for {expiry}",
    )
    st.caption(
        "The quotes as fetched. A quote is usable when both sides are quoted and the spread is "
        f"at most {chains.MAX_SPREAD:.0%} of the mid; only usable quotes are priced. Near the "
        f"money means strikes within {quality.NEAR_BAND:.0%} of the spot. An expiry is thin "
        f"when under {quality.USABLE_SHARE:.0%} of its near-the-money contracts are usable."
    )

else:
    rows = pl.DataFrame(schema=history.HISTORY_SCHEMA) if rec is None else rec.rows
    include_all = st.toggle(
        "Include unreliable and unrated snapshots",
        value=False,
        key="opt_history_all",
        help="Snapshots whose quotes were not reliable, or saved before quality was recorded, "
        "are hidden by default.",
    )
    plotted = rows if include_all else rows.filter(pl.col("quality").is_in(history.TRUSTED))
    if plotted.height < 2:
        st.info(
            "History builds as fetches are saved: each Refresh now and each auto refresh "
            "adds one. Come back after a few.",
            icon=":material/timeline:",
        )
    else:
        cols = st.columns(2)
        for i, (metric, spec) in enumerate(charts.HISTORY_METRICS.items()):
            with cols[i % 2]:
                st.plotly_chart(
                    charts.history_figure(plotted, metric, theme=THEME),
                    width="stretch",
                    alt=f"{ticker} {spec.label} over time",
                )
    st.caption(
        f"{plotted.height} of {rows.height} saved fetches from {snapshot.label} shown "
        f"({rows.height - plotted.height} hidden as unreliable or unrated), priced on the "
        "standard basis (Treasury curve, dividend yield from options.toml), times in Eastern."
    )
