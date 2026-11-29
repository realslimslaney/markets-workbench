"""Start page: add a company by ticker, see its key numbers and seed its valuation file.

A ticker becomes one row of ``workspace/screen.csv`` from the company's SEC filings, its
latest close, a weekly beta and the risk-free rate; **Create valuation file** writes
``workspace/valuation/<TICKER>.toml`` from that row. The work is
:mod:`markets_workbench.equity.start`; this page only lays it out. In demo mode the fictional
companies of :mod:`markets_workbench.demo.equity` are one click away.
"""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import streamlit as st

import common
from markets_workbench import sec_edgar, settings, utils
from markets_workbench.equity import start

DEMO = settings.demo_enabled()
REQUEST = "_start_request"
LISTING_CONFIG = {
    "ticker": st.column_config.TextColumn("Ticker"),
    "company_name": st.column_config.TextColumn("Company"),
    "sector": st.column_config.TextColumn("Sector"),
    "as_of": st.column_config.TextColumn("As of"),
    "close": st.column_config.NumberColumn("Price", format="dollar"),
    "market_cap": st.column_config.NumberColumn("Market cap", format="compact"),
    "revenue_ttm": st.column_config.NumberColumn("Revenue TTM", format="compact"),
    "source": st.column_config.TextColumn("Source"),
}


@st.cache_data(ttl=timedelta(minutes=15), max_entries=32, show_spinner=False)
def _company_row(ticker: str, demo: bool) -> dict:
    """One company's screen row (network, except in demo mode). ``demo`` keys the cache, so a
    demo row never stands in for a real one. Errors are not cached, so a retry fetches again."""
    return start.company_row(ticker)


def _request(ticker: str | None = None) -> None:
    """Queue an add for this run: a demo button's ticker, else the text in the box."""
    st.session_state[REQUEST] = (
        ticker if ticker is not None else st.session_state.get("start_ticker_text", "")
    )


def _usd(x: float | None) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _add(text: str) -> None:
    """Add the company named by ``text`` and report the outcome."""
    try:
        ticker = start.normalize_ticker(text)
    except start.StartError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    try:
        with st.spinner(f"Reading {ticker}'s filings and prices..."):
            row = _company_row(ticker, DEMO)
    except (start.StartError, sec_edgar.EdgarUnavailable) as exc:
        st.error(str(exc), icon=":material/error:")
        return
    except Exception as exc:  # a network failure or a malformed document, never a page crash
        st.error(f"Could not add {ticker}: {exc}", icon=":material/error:")
        return
    try:
        start.upsert_row(common.SCREEN_CSV, row)
    except (OSError, ValueError, pl.exceptions.PolarsError) as exc:
        st.error(
            f"Could not write `workspace/screen.csv`: {exc}. Close it in any other program "
            "and try again.",
            icon=":material/error:",
        )
        return
    for loader in (common.screen_scores, common.dataset, common.manifest):
        loader.clear()
    st.session_state["start_company"] = row["ticker"]
    # The Valuation page opens on the company last added here.
    st.session_state["company_ticker"] = row["ticker"]
    st.success(
        f"Added {row['company_name']} ({row['ticker']}) to `workspace/screen.csv`.",
        icon=":material/check:",
    )
    missing = start.missing_inputs(row)
    if missing:
        st.warning(
            f"Not found: {', '.join(missing)}. The valuation file leaves these commented out "
            "for you to fill in.",
            icon=":material/warning:",
        )


st.title("Start")
st.markdown(
    "The workbench values companies from their SEC filings with a forward DCF, scenarios, "
    "peer multiples and a reverse DCF, and it reads option chains and corporate bonds. Add a "
    "company by ticker: its filings, latest price, beta and the risk-free rate become one row "
    "of `workspace/screen.csv`, and one click seeds a valuation file from that row."
)
if not DEMO and not utils.get_env("SEC_EDGAR_USER_AGENT"):
    st.warning(
        "SEC asks for a contact string: set `SEC_EDGAR_USER_AGENT` in `.env` before adding a "
        "company (see `docs/how-to/get-api-keys.md`).",
        icon=":material/contact_mail:",
    )

with st.container(horizontal=True, vertical_alignment="bottom"):
    st.text_input(
        "Ticker",
        key="start_ticker_text",
        max_chars=12,
        placeholder="ACME" if DEMO else "Any company that files with the SEC",
    )
    st.button(
        "Add company", key="start_add", type="primary", icon=":material/add:", on_click=_request
    )
if DEMO:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Demo companies:")
        for demo_ticker in start.demo_tickers():
            st.button(
                demo_ticker, key=f"start_demo_{demo_ticker}", on_click=_request, args=(demo_ticker,)
            )

requested = st.session_state.pop(REQUEST, None)
if requested is not None:
    _add(requested)

scores = common.screen_scores()
tickers = (
    list(dict.fromkeys(scores.get_column("ticker").drop_nulls().to_list()))
    if "ticker" in scores.columns
    else []
)

if tickers:
    st.subheader("Key numbers")
    if st.session_state.get("start_company") not in tickers:
        st.session_state["start_company"] = tickers[-1]
    ticker = st.selectbox(
        "Company", tickers, key="start_company", help="Companies in workspace/screen.csv"
    )
    row = scores.filter(pl.col("ticker") == ticker).row(0, named=True)
    numbers = start.key_numbers(row)
    st.markdown(f"**{row.get('company_name') or ticker}** ({ticker})")
    st.caption(
        f"Sector: {row.get('sector') or start.UNKNOWN_SECTOR}. As of {row.get('as_of') or 'n/a'}; "
        f"latest filed period {row.get('latest_period_end') or 'n/a'}. Source: "
        f"{row.get('source') or 'n/a'}."
    )
    rate_date = row.get("risk_free_date")
    beta_help = (
        f"Raw slope of {row.get('beta_weeks')} weekly log returns on SPY over two years; the "
        "valuation file applies the Blume adjustment"
        if numbers["beta"] is not None
        else f"Not enough price history: a beta needs {start.MIN_BETA_WEEKS} weekly returns"
    )
    with st.container(horizontal=True):
        st.metric("Price", _usd(numbers["price"]), border=True)
        st.metric("Market cap", common.money(numbers["market_cap"]), border=True)
        st.metric("Revenue TTM", common.money(numbers["revenue_ttm"]), border=True)
        st.metric(
            "EBIT margin",
            common.pct(numbers["ebit_margin"]),
            border=True,
            help="Fiscal-year EBIT over revenue, else the trailing operating margin",
        )
        st.metric(
            "Beta",
            "n/a" if numbers["beta"] is None else f"{numbers['beta']:.2f}",
            border=True,
            help=beta_help,
        )
        st.metric(
            "Risk-free rate",
            common.pct(numbers["risk_free"], 2),
            border=True,
            help=f"10-year Treasury yield, FRED DGS10 on {rate_date}"
            if rate_date
            else f"Default {start.DEFAULT_RISK_FREE:.1%}: FRED returned no DGS10 value",
        )

    file_label = f"workspace/valuation/{ticker}.toml"
    if (common.VALUATION_DIR / f"{ticker}.toml").exists():
        st.caption(f"`{file_label}` exists; the Valuation page runs it.")
    if st.button(
        "Create valuation file",
        key="start_scaffold",
        icon=":material/add_notes:",
        help=f"Writes {file_label}, seeded from this row, with a comment naming each value's source",
    ):
        try:
            path, notes = start.write_valuation_file(row, common.VALUATION_DIR)
        except FileExistsError:
            st.error(
                f"`{file_label}` already exists, so it was left unchanged. Edit it, or delete "
                "it to seed a new one.",
                icon=":material/error:",
            )
        except (OSError, ValueError) as exc:
            st.error(f"Could not write `{file_label}`: {exc}", icon=":material/error:")
        else:
            st.session_state["company_ticker"] = ticker
            st.session_state["valuation_ticker"] = ticker
            st.success(
                f"Wrote `{file_label}`. Check each value against the filings and replace its "
                "comment with the source.",
                icon=":material/check:",
            )
            if notes:
                with st.expander(f"Not seeded or set to a default ({len(notes)})"):
                    st.markdown("\n".join(f"- {note}" for note in notes))
    st.page_link(
        "app_pages/valuation.py", label="Open the Valuation page", icon=":material/request_quote:"
    )

st.subheader("Companies in your workspace")
if not tickers:
    st.caption("None yet. Each company you add becomes a row of `workspace/screen.csv`.")
else:
    st.dataframe(
        start.listing(scores),
        column_config=LISTING_CONFIG,
        hide_index=True,
        alt="Companies in workspace/screen.csv with their price, market cap and revenue",
    )
