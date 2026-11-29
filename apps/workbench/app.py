"""markets-workbench: equity valuation, option chains and corporate bonds in one app.

A thin Streamlit UI over :mod:`markets_workbench`: every number comes from the library and
your workspace files, and the pages under ``app_pages/`` hold no business logic. Run it with
``just app``, or ``just demo`` for synthetic data with no keys and no network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parents[1] / "src"
for path in (str(_SRC), str(_HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from markets_workbench import settings  # noqa: E402  (needs the path set above)
from markets_workbench.equity import terminal  # noqa: E402

#: FRED's API terms ask every application that uses the API to show this notice prominently.
FRED_NOTICE = (
    "This product uses the FRED® API but is not endorsed or certified by the Federal Reserve "
    "Bank of St. Louis."
)

st.set_page_config(page_title="markets-workbench", page_icon=":material/query_stats:", layout="wide")
# The headline numbers are green. Streamlit has no theme option for a metric's value color.
st.html(f"<style>[data-testid='stMetricValue'] {{ color: {terminal.GREEN}; }}</style>")
if settings.demo_enabled():
    st.info(
        "Demo mode: every number comes from synthetic data in `examples/` and "
        "`markets_workbench.demo`. Run `just app` for real data.",
        icon=":material/science:",
    )
# Above the page, so it shows even on a page that stops early.
st.caption(FRED_NOTICE)

page = st.navigation(
    {
        "": [
            st.Page("app_pages/start.py", title="Start", icon=":material/home:", default=True),
            st.Page("app_pages/options.py", title="Options", icon=":material/ssid_chart:"),
        ],
        "Valuation": [
            st.Page(
                "app_pages/valuation.py",
                title="Valuation",
                icon=":material/request_quote:",
            ),
            st.Page(
                "app_pages/implied.py",
                title="What the price implies",
                icon=":material/trending_up:",
            ),
            st.Page(
                "app_pages/segments.py",
                title="Segments",
                icon=":material/account_tree:",
            ),
        ],
        "Fixed income": [
            st.Page("app_pages/bond.py", title="Bond analysis", icon=":material/account_balance:"),
        ],
        "About": [
            st.Page("app_pages/methodology.py", title="Methodology", icon=":material/menu_book:"),
        ],
    },
    position="top",
)
page.run()
