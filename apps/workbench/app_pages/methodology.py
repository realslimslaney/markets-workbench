"""Methodology page: renders ``docs/explanation/methodology.md``.

Edit the Markdown there; this page only displays it, so the app, the HTML reverse-DCF report
and the documentation site carry the same text.
"""

from __future__ import annotations

import streamlit as st

from markets_workbench.equity import implied_report as report

if report.METHODOLOGY_PATH.exists():
    st.markdown(report.METHODOLOGY_PATH.read_text(encoding="utf-8"))
else:
    st.error(f"Missing {report.METHODOLOGY_PATH}", icon=":material/description:")
