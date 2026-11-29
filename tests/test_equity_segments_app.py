"""AppTest checks for the Segments page, ``apps/workbench/app_pages/segments.py``.

The page lists the segment files in ``<workspace>/segments/`` (``common.CONTENT_DIR``).
Each test runs it on a copy of the example workspace, whose ``acme.toml`` is in dollars
with an actual share count, inside a small navigation script beside the Methodology page.
No network and no screen data.
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from markets_workbench import demo, settings
from markets_workbench.equity import segments as sg
from markets_workbench.equity import terminal

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps" / "workbench"
PAGE = APP_DIR / "app_pages" / "segments.py"
METHODOLOGY = APP_DIR / "app_pages" / "methodology.py"


def _navigation(folder: Path) -> Path:
    """A main script that registers the Segments page (the default) and the Methodology page."""
    script = folder / "navigation.py"
    script.write_text(
        "import streamlit as st\n\n"
        f"st.navigation([st.Page({str(PAGE)!r}, default=True), st.Page({str(METHODOLOGY)!r})]).run()\n",
        encoding="utf-8",
    )
    return script


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A copy of the example workspace, set as ``MW_WORKSPACE`` and in ``common``."""
    target = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), target)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(target))
    monkeypatch.delenv(settings.DEMO_ENV, raising=False)
    monkeypatch.syspath_prepend(str(APP_DIR))
    common = importlib.import_module("common")
    monkeypatch.setattr(common, "CONTENT_DIR", target)
    monkeypatch.setattr(common, "VALUATION_DIR", target / "valuation")
    monkeypatch.setattr(common, "BOND_DIR", target / "bonds")
    monkeypatch.setattr(common, "SCREEN_CSV", target / "screen.csv")
    return target


def _open(workspace: Path) -> AppTest:
    at = AppTest.from_file(str(_navigation(workspace.parent)), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


@pytest.fixture
def page(workspace: Path) -> AppTest:
    return _open(workspace)


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def _example(workspace: Path) -> sg.SegmentConfig:
    return sg.load_config(workspace / "segments" / "acme.toml")


def test_the_page_lists_the_workspace_segment_files(page: AppTest, workspace: Path) -> None:
    picker = page.selectbox(key="segments_file")
    assert picker.options == ["acme"]
    assert picker.value == workspace / "segments" / "acme.toml"
    assert not any("No segment files" in i.value for i in page.info)
    assert _metric(page, "Price") == "$48.20"


def test_an_empty_segments_folder_says_where_it_looked(workspace: Path) -> None:
    (workspace / "segments" / "acme.toml").unlink()
    at = _open(workspace)
    assert at.info[0].value == f"No segment files in `{workspace / 'segments'}`."
    assert not at.metric


def test_a_file_that_does_not_load_shows_its_error(workspace: Path) -> None:
    path = workspace / "segments" / "acme.toml"
    path.write_text(path.read_text(encoding="utf-8").replace("[model]", "[model"), encoding="utf-8")
    at = _open(workspace)
    assert at.error and at.error[0].value.startswith("`acme.toml`:")
    assert not at.metric


def test_the_file_renders_at_its_value(page: AppTest, workspace: Path) -> None:
    config = _example(workspace)
    model = config.model
    result = sg.segment_dcf(model)
    assert _metric(page, "Value per share") == f"${result.per_share:,.2f}" == "$44.14"
    assert _metric(page, "Price") == "$48.20"
    assert _metric(page, "Equity value") == sg.money(result.equity_value)
    assert [s.name for s in model.segments] == ["tools", "automation", "services"]
    for segment in model.segments:
        # The revenue target is shown in billions; the other controls as the file sets them.
        target = page.slider(key=f"g_{segment.name}_target")
        assert target.value == pytest.approx(segment.target_revenue / 1e9)
        assert page.slider(key=f"g_{segment.name}_margin").value == pytest.approx(
            segment.target_margin
        )
        assert page.slider(key=f"g_{segment.name}_stc").value == pytest.approx(
            segment.sales_to_capital
        )
        assert page.slider(key=f"g_{segment.name}_stc_late").value == pytest.approx(
            segment.late_sales_to_capital
        )
    assert page.slider(key="s_cost_of_capital").value == pytest.approx(0.088)
    assert page.slider(key="s_terminal_growth").value == pytest.approx(0.025)
    assert not page.warning
    captions = [c.value for c in page.caption]
    assert any("Assumptions in `workspace/segments/acme.toml`" in c for c in captions)
    assert "Source: Synthetic example" in captions


def test_the_example_is_in_the_dollars_the_page_reads(page: AppTest) -> None:
    # The tools business reaches $7.8B in year 10, shown on the $B slider as 7.8.
    assert page.slider(key="g_tools_target").value == pytest.approx(7.8)
    captions = [c.value for c in page.caption]
    # Escaped: two bare dollar signs in one caption would render the text between as math.
    assert any(c.startswith("Revenue rises from \\$9.80B to \\$") for c in captions)
    page.segmented_control[0].set_value("Inputs").run()
    assert not page.exception
    (inputs,) = [c.value for c in page.caption if c.value.endswith("0.41B shares.")]
    assert "debt \\$" in inputs and "cash \\$" in inputs and "proceeds \\$" in inputs
    assert re.search(r"(?<!\\)\$", inputs) is None


def test_segment_sliders_move_the_value_and_reset_restores_it(page: AppTest, workspace: Path) -> None:
    model = _example(workspace).model
    before = _metric(page, "Value per share")
    automation = next(s for s in model.segments if s.name == "automation")
    assert automation.target_revenue == pytest.approx(6.4e9)
    page.slider(key="g_automation_target").set_value(8.0).run()
    page.slider(key="g_services_margin").set_value(0.30).run()
    page.slider(key="g_tools_stc_late").set_value(2.5).run()
    page.slider(key="s_cost_of_capital").set_value(0.10).run()
    assert not page.exception and not page.error
    moved = sg.with_segment(model, "automation", target_revenue=8.0e9)
    moved = sg.with_segment(moved, "services", target_margin=0.30)
    moved = sg.with_segment(moved, "tools", sales_to_capital_late=2.5)
    expected = sg.segment_dcf(replace(moved, cost_of_capital=0.10))
    assert _metric(page, "Value per share") == f"${expected.per_share:,.2f}"
    assert _metric(page, "Value per share") != before

    next(b for b in page.button if b.label == "Reset assumptions").click().run()
    assert _metric(page, "Value per share") == before
    assert page.slider(key="g_automation_target").value == pytest.approx(6.4)
    assert page.slider(key="g_services_margin").value == pytest.approx(0.20)
    assert page.slider(key="s_cost_of_capital").value == pytest.approx(0.088)


def test_a_round_trip_to_another_page_refills_the_controls(page: AppTest) -> None:
    before = _metric(page, "Value per share")
    page.slider(key="g_services_margin").set_value(0.30).run()
    assert _metric(page, "Value per share") != before
    page.switch_page(str(METHODOLOGY)).run()
    assert not page.exception
    page.switch_page(str(PAGE)).run()
    assert not page.exception
    assert page.slider(key="g_services_margin").value == pytest.approx(0.20)
    assert _metric(page, "Value per share") == before


def test_every_view_renders_and_bad_inputs_are_reported(page: AppTest) -> None:
    for view in ("Revenue", "Projection", "Inputs", "Value by business"):
        page.segmented_control[0].set_value(view).run()
        assert not page.exception, view
        for chart in page.get("plotly_chart"):
            assert json.loads(chart.proto.spec)["layout"]["paper_bgcolor"] == terminal.BACKGROUND
    # Clicking the selected view clears the control; the page shows the value by business.
    page.segmented_control[0].set_value(None).run()
    assert not page.exception
    assert page.get("plotly_chart")
    # Growth in perpetuity at the final cost of capital has no finite value.
    page.slider(key="s_terminal_cost_of_capital").set_value(0.04).run()
    page.slider(key="s_terminal_growth").set_value(0.04).run()
    assert not page.exception
    assert any("do not solve" in e.value for e in page.error)
