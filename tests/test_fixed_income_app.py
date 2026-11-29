"""Headless Bond analysis page: current runs, optional data and export freshness.

The page, ``apps/workbench/app_pages/bond.py``, reads the bond files in
``<workspace>/bonds/`` and the optional issuer rows in ``<workspace>/screen.csv``. Each test
runs it on a copy of the example workspace, inside a small navigation script beside the
Methodology page, so a page round trip can be tested as well. FRED is stubbed throughout.
"""

from __future__ import annotations

import importlib
import io
import shutil
import tomllib
import zipfile
from dataclasses import replace
from datetime import date
from pathlib import Path

import polars as pl
import pytest
import streamlit as st
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

from markets_workbench import demo, settings
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import curve, reporting
from markets_workbench.fixed_income.synthetic import config, scores

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps" / "workbench"
PAGE = APP_DIR / "app_pages" / "bond.py"
METHODOLOGY = APP_DIR / "app_pages" / "methodology.py"


def _navigation(folder: Path) -> Path:
    """A main script that registers the Bond page (the default) and the Methodology page."""
    script = folder / "navigation.py"
    script.write_text(
        "import streamlit as st\n\n"
        f"st.navigation([st.Page({str(PAGE)!r}, default=True), st.Page({str(METHODOLOGY)!r})]).run()\n",
        encoding="utf-8",
    )
    return script


@pytest.fixture
def workbench(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(APP_DIR))
    workspace = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), workspace)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(workspace))
    monkeypatch.delenv(settings.DEMO_ENV, raising=False)
    common = importlib.import_module("common")
    folder = workspace / "bonds"
    monkeypatch.setattr(common, "CONTENT_DIR", workspace)
    monkeypatch.setattr(common, "BOND_DIR", folder)
    monkeypatch.setattr(common, "SCREEN_CSV", workspace / "screen.csv")
    defaults = folder / bc.DEFAULTS_FILENAME
    defaults.write_text(bc.default_path().read_text(), encoding="utf-8")
    scores().write_csv(workspace / "screen.csv")
    monkeypatch.setattr(
        curve, "fetch_oas_history", lambda bucket: pl.DataFrame(schema=curve.OAS_SCHEMA)
    )
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda as_of=None: None)
    script = _navigation(tmp_path)
    st.cache_data.clear()

    def seed(name="ABC_2031", quote=None, source=None):
        cfg = config()
        if quote is not None:
            cfg = replace(cfg, market=replace(cfg.market, clean_price=quote))
        if source is not None:
            cfg = replace(cfg, market=replace(cfg.market, source=source))
        path = folder / f"{name}.toml"
        path.write_text(reporting.effective_inputs(bc.run(cfg)), encoding="utf-8")
        return path

    def open_page():
        app = AppTest.from_file(str(script), default_timeout=60)
        app.run()
        assert not app.exception, app.exception
        return app

    yield open_page, seed, common, defaults
    st.cache_data.clear()


@pytest.fixture
def downloads(monkeypatch):
    """{file name: (MIME type, bytes)} of each file a download button hands to Streamlit."""
    captured = {}
    original = MediaFileManager.add

    def record(
        self, path_or_data, mimetype, coordinates, file_name=None, is_for_static_download=False
    ):
        if is_for_static_download:
            captured[file_name] = (mimetype, bytes(path_or_data))
        return original(
            self,
            path_or_data,
            mimetype,
            coordinates,
            file_name=file_name,
            is_for_static_download=is_for_static_download,
        )

    monkeypatch.setattr(MediaFileManager, "add", record)
    return captured


def test_empty_and_malformed_files(workbench):
    open_page, seed, common, _ = workbench
    (common.BOND_DIR / "acme_2031.toml").unlink()
    app = open_page()
    assert any("No bond files" in i.value for i in app.info)
    assert "just bond NAME --scaffold" in app.code[0].value
    path = seed()
    path.write_text("[broken", encoding="utf-8")
    app = open_page()
    assert app.error and not app.get("download_button")
    assert app.error[0].value.startswith("Cannot load ABC_2031.toml")
    assert not app.exception


def test_the_example_bond_renders_on_its_own_curve(workbench, downloads):
    open_page, _, _, _ = workbench
    app = open_page()
    assert app.selectbox(key="bond_name").value == "acme_2031"
    assert not app.error
    assert any("Curve: 2026-11-18 (user)" in c.value for c in app.caption)
    assert app.number_input(key="bond_price").value == pytest.approx(99.10)
    assert app.number_input(key="bond_horizon").value == 12
    # Download names follow the export convention: the stem in capitals.
    assert set(downloads) == {"ACME_2031_summary_2026-11-18.md", "ACME_2031_2026-11-18.zip"}
    # The example's issuer has no screen row, and the page says so rather than failing.
    assert any("Issuer comparisons unavailable" in i.value for i in app.info)


def test_live_controls_downloads_and_reset(workbench, downloads):
    open_page, seed, _, _ = workbench
    path = seed()
    original = path.read_bytes()
    app = open_page()
    assert app.selectbox(key="bond_name").value == "ABC_2031"
    app.number_input(key="bond_price").set_value(98.0).run()
    app.date_input(key="bond_settlement").set_value(date(2026, 12, 15)).run()
    app.number_input(key="bond_horizon").set_value(9).run()
    assert not app.exception and not app.error
    assert any("What-if overrides" in i.value for i in app.info)
    md = downloads["ABC_2031_summary_2026-12-15.md"][1].decode()
    assert "98.000" in md and "What-if" in md
    mime, blob = downloads["ABC_2031_2026-12-15.zip"]
    assert mime == "application/zip"
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        snapshot = tomllib.loads(archive.read("inputs_2026-12-15.toml").decode())
        assert snapshot["market"]["clean_price"] == 98
        assert snapshot["horizon"]["years"] == 0.75
        assert "measures_2026-12-15.csv" in archive.namelist()
    assert path.read_bytes() == original
    app.button(key="bond_reset").click().run()
    assert app.number_input(key="bond_price").value == pytest.approx(config().market.clean_price)
    assert app.number_input(key="bond_horizon").value == 12
    assert app.date_input(key="bond_settlement").value == config().market.settlement


def test_file_selection_edits_defaults_and_page_return_reset_stale_state(workbench):
    open_page, seed, _, defaults = workbench
    path = seed()
    seed("SECOND", 102)
    app = open_page()
    app.number_input(key="bond_price").set_value(98.0).run()
    app.selectbox(key="bond_name").select("SECOND").run()
    assert app.number_input(key="bond_price").value == 102
    app.selectbox(key="bond_name").select("ABC_2031").run()
    assert app.number_input(key="bond_price").value == pytest.approx(config().market.clean_price)
    saved = '"clean_price" = 91.88910422064497'
    assert saved in path.read_text()
    path.write_text(path.read_text().replace(saved, '"clean_price" = 99.0'), encoding="utf-8")
    app.run()
    assert app.number_input(key="bond_price").value == 99
    app.number_input(key="bond_price").set_value(98.0).run()
    defaults.write_text(defaults.read_text() + "\n# defaults edited\n", encoding="utf-8")
    app.run()
    assert app.number_input(key="bond_price").value == 99
    app.switch_page(str(METHODOLOGY)).run()
    assert not app.exception
    app.switch_page(str(PAGE)).run()
    assert not app.exception
    assert app.number_input(key="bond_price").value == 99


def test_issuer_credit_comes_from_the_workspace_screen(workbench):
    open_page, seed, _, _ = workbench
    seed()
    app = open_page()
    assert not any("Issuer comparisons unavailable" in i.value for i in app.info)
    assert any(c.value.startswith("ABC: Technology / corporate") for c in app.caption)


def test_missing_issuer_and_explicit_offline_mode(workbench):
    open_page, seed, common, _ = workbench
    seed()
    common.SCREEN_CSV.unlink()
    app = open_page()
    app.toggle(key="bond_use_fred").set_value(False).run()
    assert not app.exception and not app.error
    assert any("Issuer comparisons unavailable" in i.value for i in app.info)
    assert app.get("download_button")


def test_invalid_live_horizon_removes_downloads(workbench, monkeypatch):
    open_page, seed, common, _ = workbench
    seed()
    app = open_page()
    monkeypatch.setattr(
        common, "bond_sources", lambda *args: pytest.fail("invalid horizon source request")
    )
    app.number_input(key="bond_horizon").set_value(120).run()
    assert app.error and not app.get("download_button")
    assert "do not solve" in app.error[0].value
    assert not app.exception


@pytest.mark.parametrize("bad_screen", ["unreadable", "schema"])
def test_broken_optional_screen_does_not_block_analysis(workbench, bad_screen):
    open_page, seed, common, _ = workbench
    seed()
    text = "ticker,sector\nABC,Technology,extra,fields\n" if bad_screen == "unreadable" else "x\n1\n"
    common.SCREEN_CSV.write_text(text, encoding="utf-8")
    app = open_page()
    assert not app.exception and not app.error
    assert any("Optional issuer data unavailable" in w.value for w in app.warning)
    assert app.get("download_button")


def test_offline_choice_survives_file_changes_defaults_edits_and_reset(workbench, monkeypatch):
    open_page, seed, _, defaults = workbench
    seed()
    other = seed("SECOND", 102)
    app = open_page()
    app.toggle(key="bond_use_fred").set_value(False).run()
    monkeypatch.setattr(curve, "fetch_oas_history", lambda bucket: pytest.fail("offline FRED"))
    app.selectbox(key="bond_name").select("SECOND").run()
    other.write_text(other.read_text() + "\n# edited\n", encoding="utf-8")
    app.run()
    defaults.write_text(defaults.read_text() + "\n# edited\n", encoding="utf-8")
    app.run()
    app.button(key="bond_reset").click().run()
    assert app.toggle(key="bond_use_fred").value is False
    assert not app.exception and not app.error


def test_earlier_settlement_removes_stale_downloads(workbench):
    open_page, seed, _, _ = workbench
    seed()
    app = open_page()
    # The file's curve is dated 2026-11-15, so a day earlier has no curve yet.
    app.date_input(key="bond_settlement").set_value(date(2026, 11, 14)).run()
    assert app.error and not app.get("download_button") and not app.exception


def test_a_restricted_quote_source_carries_into_the_downloads(workbench, downloads):
    open_page, seed, _, _ = workbench
    seed(quote=102, source="yfinance")
    app = open_page()
    assert app.number_input(key="bond_price").value == 102
    assert not app.error and not app.exception
    assert "102.000" in downloads["ABC_2031_summary_2026-11-15.md"][1].decode()
    with zipfile.ZipFile(io.BytesIO(downloads["ABC_2031_2026-11-15.zip"][1])) as archive:
        snapshot = tomllib.loads(archive.read("inputs_2026-11-15.toml").decode())
        measures = pl.read_csv(archive.read("measures_2026-11-15.csv"))
    assert snapshot["market"]["clean_price"] == 102
    assert snapshot["market"]["source"] == "yfinance"
    assert "yfinance" in measures.get_column("source").to_list()
    assert all("yfinance" not in name.lower() for name in downloads)
