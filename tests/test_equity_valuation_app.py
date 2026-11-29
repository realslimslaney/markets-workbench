"""AppTest regressions for the Valuation page, ``apps/workbench/app_pages/valuation.py``.

Each test runs the page on a copy of the example workspace (which holds ``ACME.toml``) with
a synthetic ``screen.csv`` and, usually, one more valuation file seeded from a screen row
through the library. The page runs inside a small navigation script beside the Methodology
page, so a round trip to another page can be tested, and is driven as a user would.
"""

from __future__ import annotations

import dataclasses
import importlib
import io
import json
import shutil
from datetime import date
from pathlib import Path

import openpyxl
import polars as pl
import pytest
import streamlit as st
from streamlit.runtime.media_file_manager import MediaFileManager
from streamlit.testing.v1 import AppTest

from markets_workbench import demo, settings
from markets_workbench.equity import downloads, paths, terminal
from markets_workbench.equity import valuation_config as vc
from markets_workbench.equity import valuation_live as live

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps" / "workbench"
PAGE = APP_DIR / "app_pages" / "valuation.py"
METHODOLOGY = APP_DIR / "app_pages" / "methodology.py"
RF, ERP = 0.04, 0.05
AS_OF = "2026-09-30"

ROW = {
    "ticker": "ABC",
    "company_name": "ABC Corp",
    "sector": "Industrials",
    "theme": "corporate",
    "as_of": AS_OF,
    "close": 50.0,
    "shares": 105e6,
    "diluted_shares_fy": 100e6,
    "market_cap": 5e9,
    "revenue_ttm": 2e9,
    "revenue_fy": 1.9e9,
    "revenue_ttm_yoy": 0.12,
    "revenue_cagr_2y": 0.10,
    "operating_margin_ttm": 0.18,
    "ebit_margin_fy": 0.15,
    "da_fy": 95e6,
    "capex_fy": 133e6,
    "ebitda_fy": 380e6,
    "nopat_tax_rate": 0.24,
    "interest_expense_fy": 50e6,
    "total_debt": 1e9,
    "net_cash": -600e6,
    "equity_fye": 1.5e9,
    "common_equity_q": 1.45e9,  # insurer book seeds from common equity
    "beta": 1.2,
    "net_income_ttm": 210e6,
    "net_income_common_ttm": 205e6,
    "dividends_fy": 80e6,
    "roe_fy": 0.14,
}
#: Screen rows: ticker, theme, passes_filters, composite, ev_ebitda_fy, ev_sales_ttm, pe_ttm, pb.
SCREEN = [
    ("ABC", "corporate", True, 70.0, 10.0, 2.0, 20.0, 3.0),
    ("XYZ", "corporate", True, 80.0, 12.0, 2.5, 25.0, 3.5),
    ("BLTZ", "corporate", True, 60.0, 8.0, 1.5, 15.0, 2.0),
    ("CORA", "insurance_life", True, 50.0, None, None, 9.0, 1.1),
]


def _scores() -> pl.DataFrame:
    rows = []
    for ticker, theme, passes, composite, ev_ebitda, ev_sales, pe, pb in SCREEN:
        rows.append(
            {
                **ROW,
                "ticker": ticker,
                "company_name": f"{ticker} Corp",
                "theme": theme,
                "passes_filters": passes,
                "composite": composite,
                "ev_ebitda_fy": ev_ebitda,
                "ev_sales_ttm": ev_sales,
                "pe_ttm": pe,
                "pb": pb,
            }
        )
    return pl.DataFrame(rows)


def _write_screen(workspace: Path, frame: pl.DataFrame) -> None:
    """``screen.csv`` as the Start page writes it: one row per company with the run's rates."""
    frame.with_columns(
        pl.lit(RF).alias("risk_free"), pl.lit(ERP).alias("equity_risk_premium")
    ).write_csv(workspace / "screen.csv")


def _seed(folder: Path, **changes) -> Path:
    row = {**ROW, **changes}
    data = vc.scaffold(row, risk_free=RF, equity_risk_premium=ERP, as_of=AS_OF)
    return vc.write_scaffold(folder / f"{row['ticker']}.toml", data)


def _navigation(folder: Path) -> Path:
    """A main script that registers the Valuation page (the default) and the Methodology page."""
    script = folder / "navigation.py"
    script.write_text(
        "import streamlit as st\n\n"
        f"st.navigation([st.Page({str(PAGE)!r}, default=True), st.Page({str(METHODOLOGY)!r})]).run()\n",
        encoding="utf-8",
    )
    return script


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A workspace copy with the screen; returns (open_page, valuation_dir)."""
    monkeypatch.syspath_prepend(str(APP_DIR))
    workspace = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), workspace)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(workspace))
    monkeypatch.delenv(settings.DEMO_ENV, raising=False)
    common = importlib.import_module("common")
    valuation_dir = workspace / "valuation"
    monkeypatch.setattr(common, "CONTENT_DIR", workspace)
    monkeypatch.setattr(common, "VALUATION_DIR", valuation_dir)
    monkeypatch.setattr(common, "BOND_DIR", workspace / "bonds")
    monkeypatch.setattr(common, "SCREEN_CSV", workspace / "screen.csv")
    _write_screen(workspace, _scores())
    script = _navigation(tmp_path)
    st.cache_data.clear()

    def _open(session: dict | None = None) -> AppTest:
        app = AppTest.from_file(str(script), default_timeout=60)
        for key, value in (session or {}).items():
            app.session_state[key] = value
        app.run()
        assert not app.exception, app.exception
        return app

    yield _open, valuation_dir
    st.cache_data.clear()


@pytest.fixture
def saved_files(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str | None, str, bytes]]:
    """(file name, MIME type, bytes) of each file a download button hands to Streamlit.

    AppTest keeps no media manager after a run, so the files are recorded as they are added.
    """
    saved: list[tuple[str | None, str, bytes]] = []
    add = MediaFileManager.add

    def _add(self, path_or_data, mimetype, coordinates, file_name=None, is_for_static_download=False):
        if is_for_static_download:
            saved.append((file_name, mimetype, path_or_data))
        return add(
            self,
            path_or_data,
            mimetype,
            coordinates,
            file_name=file_name,
            is_for_static_download=is_for_static_download,
        )

    monkeypatch.setattr(MediaFileManager, "add", _add)
    return saved


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _config(folder: Path, ticker: str = "ABC") -> vc.ValuationConfig:
    return vc.load_config(folder / f"{ticker}.toml")


def test_target_renders_from_the_file(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    expected = vc.run(_config(folder)).target
    assert expected is not None
    assert _metric(at, "Target price") == f"${expected.target:,.2f}"
    assert at.selectbox(key="valuation_ticker").value == "ABC"
    assert at.selectbox(key="valuation_ticker").options == ["ABC", "ACME"]
    # The file's values seed the controls: each path starts in File mode at the file's ends.
    config = _config(folder)
    growth = config.dcf["revenue_growth"]
    assert at.selectbox(key="p_revenue_growth_mode").value == "File"
    assert at.slider(key="p_revenue_growth_start").value == pytest.approx(growth[0])
    assert at.slider(key="p_revenue_growth_end").value == pytest.approx(growth[-1])
    assert at.slider(key="p_ebit_margin_start").value == pytest.approx(0.15)
    assert at.slider(key="v_horizon").value == len(growth) == 5
    assert at.slider(key="v_wacc").value == pytest.approx(config.wacc_result().wacc)
    # File mode leaves the shape sliders off and shows no TOML line.
    assert at.slider(key="p_ebit_margin_start").disabled
    assert at.slider(key="p_ebit_margin_curve").disabled
    assert not at.code
    # Only the inputs the file sets get a builder (the scaffold sets no working capital).
    assert "nwc_pct_revenue" not in config.dcf
    with pytest.raises(KeyError):
        at.selectbox(key="p_nwc_pct_revenue_mode")


def test_the_example_file_renders_with_its_shapes(setup) -> None:
    open_page, folder = setup
    at = open_page({"valuation_ticker": "ACME"})
    assert not at.error
    config = _config(folder, "ACME")
    expected = vc.run(config).target
    assert expected is not None
    assert _metric(at, "Target price") == f"${expected.target:,.2f}"
    assert _metric(at, "Price") == "$48.20"
    # A shape the file writes seeds its own mode; a plain number stays in File mode.
    assert at.selectbox(key="p_revenue_growth_mode").value == "Linear"
    assert at.slider(key="p_revenue_growth_start").value == pytest.approx(0.07)
    assert at.slider(key="p_revenue_growth_end").value == pytest.approx(0.03)
    assert at.selectbox(key="p_ebit_margin_mode").value == "Linear"
    assert at.selectbox(key="p_tax_rate_mode").value == "File"
    assert at.slider(key="v_horizon").value == 10
    assert at.slider(key="v_sales_to_capital").value == pytest.approx(1.6)
    # The example's reverse-DCF file describes the same company with the same inputs.
    captions = [c.value for c in at.caption]
    assert any(
        "Shared inputs agree with the reverse DCF file (`implied/acme.toml`)" in c for c in captions
    )
    assert any("`workspace/valuation/ACME.toml`" in c for c in captions)


def test_a_file_that_does_not_parse_shows_its_error(setup) -> None:
    open_page, folder = setup
    (folder / "ABC.toml").write_text("[company\n", encoding="utf-8")
    at = open_page()
    assert at.error and at.error[0].value.startswith("`workspace/valuation/ABC.toml`:")
    assert not at.metric


def test_a_linear_margin_path_moves_the_target_and_reset_restores_it(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    before = _metric(at, "Target price")

    at.selectbox(key="p_ebit_margin_mode").select("Linear").run()
    assert not at.exception
    # Start and end are both the file's 15%, so nothing has moved yet.
    assert _metric(at, "Target price") == before
    assert not at.slider(key="p_ebit_margin_end").disabled
    assert at.slider(key="p_ebit_margin_curve").disabled

    at.slider(key="p_ebit_margin_end").set_value(0.25).run()
    assert not at.exception
    path = paths.expand(paths.PathSpec("linear", start=0.15, end=0.25), 5)
    moved = live.run_live(_config(folder), {"ebit_margin": path}).target
    assert moved is not None
    assert _metric(at, "Target price") == f"${moved.target:,.2f}"
    assert _metric(at, "Target price") != before
    assert [c.value for c in at.code] == [
        'ebit_margin = { shape = "linear", start = 0.15, end = 0.25 }'
    ]

    _button(at, "Reset assumptions").click().run()
    assert not at.exception
    assert _metric(at, "Target price") == before
    assert at.selectbox(key="p_ebit_margin_mode").value == "File"
    assert at.slider(key="p_ebit_margin_end").value == pytest.approx(0.15)
    assert not at.code


def test_a_curve_bends_the_linear_path(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    at.selectbox(key="p_ebit_margin_mode").select("Curve").run()
    at.slider(key="p_ebit_margin_end").set_value(0.25).run()
    at.slider(key="p_ebit_margin_curve").set_value(2.0).run()
    assert not at.exception
    path = paths.expand(paths.PathSpec("curve", start=0.15, end=0.25, curvature=2.0), 5)
    moved = live.run_live(_config(folder), {"ebit_margin": path}).target
    assert moved is not None
    assert _metric(at, "Target price") == f"${moved.target:,.2f}"
    assert [c.value for c in at.code] == [
        'ebit_margin = { shape = "curve", start = 0.15, end = 0.25, curvature = 2.0 }'
    ]


def test_round_trip_to_another_page_refills_the_controls(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    before = _metric(at, "Target price")
    at.selectbox(key="p_ebit_margin_mode").select("Flat").run()
    at.slider(key="p_ebit_margin_start").set_value(0.30).run()
    assert _metric(at, "Target price") != before
    at.switch_page(str(METHODOLOGY)).run()
    assert not at.exception
    at.switch_page(str(PAGE)).run()
    assert not at.exception
    assert at.selectbox(key="p_ebit_margin_mode").value == "File"
    assert at.slider(key="p_ebit_margin_start").value == pytest.approx(0.15)
    assert _metric(at, "Target price") == before


def test_horizon_slider_resamples_the_file_paths(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    before = _metric(at, "Target price")
    at.slider(key="v_horizon").set_value(8).run()
    assert not at.exception
    moved = live.run_live(_config(folder), {"horizon": 8})
    assert moved.projection.height == 8 and moved.target is not None
    assert _metric(at, "Target price") == f"${moved.target.target:,.2f}"
    assert _metric(at, "Target price") != before
    codes = [c.value for c in at.code]
    # The horizon and the listed growth path both need new lines in the file; the flat
    # margin does not.
    assert codes[0] == "horizon = 8"
    assert [c.split(" = ")[0] for c in codes[1:]] == ["revenue_growth"]
    assert at.slider(key="p_revenue_growth_end").label == "End (year 8)"

    at.segmented_control[0].set_value("Projection").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 8

    _button(at, "Reset assumptions").click().run()
    assert at.slider(key="v_horizon").value == 5
    assert _metric(at, "Target price") == before


def test_table_mode_starts_from_the_file_path(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    before = _metric(at, "Target price")
    at.selectbox(key="p_revenue_growth_mode").select("Table").run()
    assert not at.exception
    growth = _config(folder).dcf["revenue_growth"]
    editors = [d.value for d in at.dataframe if list(d.value.columns) == ["year", "value"]]
    assert len(editors) == 1
    assert editors[0]["year"].tolist() == [1, 2, 3, 4, 5]
    assert editors[0]["value"].tolist() == pytest.approx(list(growth))
    # Untouched, the table is the file's path, so the run is the file's run.
    assert _metric(at, "Target price") == before
    (code,) = at.code
    assert code.value.startswith("revenue_growth = [")


def test_a_shape_in_the_file_seeds_its_mode(setup) -> None:
    open_page, folder = setup
    path = _seed(folder)
    text = path.read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("ebit_margin = "))
    shape = 'ebit_margin = { shape = "curve", start = 0.1, end = 0.2, curvature = 2.0 }'
    path.write_text(text.replace(line, shape), encoding="utf-8")
    config = _config(folder)
    assert config.dcf_shapes["ebit_margin"].shape == "curve"
    expected = vc.run(config).target
    assert expected is not None

    at = open_page()
    assert at.selectbox(key="p_ebit_margin_mode").value == "Curve"
    assert at.slider(key="p_ebit_margin_start").value == pytest.approx(0.10)
    assert at.slider(key="p_ebit_margin_end").value == pytest.approx(0.20)
    assert at.slider(key="p_ebit_margin_curve").value == pytest.approx(2.0)
    # The seeded shape is the file's own path, so the page runs the file as written.
    assert _metric(at, "Target price") == f"${expected.target:,.2f}"
    assert [c.value for c in at.code] == [shape]


def test_exit_slider_appears_once_the_paths_imply_a_multiple(setup) -> None:
    open_page, folder = setup
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP, as_of=AS_OF)
    data["dcf"].update(ebit_margin=-0.10)
    for name in ("bull", "bear"):
        data["scenarios"][name].pop("ebit_margin", None)
    vc.write_scaffold(folder / "ABC.toml", data)
    config = _config(folder)
    base = vc.run(config)
    assert live.exit_available(config) and live.defaults(config, base)["exit_ev_ebitda"] is None

    at = open_page()
    assert not at.exception and not at.error
    with pytest.raises(KeyError):
        at.slider(key="v_exit_ev_ebitda")
    # The file has da_pct_revenue, so the page must not ask for it; the paths imply no multiple.
    captions = [c.value for c in at.caption]
    assert any("Exit multiple: none to offer" in c for c in captions)
    assert not any("add da_pct_revenue" in c for c in captions)

    at.selectbox(key="p_ebit_margin_mode").select("Flat").run()
    at.slider(key="p_ebit_margin_start").set_value(0.20).run()
    assert not at.exception and not at.error
    assert not any("Exit multiple: none to offer" in c.value for c in at.caption)
    trial = live.run_live(config, {"ebit_margin": (0.20,) * 5})
    implied = live.implied_exit(trial)
    assert implied is not None
    assert at.slider(key="v_exit_ev_ebitda").value == pytest.approx(max(implied, live.EXIT_FLOOR))
    assert any("implies no exit multiple" in c.value for c in at.caption)

    _button(at, "Reset assumptions").click().run()
    assert not at.exception and not at.error
    with pytest.raises(KeyError):
        at.slider(key="v_exit_ev_ebitda")


def test_exit_caption_asks_for_da_only_when_the_file_lacks_it(setup) -> None:
    open_page, folder = setup
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP, as_of=AS_OF)
    # Without D&A the file reinvests through sales-to-capital, and no EBITDA exit can be valued.
    data["dcf"].pop("da_pct_revenue")
    data["dcf"].pop("capex_pct_revenue")
    data["dcf"]["sales_to_capital"] = 2.0
    vc.write_scaffold(folder / "ABC.toml", data)
    assert not live.exit_available(_config(folder))

    at = open_page()
    assert not at.exception and not at.error
    captions = [c.value for c in at.caption]
    assert any("add da_pct_revenue" in c for c in captions)
    assert not any("Exit multiple: none to offer" in c for c in captions)


def test_sensitivity_view_draws_a_per_share_heatmap(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    at.segmented_control[0].set_value("Sensitivity").run()
    assert not at.exception
    traces = [
        trace for chart in at.get("plotly_chart") for trace in json.loads(chart.proto.spec)["data"]
    ]
    heat = next(t for t in traces if t["type"] == "heatmap")
    cells = [text for row in heat["text"] for text in row if text]
    assert cells and all(text.startswith("$") for text in cells)
    assert heat["zmid"] == pytest.approx(50.0)  # centered on the price

    at.selectbox(key="valuation_grid").select("ebit_margin_by_revenue_growth").run()
    assert not at.exception
    spec = json.loads(at.get("plotly_chart")[0].proto.spec)
    assert spec["layout"]["yaxis"]["ticktext"][0].endswith("%")


def test_every_view_renders(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    for view in ("Summary", "Projection", "Scenarios", "Sensitivity", "Peers", "Quality"):
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, view
        for chart in at.get("plotly_chart"):
            assert json.loads(chart.proto.spec)["layout"]["paper_bgcolor"] == terminal.BACKGROUND
    # The projection draws its dollars and its rates as line charts.
    at.segmented_control[0].set_value("Projection").run()
    assert len(at.get("vega_lite_chart")) == 2
    # Peers: XYZ and BLTZ share ABC's sector and lens and pass the filters; CORA is an insurer.
    at.segmented_control[0].set_value("Peers").run()
    assert at.dataframe[0].value["ticker"].tolist() == ["XYZ", "BLTZ"]


def test_clearing_the_view_shows_the_summary(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    # Clicking the selected view clears the control, which left the page blank.
    at.segmented_control[0].set_value(None).run()
    assert not at.exception
    assert at.segmented_control[0].value is None
    assert list(at.dataframe[0].value.columns) == ["model", "value_per_share", "upside_vs_price"]
    assert any("Peer values apply the median multiple" in c.value for c in at.caption)
    (chart,) = at.get("plotly_chart")
    assert json.loads(chart.proto.spec)["data"][0]["type"] == "scatter"


def _crowded_scores(middle_pe: float) -> pl.DataFrame:
    """ABC and 30 passing peers with P/E 1 to 30, P15's P/E set to ``middle_pe``."""
    peers = pl.DataFrame(
        {
            **{k: [v] * 30 for k, v in ROW.items()},
            "ticker": [f"P{i:02d}" for i in range(1, 31)],
            "company_name": [f"P{i:02d} Corp" for i in range(1, 31)],
            "passes_filters": [True] * 30,
            "composite": [50.0] * 30,
            "ev_ebitda_fy": [10.0] * 30,
            "ev_sales_ttm": [2.0] * 30,
            "pe_ttm": [middle_pe if i == 15 else float(i) for i in range(1, 31)],
            "pb": [3.0] * 30,
        }
    )
    return pl.concat([_scores().filter(pl.col("ticker") == "ABC"), peers], how="diagonal_relaxed")


def _peer_pe(at: AppTest) -> float:
    table = at.dataframe[0].value
    return float(table.loc[table["model"] == "Peers, P/E", "value_per_share"].iloc[0])


def test_a_middle_peer_change_reruns_the_models(setup) -> None:
    # Streamlit hashes a polars frame from a printout of its first and last ten rows, so
    # a change to a middle peer once returned the cached, stale run.
    open_page, folder = setup
    workspace = folder.parent
    _seed(folder)
    _write_screen(workspace, _crowded_scores(15.0))
    at = open_page()
    peers = vc.peers_for(_crowded_scores(15.0), "ABC")
    assert peers.height == 30 and peers["pe"][14] == 15.0  # row 15 of 30: not printed
    before = _peer_pe(at)

    _write_screen(workspace, _crowded_scores(1000.0))
    importlib.import_module("common").screen_scores.clear()  # the runs stay cached
    at.run()
    assert not at.exception
    config = _config(folder)
    new_peers = vc.peers_for(_crowded_scores(1000.0), "ABC")
    base = vc.run(config, new_peers)
    expected = live.run_live(
        config, live.changes(config, base, live.defaults(config, base)), new_peers
    )
    peer_pe = expected.summary().filter(pl.col("model") == "peer_pe")["value_per_share"][0]
    assert _peer_pe(at) == pytest.approx(peer_pe)
    assert _peer_pe(at) != pytest.approx(before)


def test_a_near_zero_implied_exit_multiple_renders_and_resets(setup) -> None:
    open_page, folder = setup
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP, as_of=AS_OF)
    data["dcf"].update(
        revenue_growth=0.0,
        ebit_margin=0.10,
        tax_rate=0.25,
        wacc=0.09,
        terminal_growth=0.02,
        capex_pct_revenue=0.1249,
        da_pct_revenue=0.05,
    )
    vc.write_scaffold(folder / "ABC.toml", data)
    at = open_page()  # rounded to 0.0x the exit slider once failed here
    assert not at.error
    exit_slider = at.slider(key="v_exit_ev_ebitda")
    assert exit_slider.value == live.EXIT_FLOOR
    assert exit_slider.min > 0
    assert any("0.5x floor" in c.value for c in at.caption)

    exit_slider.set_value(3.0).run()
    assert not at.exception
    _button(at, "Reset assumptions").click().run()
    assert not at.exception and not at.error
    assert at.slider(key="v_exit_ev_ebitda").value == live.EXIT_FLOOR


def test_scaffold_button_writes_a_file_for_another_ticker(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    # Names in the screen without a file, passing names first by composite.
    assert at.selectbox(key="valuation_scaffold_ticker").options == ["XYZ", "BLTZ", "CORA"]
    at.selectbox(key="valuation_scaffold_ticker").select("XYZ").run()
    _button(at, "Scaffold from the screen").click().run()
    assert not at.exception

    written = folder / "XYZ.toml"
    assert written.exists()
    config = vc.load_config(written)
    assert config.company.ticker == "XYZ"
    # The rates come from the screen row the Start page wrote.
    assert config.wacc.risk_free == RF and config.wacc.equity_risk_premium == ERP
    assert at.selectbox(key="valuation_ticker").value == "XYZ"
    assert any("Wrote XYZ.toml" in s.value for s in at.success)


def test_no_files_offers_the_scaffold(setup) -> None:
    open_page, folder = setup
    (folder / "ACME.toml").unlink()
    at = open_page()
    assert any("No valuation files yet" in i.value for i in at.info)
    # Passing names first, by composite: XYZ (80) leads.
    assert at.selectbox(key="valuation_scaffold_ticker").value == "XYZ"


def test_no_screen_means_nothing_to_scaffold(setup) -> None:
    open_page, folder = setup
    (folder.parent / "screen.csv").unlink()
    at = open_page()
    assert at.selectbox(key="valuation_ticker").value == "ACME"
    assert any("No companies to scaffold from yet" in c.value for c in at.caption)
    with pytest.raises(KeyError):
        at.selectbox(key="valuation_scaffold_ticker")
    at.segmented_control[0].set_value("Peers").run()
    assert any("No screen outputs, so no peers." in i.value for i in at.info)


def test_company_page_choice_sets_the_default(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    _seed(folder, ticker="XYZ", company_name="XYZ Corp")
    at = open_page({"company_ticker": "XYZ"})
    assert at.selectbox(key="valuation_ticker").value == "XYZ"


def test_insurer_leads_with_residual_income(setup) -> None:
    open_page, folder = setup
    _seed(folder, ticker="CORA", company_name="CORA Corp", theme="insurance_life")
    at = open_page({"valuation_ticker": "CORA"})
    result = vc.run(_config(folder, "CORA"))
    assert result.residual_income is not None
    per_share = result.residual_income.value / result.config.market.shares
    assert _metric(at, "Target price (residual income)") == f"${per_share:,.2f}"
    assert _metric(at, "Justified P/B") == f"{result.residual_income.value_to_book:.2f}x"
    labels = [m.label for m in at.metric]
    assert labels.index("Target price (residual income)") < labels.index("FCFF target (cross-check)")
    table = at.dataframe[0].value
    assert table["model"].iloc[0] == "Residual income"
    assert table["model"].str.endswith("(cross-check)").any()


def _named(wb: openpyxl.Workbook, name: str):
    sheet, coord = wb.defined_names[name].attr_text.split("!")
    return wb[sheet][coord.replace("$", "")].value


def test_download_excel_holds_the_files_base_run(setup, saved_files) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    (button,) = at.download_button
    assert button.label == "Download Excel"
    assert button.proto.ignore_rerun  # on_click="ignore": a click does not rerun the page
    assert any("not the slider values" in c.value for c in at.caption)
    file_name, mime, data = saved_files[-1]
    assert file_name == "ABC.xlsx"
    assert mime == downloads.XLSX_MIME
    wb = openpyxl.load_workbook(io.BytesIO(data), data_only=True)
    assert "Assumptions" in wb.sheetnames
    expected = vc.run(_config(folder)).target
    assert expected is not None
    assert _named(wb, "target_price") == pytest.approx(expected.target)

    # A slider moves the page's target but not the download.
    before = _metric(at, "Target price")
    at.slider(key="v_wacc").set_value(0.12).run()
    assert not at.exception
    assert _metric(at, "Target price") != before
    assert saved_files[-1] == (file_name, mime, data)


def test_a_file_the_workbook_rejects_warns_and_the_page_runs(setup, saved_files) -> None:
    open_page, folder = setup
    path = _seed(folder)
    text = path.read_text(encoding="utf-8")
    assert "[scenarios.bull]" in text
    # The models accept a scenario name with a space; the workbook's selector does not.
    path.write_text(text.replace("[scenarios.bull]", '[scenarios."Bull Case"]'), encoding="utf-8")
    at = open_page()
    assert not at.download_button
    assert not saved_files
    (warning,) = at.warning
    assert warning.value.startswith("Cannot build ABC.xlsx: scenario 'Bull Case'")
    assert "selector" in warning.value
    assert _metric(at, "Target price").startswith("$")


def test_only_a_rejected_file_stays_cached(setup, saved_files, monkeypatch) -> None:
    """A ValueError is cached as the warning; any other build error retries on the next rerun."""
    open_page, folder = setup
    _seed(folder)
    calls: list[str] = []
    failures: list[Exception] = [OSError("disk full")]

    def _flaky(*args, **kwargs) -> bytes:
        calls.append("flaky")
        if failures:
            raise failures.pop()
        return downloads.workbook_bytes(*args, **kwargs)

    flaky = dataclasses.replace(downloads.EXCEL, build=_flaky)
    monkeypatch.setattr(downloads, "DOWNLOADS", (flaky,))
    at = open_page()
    assert [w.value for w in at.warning] == ["Cannot build ABC.xlsx: disk full"]
    assert not at.download_button
    at.run()  # the OSError was not cached, so this rerun builds the file
    assert not at.exception
    assert not at.warning
    (button,) = at.download_button
    assert button.label == "Download Excel"
    assert calls == ["flaky", "flaky"]
    assert saved_files[-1][0] == "ABC.xlsx"

    def _reject(*args, **kwargs) -> bytes:
        calls.append("reject")
        raise ValueError("rejected")

    st.cache_data.clear()
    monkeypatch.setattr(downloads, "DOWNLOADS", (dataclasses.replace(flaky, build=_reject),))
    at = open_page()
    at.run()  # served from the cache: the builder is not called again
    assert not at.exception
    assert [w.value for w in at.warning] == ["Cannot build ABC.xlsx: rejected"]
    assert not at.download_button
    assert calls.count("reject") == 1


def test_sales_to_capital_slider_shows_only_when_the_file_reinvests_by_it(setup) -> None:
    open_page, folder = setup
    _seed(folder)  # capex and D&A present: the scaffold reinvests by capex_pct_revenue
    at = open_page()
    with pytest.raises(KeyError):
        at.slider(key="v_sales_to_capital")

    _seed(folder, ticker="XYZ", da_fy=None)  # no D&A: sales to capital
    config = _config(folder, "XYZ")
    start = config.dcf["sales_to_capital"]
    at = open_page({"valuation_ticker": "XYZ"})
    assert at.selectbox(key="valuation_ticker").value == "XYZ"
    slider = at.slider(key="v_sales_to_capital")
    assert slider.value == pytest.approx(start)
    before = _metric(at, "Target price")
    slider.set_value(4.0).run()
    assert not at.exception
    moved = live.run_live(config, {"sales_to_capital": 4.0}).target
    assert moved is not None
    assert _metric(at, "Target price") == f"${moved.target:,.2f}" != before
    assert any("reinvestment totals" in c.value for c in at.caption)


def _reinvestment_caption(at: AppTest) -> str:
    return next(c.value for c in at.caption if "reinvestment totals" in c.value)


def test_reinvestment_caption_escapes_its_dollar_signs_and_names_the_direction(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    caption = _reinvestment_caption(at)
    # Two bare dollar signs would render the text between them as math.
    assert caption.count("$") == caption.count("\\$") == 2
    assert "revenue rises by" in caption

    at.selectbox(key="p_revenue_growth_mode").select("Flat").run()
    at.slider(key="p_revenue_growth_start").set_value(-0.10).run()
    assert not at.exception
    caption = _reinvestment_caption(at)
    assert "revenue falls by" in caption
    assert "-" not in caption.split("and reinvestment")[0]


def test_a_negative_model_value_carries_a_warning(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    assert not at.warning

    _seed(folder, ticker="XYZ", ebit_margin_fy=-0.20, operating_margin_ttm=-0.20)
    at = open_page({"valuation_ticker": "XYZ"})
    assert not at.exception and not at.error
    texts = [w.value for w in at.warning]
    assert any("not a price target" in t for t in texts)
    assert any("terminal year is at or below zero" in t for t in texts)


def test_shared_inputs_are_compared_with_the_reverse_dcf_file(setup) -> None:
    from tests.test_equity_consistency import _implied

    open_page, folder = setup
    workspace = folder.parent
    _seed(folder)
    at = open_page()
    # No reverse-DCF file for the ticker: the page says nothing about it.
    assert not any("reverse DCF file" in c.value for c in at.caption)
    assert not any("reverse DCF" in e.label for e in at.expander)

    _implied(workspace, _config(folder))
    at = open_page()
    assert any("Shared inputs agree with the reverse DCF file" in c.value for c in at.caption)

    _implied(workspace, _config(folder), horizon=8)
    at = open_page()
    assert not at.exception
    labels = [e.label for e in at.expander]
    assert any(
        label.startswith("1 shared input differs from the reverse DCF file (implied/abc.toml)")
        for label in labels
    )
    table = next(d.value for d in at.dataframe if "Reverse DCF file" in d.value.columns)
    differs = table[table["Status"] == "differs"]
    assert differs["Input"].tolist() == ["Explicit years"]


def test_a_note_in_the_workspace_is_named(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    assert any("No note yet; write one at `workspace/notes/ABC.md`." in c.value for c in at.caption)
    notes = folder.parent / "notes"
    notes.mkdir()
    (notes / "ABC.md").write_text("# ABC\n", encoding="utf-8")
    at = open_page()
    assert any(c.value == "Note: `workspace/notes/ABC.md`." for c in at.caption)


def _stepped_tax(config: vc.ValuationConfig, rise: float, year: int, years: int = 5) -> tuple:
    """The file's tax path with ``rise`` laid over it from 1 January ``year``."""
    shares = live.year_shares(date.fromisoformat(AS_OF), date(year, 1, 1), years)
    return live.step_up(live.file_path(config, "tax_rate", years), rise, shares)


def test_tax_rate_increase_lowers_the_target_and_reset_clears_it(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    config = _config(folder)
    before = _metric(at, "Target price")
    # The increase starts at zero from 2029, so the page opens on the file as written.
    assert at.slider(key="v_tax_step").value == 0.0
    assert at.selectbox(key="v_tax_step_year").value == 2029
    # Five years from 30 September 2026 open their last year in 2030.
    assert [int(x) for x in at.selectbox(key="v_tax_step_year").options] == [2027, 2028, 2029, 2030]
    assert not at.code

    at.slider(key="v_tax_step").set_value(0.03).run()
    assert not at.exception
    path = _stepped_tax(config, 0.03, 2029)
    moved = live.run_live(config, {live.STEP_FIELD: (0.03, date(2029, 1, 1))}).target
    assert moved is not None
    # On the base horizon the dated rise and the stepped path are the same model.
    assert moved.target == pytest.approx(live.run_live(config, {"tax_rate": path}).target.target)
    assert _metric(at, "Target price") == f"${moved.target:,.2f}"
    assert _metric(at, "Target price") != before
    assert [c.value for c in at.code] == [
        f"tax_rate = {paths.to_toml(paths.PathSpec('table', values=path))}"
    ]

    # A later start leaves more years at the old rate, so the target sits between the two.
    at.selectbox(key="v_tax_step_year").select(2030).run()
    assert not at.exception
    later = live.run_live(config, {"tax_rate": _stepped_tax(config, 0.03, 2030)}).target
    assert later is not None and moved.target < later.target
    assert _metric(at, "Target price") == f"${later.target:,.2f}"

    _button(at, "Reset assumptions").click().run()
    assert not at.exception
    assert _metric(at, "Target price") == before
    assert at.slider(key="v_tax_step").value == 0.0
    assert at.selectbox(key="v_tax_step_year").value == 2029
    assert not at.code


def test_tax_rate_increase_sits_on_the_built_tax_path(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    config = _config(folder)

    at.selectbox(key="p_tax_rate_mode").select("Flat").run()
    at.slider(key="p_tax_rate_start").set_value(0.20).run()
    at.slider(key="v_tax_step").set_value(0.05).run()
    assert not at.exception
    shares = live.year_shares(date.fromisoformat(AS_OF), date(2029, 1, 1), 5)
    path = live.step_up((0.20,) * 5, 0.05, shares)
    moved = live.run_live(config, {"tax_rate": path}).target
    assert moved is not None
    assert _metric(at, "Target price") == f"${moved.target:,.2f}"
    # The builder shows its own line and the increase the path the model runs.
    assert [c.value for c in at.code] == [
        'tax_rate = { shape = "flat", start = 0.2 }',
        f"tax_rate = {paths.to_toml(paths.PathSpec('table', values=path))}",
    ]


def test_tax_rate_increase_years_follow_the_horizon(setup) -> None:
    open_page, folder = setup
    _seed(folder)
    at = open_page()
    config = _config(folder)

    at.slider(key="v_tax_step").set_value(0.03).run()
    at.slider(key="v_horizon").set_value(3).run()
    assert not at.exception
    # Three years open their last year in 2028, so 2029 is no longer offered.
    assert [int(x) for x in at.selectbox(key="v_tax_step_year").options] == [2027, 2028]
    assert at.selectbox(key="v_tax_step_year").value == 2027
    path = _stepped_tax(config, 0.03, 2027, years=3)
    moved = live.run_live(config, {"horizon": 3, "tax_rate": path}).target
    assert moved is not None
    assert _metric(at, "Target price") == f"${moved.target:,.2f}"

    at.slider(key="v_horizon").set_value(8).run()
    assert not at.exception
    assert [int(x) for x in at.selectbox(key="v_tax_step_year").options] == list(range(2027, 2034))
    assert at.selectbox(key="v_tax_step_year").value == 2027  # a choice still offered is kept


def test_tax_rate_increase_runs_a_scenario_with_its_own_horizon(setup) -> None:
    open_page, folder = setup
    data = vc.scaffold(ROW, risk_free=RF, equity_risk_premium=ERP, as_of=AS_OF)
    # Flat inputs, so the bear case may run ten years on the file's tax rate.
    for table in (data["dcf"], data["scenarios"]["bull"], data["scenarios"]["bear"]):
        for key, value in list(table.items()):
            if isinstance(value, list):
                table[key] = value[0]
    data["scenarios"]["bear"].update(horizon=10)
    data["scenarios"]["bear"].pop("tax_rate", None)
    vc.write_scaffold(folder / "ABC.toml", data)
    config = _config(folder)

    at = open_page()
    before = _metric(at, "Target price")
    at.slider(key="v_tax_step").set_value(0.03).run()
    assert not at.exception and not at.error
    moved = live.run_live(config, {live.STEP_FIELD: (0.03, date(2029, 1, 1))})
    assert moved.target is not None
    assert _metric(at, "Target price") == f"${moved.target.target:,.2f}"
    assert _metric(at, "Target price") != before
    # The bear case takes the rise in its own third year and holds it through year ten.
    bear = live.apply(config, {live.STEP_FIELD: (0.03, date(2029, 1, 1))}).scenarios["bear"]
    rate = live.first_year(config.dcf["tax_rate"])
    assert bear.overrides["tax_rate"] == pytest.approx(
        (rate, rate, rate + 0.03 * 272 / 365, *(rate + 0.03,) * 7)
    )


def test_tax_rate_increase_needs_a_dated_file(setup) -> None:
    open_page, folder = setup
    path = _seed(folder)
    text = path.read_text(encoding="utf-8")
    undated = text.replace(f'as_of = "{AS_OF}"', 'as_of = ""').replace(
        f'price_date = "{AS_OF}"', 'price_date = ""'
    )
    assert undated.count('= ""') == 2
    path.write_text(undated, encoding="utf-8")
    at = open_page()
    with pytest.raises(KeyError):
        at.slider(key="v_tax_step")
    assert any(c.value.startswith("Tax rate increase: add as_of") for c in at.caption)
