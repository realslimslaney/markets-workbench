"""AppTest regressions for the reverse DCF page, ``apps/workbench/app_pages/implied.py``.

The page reads the configs in ``<workspace>/implied/``. Each test runs it on a copy of the
example workspace (``acme.toml``, money in $ millions) plus two synthetic configs written
here: ``bltz.toml``, a compute-heavy company in dollars with a ``[regulation]``, a
``[commitments]`` and a ``[funding]`` table and its research files, and ``cora.toml``, the
example without a mature cost of capital. The page runs inside a small navigation script
beside the Methodology page and is driven as a user would.
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from markets_workbench import demo, settings
from markets_workbench.equity import funding as fd
from markets_workbench.equity import implied as im
from markets_workbench.equity import implied_charts as charts
from markets_workbench.equity import implied_report as report
from markets_workbench.equity import terminal

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "apps" / "workbench"
PAGE = APP_DIR / "app_pages" / "implied.py"
METHODOLOGY = APP_DIR / "app_pages" / "methodology.py"
EXAMPLE = demo.examples_dir() / "implied" / "acme.toml"
ACME = report.load_config(EXAMPLE)
# With a share count the page reloads the config at the price in its number input, which
# starts at the file's price, so the market label is read the way the page reads it.
MARKET_LABEL, TARGET = next(iter(report.load_config(EXAMPLE, price=ACME.price).market.items()))
IMPLIED_ROW = f"implied at {MARKET_LABEL}"
SLIDER_DEFAULTS = {
    "a_target_margin": ACME.base.target_margin,
    "a_margin_years": ACME.base.margin_years,
    "a_cost_of_capital": ACME.base.cost_of_capital,
    "a_mature_coc": ACME.base.mature_cost_of_capital_value,
    "a_sales_to_capital": ACME.base.sales_to_capital,
    "a_high_growth": ACME.base.high_growth,
    "a_high_years": ACME.base.high_years,
    "a_terminal_growth": ACME.base.terminal_growth,
    "a_failure": ACME.base.failure_probability,
}

#: A fictional compute-heavy company, in dollars: losses today, firm and conditional
#: purchase commitments to 2030 and finance leases in 2028 and 2029. Its [funding] table
#: comes last, so a test can replace it.
BLTZ_TOML = """[company]
ticker = "BLTZ"
name = "Bolt Compute Corp."
as_of = "2026-06-30"
source = "Synthetic test company"

[base]
revenue = 10.0e9
operating_margin = -0.10
high_growth = 0.35
high_years = 5
horizon = 10
target_margin = 0.30
margin_years = 6
sales_to_capital = 1.5
tax_rate = 0.21
cost_of_capital = 0.11
mature_cost_of_capital = 0.09
terminal_growth = 0.03
cash = 30.0e9
debt = 5.0e9
shares = 2.0e9

[market]
price = 60.0
price_date = "2026-06-30"

[scenarios.slow]
description = "Growth stalls and the commitments sit unused."
source = "Synthetic test case"
high_growth = 0.10
target_margin = 0.12

[scenarios.fast]
description = "Growth runs ahead of the commitments."
source = "Synthetic test case"
high_growth = 0.50

[weights]
slow = 0.5
fast = 0.5

[regulation]
event_year = 3
probability = 0.3

[regulation.branches.price_cap]
probability = 0.5
shock_margin_delta = -0.05

[regulation.branches.slower_sales]
probability = 0.5
shock_growth_delta = -0.10

[commitments]
file = "BLTZ_commitments.csv"
compute_ratio = 0.4
conditional_weight = 0.5
stated_total_usd_m = 57000
stated_conditional_usd_m = 8000
discount_rate = 0.072
capital_floor = true

[funding]
minimum_cash = 5.0e9
"""
BLTZ_COMMITMENTS = """year_start,year_end,category,flow,certainty,timing,amount_usd_m,counterparty,source_id,note
2026,2026,purchase_commitment,operating,firm,filed,1000,,S1,fourth quarter
2027,2027,purchase_commitment,operating,firm,filed,6000,,S1,
2028,2028,purchase_commitment,operating,firm,filed,8000,,S1,
2029,2029,purchase_commitment,operating,firm,filed,9000,,S1,
2030,2030,purchase_commitment,operating,firm,filed,9000,,S1,
2027,2030,lease_not_commenced,operating,conditional,window,8000,Lessor A,S1,
2028,2029,finance_lease,capital,firm,filed,16000,Lessor B,S1,
"""
BLTZ_SOURCES = (
    "source_id,theme,kind,publisher,title,published,url,retrieved,summary\n"
    "S1,primary_filings,primary,Synthetic,Synthetic filing,2026,https://example.com/bltz,"
    "2026-11-10,Synthetic test source\n"
)
#: The example without a mature cost of capital, which then follows the cost of capital.
CORA_TOML = (
    EXAMPLE.read_text(encoding="utf-8")
    .replace('ticker = "ACME"', 'ticker = "CORA"')
    .replace('name = "Acme Industrial Corp."', 'name = "Cora Corp."')
    .replace("mature_cost_of_capital = 0.08\n", "")
)

FUNDING_VIEW = "Funding and dilution"
FUNDING_STATE = "_funding"


def _navigation(folder: Path) -> Path:
    """A main script that registers the reverse DCF page (the default) and the Methodology page."""
    script = folder / "navigation.py"
    script.write_text(
        "import streamlit as st\n\n"
        f"st.navigation([st.Page({str(PAGE)!r}, default=True), st.Page({str(METHODOLOGY)!r})]).run()\n",
        encoding="utf-8",
    )
    return script


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The example workspace with BLTZ, its research files and CORA, set in ``common``."""
    target = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), target)
    (target / "implied" / "bltz.toml").write_text(BLTZ_TOML, encoding="utf-8")
    (target / "implied" / "cora.toml").write_text(CORA_TOML, encoding="utf-8")
    research = target / "research"
    research.mkdir()
    (research / "BLTZ_commitments.csv").write_text(BLTZ_COMMITMENTS, encoding="utf-8")
    (research / "BLTZ_sources.csv").write_text(BLTZ_SOURCES, encoding="utf-8")
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(target))
    monkeypatch.delenv(settings.DEMO_ENV, raising=False)
    monkeypatch.syspath_prepend(str(APP_DIR))
    common = importlib.import_module("common")
    monkeypatch.setattr(common, "CONTENT_DIR", target)
    monkeypatch.setattr(common, "VALUATION_DIR", target / "valuation")
    monkeypatch.setattr(common, "BOND_DIR", target / "bonds")
    monkeypatch.setattr(common, "SCREEN_CSV", target / "screen.csv")
    _navigation(tmp_path)
    st.cache_data.clear()
    yield target
    st.cache_data.clear()


def _open(workspace: Path, config: str = "ACME") -> AppTest:
    app = AppTest.from_file(str(workspace.parent / "navigation.py"), default_timeout=60)
    app.run()
    assert not app.exception, app.exception
    if config != _config_box(app).value.stem.upper():
        _config_box(app).select(config).run()
        assert not app.exception, app.exception
    return app


@pytest.fixture
def at(workspace: Path) -> AppTest:
    return _open(workspace)


@pytest.fixture
def bltz_page(workspace: Path) -> AppTest:
    return _open(workspace, "BLTZ")


def _bltz(workspace: Path) -> report.ImpliedConfig:
    return report.load_config(workspace / "implied" / "bltz.toml")


def _bltz_market(workspace: Path) -> tuple[str, float]:
    cfg = _bltz(workspace)
    return next(
        iter(report.load_config(workspace / "implied" / "bltz.toml", price=cfg.price).market.items())
    )


def _config_box(at: AppTest):
    return next(s for s in at.selectbox if s.label == "Config")


def _metric(at: AppTest, label: str) -> str:
    return next(m.value for m in at.metric if m.label == label)


def _scenario_row(at: AppTest, name: str) -> dict:
    table = at.dataframe[0].value
    return table[table["scenario"] == name].iloc[0].to_dict()


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _titles(at: AppTest) -> list[str]:
    return [json.loads(c.proto.spec)["layout"]["title"]["text"] for c in at.get("plotly_chart")]


def _page_on(workspace: Path, name: str, text: str) -> tuple[AppTest, Path]:
    """The page on a workspace holding one reverse-DCF config, ``name`` with ``text`` (BLTZ's
    research files stay beside it), with the Funding and dilution view open."""
    for path in (workspace / "implied").glob("*.toml"):
        path.unlink()
    config = workspace / "implied" / name
    config.write_text(text, encoding="utf-8")
    app = _open(workspace, Path(name).stem.upper())
    app.segmented_control[0].set_value(FUNDING_VIEW).run()
    assert not app.exception, app.exception
    return app, config


def _bltz_with_funding(table: str) -> str:
    """``BLTZ_TOML`` with its [funding] table, the last in the file, replaced by ``table``."""
    assert BLTZ_TOML.count("\n[funding]\n") == 1
    return BLTZ_TOML[: BLTZ_TOML.index("\n[funding]\n") + 1] + table


def test_the_example_config_opens_first(at: AppTest) -> None:
    assert [str(o) for o in _config_box(at).options] == ["ACME", "BLTZ", "CORA"]
    for key, value in SLIDER_DEFAULTS.items():
        assert at.slider(key=key).value == pytest.approx(value), key
    assert next(s for s in at.selectbox if s.label == "Market value to back into").value == (
        MARKET_LABEL
    )
    solved = im.solve(ACME.base, target_equity=TARGET, field="high_growth")
    assert _metric(at, "Implied growth in the high-growth phase") == f"{solved:.1%}"
    assert _metric(at, "Value at your assumptions") == charts.money(im.value(ACME.base).equity_value)


def test_no_configs_is_an_error(workspace: Path) -> None:
    for path in (workspace / "implied").glob("*.toml"):
        path.unlink()
    app = AppTest.from_file(str(workspace.parent / "navigation.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert app.error[0].value.startswith("No configs found in")


def test_the_filing_caption_keeps_its_dollar_signs(at: AppTest) -> None:
    """Two bare dollar signs in one caption render the text between them as math."""
    (caption,) = [c.value for c in at.caption if c.value.startswith("Filing data as of")]
    target = charts.money(TARGET).replace("$", "\\$")
    assert "base revenue \\$" in caption
    assert caption.endswith(f" of {target}.")
    assert re.search(r"(?<!\\)\$", caption) is None


def test_a_config_that_does_not_load_shows_its_error(workspace: Path) -> None:
    """A misspelled [base] key stops the page with the file's error, not a traceback."""
    text = EXAMPLE.read_text(encoding="utf-8").replace(
        "sales_to_capital = 1.6", "sales_to_captial = 1.6"
    )
    (workspace / "implied" / "aaa.toml").write_text(text, encoding="utf-8")  # sorts first
    app = AppTest.from_file(str(workspace.parent / "navigation.py"), default_timeout=60)
    app.run()
    assert not app.exception
    assert _config_box(app).value.stem == "aaa"
    (error,) = app.error
    assert "'sales_to_captial' is not an input (did you mean 'sales_to_capital'?)" in error.value
    assert not app.metric


def test_implied_row_matches_headline_after_moving_growth(at: AppTest) -> None:
    """The implied scenario keeps every slider and swaps in only the solved input."""
    at.slider(key="a_high_growth").set_value(0.12)
    next(s for s in at.selectbox if s.label == "Solve for").select("target_margin").run()
    assert not at.exception

    row = _scenario_row(at, IMPLIED_ROW)
    headline = im.value(replace(ACME.base, high_growth=0.12, target_margin=row["target_margin"]))
    assert row["high_growth"] == pytest.approx(0.12)
    assert row["equity_value"] == pytest.approx(TARGET, rel=1e-6)
    assert headline.equity_value == pytest.approx(TARGET, rel=1e-6)
    assert row["terminal_revenue"] == pytest.approx(headline.terminal_revenue, rel=1e-9)
    assert f"{row['target_margin']:.1%}" == _metric(at, "Implied target operating margin")
    assert charts.money(row["terminal_revenue"]) == _metric(at, "Implied year-10 revenue")
    assert f"{row['revenue_cagr']:.1%}" == _metric(at, "Implied 10-year revenue CAGR")

    # Revenue paths reads the same scenario inputs: the implied line ends at the same
    # year-10 revenue as the headline.
    at.segmented_control[0].set_value("Revenue paths").run()
    assert not at.exception
    traces = [
        trace
        for chart in at.get("plotly_chart")
        for trace in json.loads(chart.proto.spec)["data"]
        if trace.get("name") == IMPLIED_ROW
    ]
    assert len(traces) == 1
    assert traces[0]["y"][-1] == pytest.approx(row["terminal_revenue"], rel=1e-9)


@pytest.mark.parametrize("config", ["ACME", "BLTZ"])
def test_every_view_draws_on_the_terminal_theme(workspace: Path, config: str) -> None:
    at = _open(workspace, config)
    drawn = 0
    for view in at.segmented_control[0].options:
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, view
        drawn += len(at.get("plotly_chart"))
        for chart in at.get("plotly_chart"):
            assert json.loads(chart.proto.spec)["layout"]["paper_bgcolor"] == terminal.BACKGROUND
    assert drawn


def test_round_trip_to_another_page_restores_config_assumptions(at: AppTest) -> None:
    """Leaving the page and coming back reseeds the sliders from the config."""
    at.slider(key="a_high_growth").set_value(0.30).run()
    at.switch_page(str(METHODOLOGY)).run()
    assert not at.exception
    at.switch_page(str(PAGE)).run()
    assert not at.exception

    for key, value in SLIDER_DEFAULTS.items():
        assert at.slider(key=key).value == pytest.approx(value), key
    assert at.slider(key="a_high_growth").value == pytest.approx(ACME.base.high_growth)

    config_value = im.value(ACME.base).equity_value
    assert _metric(at, "Value at your assumptions") == charts.money(config_value)
    row = _scenario_row(at, "your assumptions")
    assert row["equity_value"] == pytest.approx(config_value, rel=1e-9)


def test_unset_mature_rate_keeps_the_cli_link_in_the_grids(workspace: Path) -> None:
    """A config without mature_cost_of_capital grids as the report does."""
    path = workspace / "implied" / "cora.toml"
    cfg = report.load_config(path)
    assert cfg.base.mature_cost_of_capital is None
    at = _open(workspace, "CORA")
    assert any("it follows the cost of capital until moved" in c.value for c in at.caption)
    at.segmented_control[0].set_value("Grid").run()
    assert not at.exception

    # The page solves for growth by default and so draws the high_growth grids.
    shown = report.load_config(path, price=cfg.price)
    label = next(iter(shown.market))
    expected = [
        frame
        for spec, market, frame in report.run(shown).grids
        if spec["solve_for"] == "high_growth" and market == label
    ]
    charts_drawn = at.get("plotly_chart")
    assert expected and len(charts_drawn) == len(expected)
    for chart, frame in zip(charts_drawn, expected, strict=True):
        page_z = json.loads(chart.proto.spec)["data"][0]["z"]
        rows, cols = frame.columns[:2]
        want = frame.sort(rows, cols).select("revenue_cagr").to_series().to_list()
        got = [z for row in page_z for z in row]
        assert len(got) == len(want)
        for g, w in zip(got, want, strict=True):
            assert (g is None and w is None) or g == pytest.approx(w, rel=1e-9)


def test_expected_value_view_shows_the_distribution(at: AppTest) -> None:
    """The Expected value view adds the distribution chart, its statistics and definitions."""
    at.segmented_control[0].set_value("Expected value").run()
    assert not at.exception

    # every weight input keeps its key
    for name in ACME.scenarios:
        assert at.number_input(key=f"w_{name}").value == pytest.approx(
            100 * ACME.weights.get(name, 0.0)
        )
    stats = next(df.value for df in at.dataframe if "statistic" in df.value.columns)
    rows = stats["statistic"].tolist()
    assert rows[:5] == ["mean", "p10", "median", "p90", "std"]
    assert rows[5:] == [f"P(above {MARKET_LABEL})"]
    assert _metric(at, "Expected equity value") == charts.money(stats["equity_value"].iloc[0])
    assert "Weight by scenario equity value" in _titles(at)
    (definitions,) = [e for e in at.expander if e.label == "Scenario definitions"]
    assert len(definitions.markdown) == len(ACME.scenarios)


def test_weights_survive_a_trip_to_another_view(at: AppTest) -> None:
    """Leaving the Expected value view and coming back keeps the weights.

    Streamlit drops the keys of widgets a run does not draw, so the weight inputs used to
    come back at 0 with the warning to give a scenario a positive weight.
    """
    names = list(ACME.scenarios)
    at.segmented_control[0].set_value("Expected value").run()
    assert not at.exception
    at.number_input(key=f"w_{names[0]}").set_value(55.0).run()
    assert not at.exception

    for view in ("Scenarios", "Expected value"):
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, view

    assert not any("positive weight" in w.value for w in at.warning)
    assert at.number_input(key=f"w_{names[0]}").value == pytest.approx(55.0)
    for name in names[1:]:
        assert at.number_input(key=f"w_{name}").value == pytest.approx(
            100 * ACME.weights.get(name, 0.0)
        ), name

    # Reset weights still returns the file's weights
    _button(at, "Reset weights").click().run()
    assert at.number_input(key=f"w_{names[0]}").value == pytest.approx(
        100 * ACME.weights.get(names[0], 0.0)
    )


def test_commitments_view_draws_the_overlay_and_follows_the_sidebar(
    bltz_page: AppTest, workspace: Path
) -> None:
    """BLTZ carries a [commitments] table: the view shows the chart, table and metrics, and
    the sidebar's commitment levers (the only ones on the page) drive it."""
    at, bltz = bltz_page, _bltz(workspace)
    at.segmented_control[0].set_value("Commitments").run()
    assert not at.exception

    assert "Committed compute against the compute the revenue path needs" in _titles(at)
    committed_label = f"Committed, years 1 to {bltz.base.horizon}"
    counted_in_full = _metric(at, committed_label)
    assert {s.key for s in at.slider} >= {"a_conditional_weight", "a_compute_ratio"}
    assert at.slider(key="a_conditional_weight").value == pytest.approx(
        bltz.commitments.conditional_weight
    )
    assert at.slider(key="a_compute_ratio").value == pytest.approx(bltz.commitments.compute_ratio)

    at.slider(key="a_conditional_weight").set_value(0.0).run()
    assert not at.exception
    assert _metric(at, committed_label) != counted_in_full
    firm_only = sum(bltz.commitments.schedule.firm[: bltz.base.horizon])
    assert _metric(at, committed_label) == charts.money(firm_only)


@pytest.mark.parametrize("view", ["Commitments", "Statements"])
def test_commitment_views_without_a_table_show_a_note(at: AppTest, view: str) -> None:
    """A config with no [commitments] table gets a note, not an error, and no levers."""
    at.segmented_control[0].set_value(view).run()
    assert not at.exception
    assert any("no [commitments] section" in note.value for note in at.info)
    assert "a_conditional_weight" not in {s.key for s in at.slider}


def test_statements_view_shows_the_lines_the_chart_and_the_debt_comparison(
    bltz_page: AppTest, workspace: Path
) -> None:
    """The Statements view: the operating lines at the implied case, the committed-versus-need
    chart, the capped-year note and the debt-like comparison at the file's rate."""
    at, bltz = bltz_page, _bltz(workspace)
    _, target = _bltz_market(workspace)
    at.segmented_control[0].set_value("Statements").run()
    assert not at.exception

    frames = [df.value for df in at.dataframe]
    statement = next(f for f in frames if "compute_need" in f.columns)
    assert list(statement.columns) == ["calendar_year", *im.STATEMENT_SCHEMA]
    assert statement["calendar_year"].iloc[0] == bltz.base_year + 1
    gap = statement["revenue"] - statement["compute_cost"] - statement["other_costs"]
    assert (gap - statement["ebit"]).abs().max() < 1e-6 * statement["revenue"].max()
    assert "Committed compute against the compute the revenue path needs" in _titles(at)
    assert any("No year needed more compute" in c.value for c in at.caption)

    # by default growth is solved, so the operating row of the comparison is the market value
    claim = next(f for f in frames if "treatment" in f.columns)
    assert claim["treatment"].tolist() == ["inside operating costs", "as debt"]
    assert claim["equity_value"].iloc[0] == pytest.approx(target, rel=1e-6)
    assert claim["discounted_at"].iloc[1] == f"{bltz.commitments.discount_rate:.2%}"
    # the change in equity and its split sit on the debt row and add up
    debt_row = claim.iloc[1]
    assert debt_row["equity_change"] == pytest.approx(
        debt_row["rate_effect"] + debt_row["failure_effect"]
    )
    assert debt_row["equity_change"] == pytest.approx(
        claim["equity_value"].iloc[1] - claim["equity_value"].iloc[0]
    )
    captions = [c.value for c in at.caption]
    assert any(c.startswith("Valued as debt at 7.2%") for c in captions)
    assert any("not a cost of unused capacity" in c for c in captions)
    assert at.slider(key="a_conditional_weight").label == "Share of conditional commitments counted"


def test_statements_view_notes_the_reinvestment_floor(bltz_page: AppTest) -> None:
    """With the file's inputs the floor binds in 2028 and 2029: the table carries the
    floor columns and a caption says where it binds and what it does not count."""
    at = bltz_page
    at.segmented_control[0].set_value("Statements").run()
    assert not at.exception
    statement = next(df.value for df in at.dataframe if "reinvestment_floor" in df.columns)
    floored = statement[statement["reinvestment_floor"] > 0]["calendar_year"].tolist()
    assert floored == [2028, 2029]
    floor_note = next(c.value for c in at.caption if "floored at the committed capital" in c.value)
    assert "binds in 2028 and 2029" in floor_note
    assert "rent excluding interest" in floor_note and "overlap" in floor_note


@pytest.mark.parametrize("share", [0.05, 0.95])
def test_a_compute_share_near_either_end_draws_the_page(workspace: Path, share: float) -> None:
    """The compute-share slider is drawn on every view and spans the 0 to 1 the config and
    the engine accept, so a share near either end draws the page."""
    line = "compute_ratio = 0.4\n"
    assert BLTZ_TOML.count(line) == 1
    app, config = _page_on(
        workspace, "bltz.toml", BLTZ_TOML.replace(line, f"compute_ratio = {share}\n")
    )
    assert report.load_config(config).commitments.compute_ratio == share
    assert [str(o) for o in _config_box(app).options] == ["BLTZ"]
    assert app.slider(key="a_compute_ratio").value == pytest.approx(share)
    for view in ("Commitments", "Statements", "Scenarios"):
        app.segmented_control[0].set_value(view).run()
        assert not app.exception, view
        assert app.slider(key="a_compute_ratio").value == pytest.approx(share), view


def test_conditional_weight_slider_moves_your_value_and_the_implied_row(
    bltz_page: AppTest, workspace: Path
) -> None:
    """The sidebar weight feeds the live inputs, so "Value at your assumptions", the "your
    assumptions" row and the implied row all run on what the slider shows."""
    at, bltz = bltz_page, _bltz(workspace)
    label, target = _bltz_market(workspace)
    implied_row = f"implied at {label}"
    at.slider(key="a_high_growth").set_value(0.15).run()
    before_metric = _metric(at, "Value at your assumptions")
    before_implied = _scenario_row(at, implied_row)

    at.slider(key="a_conditional_weight").set_value(0.0).run()
    assert not at.exception

    live = replace(bltz.base, high_growth=0.15, conditional_weight=0.0)
    expected = im.value(live).equity_value
    assert _metric(at, "Value at your assumptions") == charts.money(expected)
    assert _metric(at, "Value at your assumptions") != before_metric
    mine = _scenario_row(at, "your assumptions")
    assert mine["conditional_weight"] == 0.0
    assert mine["equity_value"] == pytest.approx(expected, rel=1e-9)

    implied = _scenario_row(at, implied_row)
    assert implied["conditional_weight"] == 0.0
    assert implied["equity_value"] == pytest.approx(target, rel=1e-6)
    # less capacity committed leaves less unused capacity, so the price needs less growth
    assert implied["high_growth"] < before_implied["high_growth"]
    assert f"{implied['high_growth']:.1%}" == _metric(at, "Implied growth in the high-growth phase")

    # Reset assumptions brings the commitment levers back to the file's values too
    _button(at, "Reset assumptions").click().run()
    assert at.slider(key="a_conditional_weight").value == pytest.approx(
        bltz.commitments.conditional_weight
    )
    assert at.slider(key="a_compute_ratio").value == pytest.approx(bltz.commitments.compute_ratio)


def test_the_regulation_view_weights_the_event(bltz_page: AppTest, workspace: Path) -> None:
    at, bltz = bltz_page, _bltz(workspace)
    at.segmented_control[0].set_value("Regulation shock").run()
    assert not at.exception
    assert at.slider(key="t_p_event").value == pytest.approx(bltz.tree.probability)
    weighted = im.event_tree_table(bltz.base, bltz.tree).row(-1, named=True)["equity_value"]
    assert _metric(at, "Probability-weighted equity") == charts.money(weighted)
    # With no chance of the event the weighted value is the value without it.
    at.slider(key="t_p_event").set_value(0.0).run()
    assert not at.exception
    assert _metric(at, "Probability-weighted equity") == charts.money(
        im.value(bltz.base).equity_value
    )


# ---------------------------------------------------------------- funding and dilution


def test_funding_view_draws_for_bltz(bltz_page: AppTest, workspace: Path) -> None:
    """The view shows the metrics, both charts on the terminal theme and the table, on the
    file's settings and no offerings."""
    at, bltz = bltz_page, _bltz(workspace)
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    assert not at.exception
    assert bltz.funding is not None and not bltz.funding.offerings
    today = im.value(bltz.base).per_share
    assert _metric(at, "Value per share today") == f"${today:,.2f}"
    assert _metric(at, "After the issuance terms") == f"${today:,.2f}"
    assert {"Cash and how it is funded", "Shares outstanding"} <= set(_titles(at))
    for chart in at.get("plotly_chart"):
        assert json.loads(chart.proto.spec)["layout"]["paper_bgcolor"] == terminal.BACKGROUND
    table = next(df.value for df in at.dataframe if "ownership_retained" in df.columns)
    assert table["calendar_year"].tolist() == list(
        range(bltz.base_year + 1, bltz.base_year + bltz.base.horizon + 1)
    )
    assert at.slider(key="f_minimum_cash").value == pytest.approx(5.0)
    assert at.toggle(key="f_auto_fund").value is True
    captions = " ".join(c.value for c in at.caption)
    assert "changes ownership, not value per share" in captions
    assert "stock-based compensation" in captions
    # the burn is in the value, the settings are placeholders, borrowing is not comparable,
    # and what the return measures
    assert report.BURN_IN_VALUE in captions and report.BORROWING_NOTE in captions
    assert "placeholders, not neutral settings" in captions
    assert "convergence to the model's value" in captions
    assert _metric(at, "Cost to today's holders") == charts.money(0.0)
    assert _metric(at, "Below the minimum before funding") == "never"
    assert not any(fd.FREE_DEBT_NOTE in w.value for w in at.warning)


def test_offerings_are_added_set_removed_and_survive_a_view_switch(
    bltz_page: AppTest, workspace: Path
) -> None:
    """Two offerings by button, fields set, the first removed; a trip to another view keeps
    the second; Reset to the file returns to the file's empty list."""
    at, bltz = bltz_page, _bltz(workspace)
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    _button(at, "Add offering").click().run()
    _button(at, "Add offering").click().run()
    assert not at.exception
    # new rows start with no amount, one year apart
    first, second = bltz.base_year + 1, bltz.base_year + 2
    assert at.number_input(key="fo_0_year").value == first
    assert at.number_input(key="fo_1_year").value == second
    assert at.number_input(key="fo_0_amount").value == 0.0
    assert _metric(at, "Equity raised") == charts.money(0.0)

    at.number_input(key="fo_0_year").set_value(2029)
    at.number_input(key="fo_0_amount").set_value(5.0)
    at.number_input(key="fo_0_discount").set_value(10.0).run()
    at.number_input(key="fo_1_year").set_value(2030)
    at.number_input(key="fo_1_amount").set_value(2.0)
    at.selectbox(key="fo_1_basis").select("fixed").run()
    at.number_input(key="fo_1_price").set_value(60.0)
    at.text_input(key="fo_1_label").set_value("Fixed follow-on").run()
    assert not at.exception
    assert _metric(at, "Equity raised") == charts.money(7e9)

    at.button(key="fo_0_remove").click().run()
    assert not at.exception
    assert "fo_0_year" not in {n.key for n in at.number_input}
    assert _metric(at, "Equity raised") == charts.money(2e9)

    for view in ("Scenarios", FUNDING_VIEW):
        at.segmented_control[0].set_value(view).run()
        assert not at.exception, view
    assert at.number_input(key="fo_1_year").value == 2030
    assert at.number_input(key="fo_1_amount").value == pytest.approx(2.0)
    assert at.selectbox(key="fo_1_basis").value == "fixed"
    assert at.number_input(key="fo_1_price").value == pytest.approx(60.0)
    assert at.text_input(key="fo_1_label").value == "Fixed follow-on"
    assert "fo_0_year" not in {n.key for n in at.number_input}
    # the page runs the same plan as the library on the same inputs
    plan = fd.funding_plan(
        bltz.base,
        replace(
            bltz.funding,
            offerings=(fd.Offering(2030, 2e9, "fixed", price=60.0, label="Fixed follow-on"),),
        ),
        base_year=bltz.base_year,
        price=bltz.price,
    )
    after = plan.summary.value_per_share_after_terms
    assert _metric(at, "After the issuance terms") == f"${after:,.2f}"
    assert _metric(at, "Equity raised") == charts.money(2e9)

    _button(at, "Reset to the file").click().run()
    assert not at.exception
    assert not any(n.key and n.key.startswith("fo_") for n in at.number_input)
    assert _metric(at, "Equity raised") == charts.money(0.0)
    assert at.slider(key="f_minimum_cash").value == pytest.approx(bltz.funding.minimum_cash / 1e9)


def test_funding_settings_move_the_plan(bltz_page: AppTest) -> None:
    """Sliders feed the plan: on the slow scenario a discount on automatic offerings lowers
    value per share after the terms, and all-debt funding issues no shares."""
    at = bltz_page
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    at.selectbox(key="f_case").select("slow").run()
    assert not at.exception
    assert _metric(at, "Below the minimum before funding") != "never"
    today = _metric(at, "Value per share today")
    at.slider(key="f_auto_discount").set_value(0.2).run()
    assert not at.exception
    assert _metric(at, "After the issuance terms") != today
    at.slider(key="f_debt_share").set_value(1.0).run()
    assert _metric(at, "Equity raised") == charts.money(0.0)
    assert _metric(at, "After the issuance terms") == today
    # all-debt funding at no cost of debt is free money, and the page says so
    assert any(fd.FREE_DEBT_NOTE in w.value for w in at.warning)
    at.slider(key="f_cost_of_debt").set_value(0.07).run()
    assert not at.exception
    assert not any(fd.FREE_DEBT_NOTE in w.value for w in at.warning)


#: Every funding setting outside the usual widget ranges and inside what FundingInputs
#: accepts: sliders to $50B, 0.5, 0.08, 0.08 and 0.15, an offering discount to 90% and a
#: price from $0.01. Automatic funding is off, so only the two offerings raise equity.
_WIDE_FUNDING = """[funding]
minimum_cash = 80.0e9
cash_yield = 0.13
cost_of_debt = 0.20
debt_share = 0.5
auto_discount = 0.6
issue_cost = 0.10
auto_fund = false

[[funding.offerings]]
year = 2029
amount = 10.0e9
discount = 0.95

[[funding.offerings]]
year = 2030
amount = 5.0e9
basis = "fixed"
price = 0.005
"""


def test_funding_values_outside_the_usual_ranges_draw_and_are_kept(workspace: Path) -> None:
    """Each widget holds the file's value, the plan runs on it, and a rerun does not move
    any of them."""
    app, config = _page_on(workspace, "bltz.toml", _bltz_with_funding(_WIDE_FUNDING))
    cfg = report.load_config(config)
    sliders = {
        "f_minimum_cash": 80.0,
        "f_cash_yield": 0.13,
        "f_cost_of_debt": 0.20,
        "f_auto_discount": 0.6,
        "f_issue_cost": 0.10,
        "f_debt_share": 0.5,
    }
    for _ in range(2):
        for key, value in sliders.items():
            assert app.slider(key=key).value == pytest.approx(value), key
        assert app.number_input(key="fo_0_discount").value == pytest.approx(95.0)
        assert app.number_input(key="fo_1_price").value == pytest.approx(0.005)
        assert app.toggle(key="f_auto_fund").value is False
        app.run()
        assert not app.exception, app.exception
    # the rate sliders run to one step below 1, the model's open bound
    for key in ("f_cash_yield", "f_cost_of_debt", "f_issue_cost"):
        assert app.slider(key=key).max == pytest.approx(0.9975), key
    assert app.slider(key="f_auto_discount").max == pytest.approx(0.99)
    assert app.slider(key="f_minimum_cash").max == pytest.approx(80.0)
    plan = fd.funding_plan(cfg.base, cfg.funding, base_year=cfg.base_year, price=cfg.price)
    assert _metric(app, "Equity raised") == charts.money(plan.summary.equity_raised)
    assert plan.summary.equity_raised == pytest.approx(15e9)
    after = plan.summary.value_per_share_after_terms
    assert _metric(app, "After the issuance terms") == f"${after:,.2f}"
    assert not app.error


def test_a_saved_value_above_a_lowered_file_value_is_kept(workspace: Path) -> None:
    """The page keeps the saved settings of the config it shows, so lowering the file's
    minimum cash below the saved $80B must not stop the page, and moving the slider down
    must not lower its top and reset it to zero."""
    app, config = _page_on(
        workspace, "bltz.toml", _bltz_with_funding("[funding]\nminimum_cash = 80.0e9\n")
    )
    assert app.slider(key="f_minimum_cash").value == pytest.approx(80.0)
    config.write_text(_bltz_with_funding("[funding]\nminimum_cash = 20.0e9\n"), encoding="utf-8")
    app.run()
    assert not app.exception, app.exception
    assert app.slider(key="f_minimum_cash").value == pytest.approx(80.0)
    app.slider(key="f_minimum_cash").set_value(40.0).run()
    assert not app.exception, app.exception
    for _ in range(2):
        app.run()
        assert app.slider(key="f_minimum_cash").value == pytest.approx(40.0)
        assert app.slider(key="f_minimum_cash").max == pytest.approx(80.0)
    _button(app, "Reset to the file").click().run()
    assert not app.exception, app.exception
    assert app.slider(key="f_minimum_cash").value == pytest.approx(20.0)
    assert app.slider(key="f_minimum_cash").max == pytest.approx(50.0)


def test_funding_settings_the_model_rejects_show_an_error(bltz_page: AppTest) -> None:
    """FundingInputs is built inside the page's error handling, so a rejected setting is an
    error on the page rather than an exception. The saved state is changed while the view
    is closed, so the widget comes back with the saved value."""
    at = bltz_page
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    at.segmented_control[0].set_value("Scenarios").run()
    state = at.session_state[FUNDING_STATE]
    state["settings"]["f_cash_yield"] = 1.0
    at.session_state[FUNDING_STATE] = state
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    assert not at.exception, at.exception
    assert at.slider(key="f_cash_yield").value == pytest.approx(1.0)
    assert [e.value for e in at.error] == ["cash_yield must be a number in [0, 1.0), got 1.0"]
    # the view stops at the error
    assert "Value per share today" not in {m.label for m in at.metric}


#: A firm worth exactly nothing: no margin, no growth, no cash and no debt.
_ZERO_EQUITY = """[company]
ticker = "TEST"
name = "Test Co"
as_of = "2026-06-30"

[base]
revenue = 100.0e6
operating_margin = 0.0
high_growth = 0.0
target_margin = 0.0
cost_of_capital = 0.10
mature_cost_of_capital = 0.10
sales_to_capital = 2.0
terminal_growth = 0.0
shares = 10.0e6

[market]
price = 1.0

[funding]
"""


def test_zero_value_today_draws_without_a_change_on_the_terms_metric(workspace: Path) -> None:
    """With today's value per share zero the "After the issuance terms" metric once divided
    by zero for its change. It shows the value with no change."""
    app, config = _page_on(workspace, "test.toml", _ZERO_EQUITY)
    cfg = report.load_config(config)
    assert im.value(cfg.base).equity_value == 0.0
    metric = next(m for m in app.metric if m.label == "After the issuance terms")
    assert metric.value == "$0.00" and not metric.delta
    assert _metric(app, "Cost to today's holders") == charts.money(0.0)


def test_no_value_after_the_terms_is_explained_on_the_page(workspace: Path) -> None:
    """Today's value is -$1.00 a share and equity before the offering in 2028 is +$8M, so a
    50% discount dilutes. Both terms metrics show n/a, where they showed a gain to today's
    holders, and a caption gives the reason."""
    text = (
        _ZERO_EQUITY.replace("operating_margin = 0.0", "operating_margin = 0.2")
        .replace("target_margin = 0.0", "target_margin = 0.2")
        .replace("shares = 10.0e6", "debt = 160.0e6\nshares = 10.0e6")
        .replace(
            "[funding]\n",
            "[funding]\ncost_of_debt = 0.05\nauto_fund = false\n\n[[funding.offerings]]\n"
            "year = 2028\namount = 20.0e6\ndiscount = 0.5\n",
        )
    )
    app, config = _page_on(workspace, "neg.toml", text)
    cfg = report.load_config(config)
    assert im.value(cfg.base).per_share == pytest.approx(-1.0)
    assert _metric(app, "Equity raised") == charts.money(20e6)
    assert _metric(app, "After the issuance terms") == "n/a"
    assert _metric(app, "Cost to today's holders") == "n/a"
    captions = " ".join(c.value for c in app.caption)
    assert "It is not positive" in captions and "as a gain to them" in captions


def test_funding_view_without_a_table_shows_a_note(at: AppTest) -> None:
    at.segmented_control[0].set_value(FUNDING_VIEW).run()
    assert not at.exception
    assert any("no [funding] section" in note.value for note in at.info)
