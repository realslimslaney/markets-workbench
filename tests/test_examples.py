"""The bundled examples run as shipped, and the demo workspace is built with no network."""

from __future__ import annotations

import socket
import tomllib

import polars as pl
import pytest

from markets_workbench import demo
from markets_workbench.demo import equity as demo_equity
from markets_workbench.equity import implied_report, segments
from markets_workbench.equity import valuation_config as vc
from markets_workbench.fixed_income import bond_config

EXAMPLES = demo.examples_dir()
PRICE = 48.20
SHARES = 410_000_000.0


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("the examples must not touch the network")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def test_every_example_is_valid_toml_and_says_it_is_fictional():
    files = sorted(EXAMPLES.rglob("*.toml"))
    assert {p.relative_to(EXAMPLES).as_posix() for p in files} == {
        "bonds/acme_2031.toml",
        "implied/acme.toml",
        "options.toml",
        "segments/acme.toml",
        "valuation/ACME.toml",
    }
    for path in files:
        text = path.read_text(encoding="utf-8")
        tomllib.loads(text)
        assert "fictional" in text.lower(), path.name


def test_the_three_equity_examples_describe_one_company_in_dollars():
    """One price, one share count and one revenue base across the files, in dollars: the
    pages format money as $B and $M, so a file in $ millions would read a million times small."""
    valuation = vc.load_config(EXAMPLES / "valuation" / "ACME.toml")
    implied = implied_report.load_config(EXAMPLES / "implied" / "acme.toml")
    parts = segments.load_config(EXAMPLES / "segments" / "acme.toml")
    assert valuation.market.price == implied.price == parts.model.price == PRICE
    assert valuation.market.shares == implied.base.shares == parts.model.shares == SHARES
    revenue = sum(segment.revenue for segment in parts.model.segments)
    assert valuation.dcf["revenue"] == implied.base.revenue == revenue == 9_800_000_000.0
    assert implied.base.debt - implied.base.cash == valuation.market.net_debt == 1_850_000_000.0
    assert parts.model.debt - parts.model.cash == valuation.market.net_debt


def test_the_valuation_example_runs_to_its_documented_values(no_network):
    result = vc.run(vc.load_config(EXAMPLES / "valuation" / "ACME.toml"))
    summary = dict(result.summary().select("model", "value_per_share").iter_rows())
    assert summary["fcff_gordon"] == pytest.approx(42.64, abs=0.005)
    assert summary["scenario_target"] == pytest.approx(45.30, abs=0.005)
    assert result.wacc.wacc == pytest.approx(0.0843, abs=0.00005)


def test_the_reverse_dcf_example_solves_for_the_growth_in_the_price(no_network):
    result = implied_report.run(implied_report.load_config(EXAMPLES / "implied" / "acme.toml"))
    lines = "\n".join(implied_report.summary_lines(result))
    assert "Price $19.8B: 11.6% growth for 5 years" in lines


def test_the_segment_example_sums_to_its_documented_value(no_network):
    config = segments.load_config(EXAMPLES / "segments" / "acme.toml")
    result = segments.segment_dcf(config.model)
    assert "Value per share $44.14" in "\n".join(segments.summary_lines(config, result))


def test_the_bond_example_prices_on_its_own_curve(no_network):
    config = bond_config.load_config(
        EXAMPLES / "bonds" / "acme_2031.toml", defaults_path=bond_config.default_path()
    )
    summary = bond_config.render_summary(bond_config.run(config))
    assert "Acme 5.25% senior notes due 2031 (fictional)" in summary


def test_the_demo_workspace_is_a_copy_with_the_fictional_companies(no_network, tmp_path, monkeypatch):
    from markets_workbench.options import history

    # setenv so teardown restores both variables prepare_workspace writes
    monkeypatch.setenv("MW_WORKSPACE", "")
    monkeypatch.setenv(history.ROOT_ENV, "")
    target = demo.prepare_workspace(tmp_path / "workspace")
    # demo chains are saved apart from the real snapshot history
    assert history.root() == demo.snapshot_dir() != history.root().parents[2] / "options"
    assert (target / "valuation" / "ACME.toml").read_bytes() == (
        EXAMPLES / "valuation" / "ACME.toml"
    ).read_bytes()
    screen = pl.read_csv(target / "screen.csv", infer_schema_length=None)
    assert screen.get_column("ticker").to_list() == list(demo_equity.TICKERS)
    assert set(screen.get_column("source").to_list()) == {demo.SOURCE}
    acme = screen.row(by_predicate=pl.col("ticker") == "ACME", named=True)
    assert acme["close"] == PRICE
    assert acme["revenue_ttm"] == pytest.approx(9.8e9, rel=0.01)
    # the example workspace itself is never written to
    assert not (EXAMPLES / "screen.csv").exists()


def test_a_demo_company_scaffolds_a_valuation_that_runs_against_its_peers(no_network, tmp_path):
    from markets_workbench.equity import start

    demo.write_screen(tmp_path)
    scores = pl.read_csv(tmp_path / "screen.csv", infer_schema_length=None)
    row = scores.row(by_predicate=pl.col("ticker") == "BLTZ", named=True)
    path, _notes = start.write_valuation_file(row, tmp_path / "valuation")
    config = vc.load_config(path)
    result = vc.run(config, vc.peers_for(scores, "BLTZ"))
    models = result.summary().get_column("model").to_list()
    assert "fcff_gordon" in models and any(m.startswith("peer_") for m in models)
