"""Configuration, pure analysis, provenance and serialization regressions."""

from __future__ import annotations

import io
import os
import time
import tomllib
import zipfile
from dataclasses import replace
from datetime import date, datetime

import polars as pl
import pytest

from markets_workbench.fixed_income.synthetic import SETTLEMENT, config, history, raw_config, scores
from markets_workbench import provenance
from markets_workbench import fred
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import curve, data_inputs, reporting


def parse(raw):
    return bc.config_from_dict(raw, defaults=bc.load_defaults(bc.default_path()), name="ABC_2031")


def test_standalone_offline_analysis_and_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda *a, **k: pytest.fail("network"))
    monkeypatch.setattr(curve, "fetch_oas_history", lambda *a, **k: pytest.fail("network"))
    cfg = config()
    par, oas = data_inputs.resolve(cfg, use_fred=False)
    result = bc.run(cfg, scores=pl.DataFrame(), par_curve=par, oas_history=oas)
    assert result.issuer is result.consistency is None
    assert result.price.clean == pytest.approx(91.88910422064497)
    assert result.horizon.total_return == pytest.approx(0.0816, abs=1e-4)
    assert result.flags().height == 6
    assert "n/a" in result.flags()["reading"].to_list()
    paths = bc.write_outputs(result, tmp_path)
    assert len(paths) == 8
    assert all(p.exists() for p in paths)
    text = bc.render_summary(result)
    assert cfg.view.thesis in text
    assert "Driver flags" in text and "no call exercise" in text
    assert bc.run(cfg, scores=scores().filter(pl.col("ticker") != "ABC")).issuer is None


def test_optional_credit_oas_date_filter_and_restricted_provenance():
    result = bc.run(config(), scores=scores(), oas_history=history())
    assert result.issuer.metrics["interest_coverage"] == 10
    assert result.oas.latest_bp == 116  # The next day's 616 bp must not leak in.
    assert result.consistency.height == 3
    assert len(reporting.output_files(result)) == 10
    with pytest.raises(provenance.ProvenanceError):
        provenance.assert_publishable(result.measures_frame())
    assert bc.run(config(), oas_history=pl.DataFrame()).oas.latest_bp is None


def test_missing_all_issuer_metrics_remains_unavailable():
    sparse = scores().select("ticker", "company_name", "sector", "theme", "as_of", "passes_filters")
    result = bc.run(config(), scores=sparse)
    assert result.consistency["consistent"].null_count() == 3
    flag = result.flags().filter(pl.col("driver") == "rating_consistency")
    assert flag["reading"][0] == "n/a"


@pytest.mark.parametrize(
    "field,value",
    [
        ("maturity", datetime(2031, 11, 15)),
        ("day_count", "ACT/360"),
        ("frequency", 3),
        ("coupon_rate", float("nan")),
        ("oops", 1),
    ],
)
def test_invalid_bond_keys_and_values(field, value):
    raw = raw_config()
    raw["bond"][field] = value
    with pytest.raises(ValueError, match="bond"):
        parse(raw)


@pytest.mark.parametrize(
    "kind", ["both", "neither", "source", "unknown", "horizon", "probability", "grid"]
)
def test_configuration_errors(kind):
    raw = raw_config()
    if kind == "both":
        raw["market"]["yield"] = 0.08
    if kind == "neither":
        del raw["market"]["clean_price"]
    if kind == "source":
        raw["sources"]["bond.coupon_rate"] = ""
    if kind == "unknown":
        raw["typo"] = {}
    if kind == "horizon":
        raw["horizon"] = {"years": 0.7}
    if kind == "probability":
        raw["horizon"] = {"annual_default_probability": 1.1}
    if kind == "grid":
        raw["horizon"] = {"rate_shifts_bp": []}
    with pytest.raises(ValueError):
        parse(raw)


def test_live_snapshot_matches_current_inputs_and_freezes_defaults(tmp_path):
    cfg = config()
    effective = bc.live_config(cfg, settlement=date(2026, 12, 15), clean_price=98, horizon_months=9)
    result = bc.run(effective, scores=scores(), oas_history=history())
    payload = reporting.effective_inputs(result)
    assert "What-if override" in payload
    reloaded = parse(tomllib.loads(payload))
    rerun = bc.run(reloaded, scores=scores(), oas_history=history())
    assert reloaded.market.clean_price == 98
    assert reloaded.market.settlement == date(2026, 12, 15)
    assert reloaded.horizon.years == 0.75
    assert reloaded.thresholds == effective.thresholds
    assert rerun.horizon == result.horizon
    assert "what-if" in reloaded.sources["market.clean_price"]
    assert cfg.market.clean_price != effective.market.clean_price
    files = reporting.output_files(result)
    with zipfile.ZipFile(io.BytesIO(reporting.zip_bytes(result))) as zipped:
        assert set(zipped.namelist()) == set(files)
        assert all(zipped.read(name) == data for name, data in files.items())
    assert "98.000" in files[f"summary_{result.settlement}.md"].decode()


def test_yield_input_and_calculated_workbench_quote_keep_source_context():
    raw = raw_config()
    del raw["market"]["clean_price"]
    raw["market"]["yield"] = 0.08
    raw["sources"]["market.yield"] = "Synthetic yield observation"
    cfg = parse(raw)
    result = bc.run(cfg)
    assert result.price.clean == pytest.approx(91.88910422064497)
    live = bc.live_config(
        cfg, settlement=cfg.market.settlement, clean_price=result.price.clean, horizon_months=12
    )
    assert not live.overrides
    assert "calculated from saved yield" in live.sources["market.clean_price"]
    assert "Synthetic yield observation" in live.sources["market.clean_price"]
    assert (
        parse(tomllib.loads(reporting.effective_inputs(bc.run(live)))).market.clean_price
        == result.price.clean
    )


@pytest.mark.parametrize("face", [100, 1000, 1_000_000])
def test_run_keeps_quote_and_return_units_across_faces(face):
    cfg = config()
    scaled = replace(cfg, terms=replace(cfg.terms, bond=replace(cfg.terms.bond, face=face)))
    result, reference = bc.run(scaled), bc.run(cfg)
    assert result.price == reference.price
    assert result.horizon == reference.horizon
    assert result.measures_frame().equals(reference.measures_frame())


def test_explicit_fred_resolution_and_missing_curve(monkeypatch):
    cfg = config()
    calls = []
    monkeypatch.setattr(
        curve, "fetch_treasury_curve", lambda as_of: pytest.fail("file curve must win")
    )

    def fetch(bucket):
        calls.append(bucket)
        return history().filter(pl.col("bucket") == bucket)

    monkeypatch.setattr(curve, "fetch_oas_history", fetch)
    par, h = data_inputs.resolve(cfg)
    assert par == cfg.curve and len(calls) == 7
    assert h["date"].max() == SETTLEMENT
    cfg = replace(cfg, curve=None)
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda as_of: None)
    with pytest.raises(ValueError, match="Treasury curve"):
        data_inputs.resolve(cfg)
    calls.clear()
    with pytest.raises(ValueError):
        data_inputs.resolve(cfg, use_fred=False)
    assert not calls


def test_scaffold_is_unfilled_and_load_errors_are_actionable(tmp_path):
    path = tmp_path / "new.toml"
    path.write_text(
        bc.scaffold("new", {"ticker": "ABC", "company_name": "Synthetic issuer"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="bond.*coupon_rate"):
        bc.load_config(path)
    assert tomllib.loads(path.read_text())["bond"]["issuer_ticker"] == "ABC"
    path.write_text("[broken", encoding="utf-8")
    with pytest.raises(ValueError, match="Cannot load bond"):
        bc.load_config(path)


def test_rerun_removes_only_stale_generated_outputs_for_current_settlement(tmp_path):
    from markets_workbench.fixed_income.reporting import pdf_name

    first = bc.run(config(), scores=scores(), oas_history=history())
    bc.write_outputs(first, tmp_path)
    old_pdf = tmp_path / pdf_name(first)
    old_pdf.write_bytes(b"old PDF")
    keep = [tmp_path / "credit_2026-10-01.csv", tmp_path / "owner-notes.txt"]
    for path in keep:
        path.write_text("keep", encoding="utf-8")
    second = bc.run(config())
    paths = bc.write_outputs(second, tmp_path)
    assert len(paths) == 8
    assert not (tmp_path / f"credit_{SETTLEMENT}.csv").exists()
    assert not (tmp_path / f"consistency_{SETTLEMENT}.csv").exists()
    assert not old_pdf.exists()
    assert all(p.read_text() == "keep" for p in keep)


def test_future_curve_rejected_by_parser_resolver_and_pure_engine(monkeypatch):
    raw = raw_config()
    raw["curve"]["as_of"] = date(2026, 11, 16)
    with pytest.raises(ValueError, match="curve.as_of"):
        parse(raw)
    cfg = config()
    future = replace(cfg.curve, as_of=date(2026, 11, 16))
    with pytest.raises(ValueError, match="curve date"):
        bc.run(replace(cfg, curve=future))
    early = bc.live_config(cfg, settlement=date(2026, 11, 14), clean_price=98, horizon_months=9)
    with pytest.raises(ValueError, match="curve date"):
        bc.run(early)
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda day: pytest.fail("future request"))
    with pytest.raises(ValueError, match="curve-date"):
        data_inputs.resolve(replace(cfg, curve=None), curve_date=date(2026, 11, 16))
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda day: future)
    with pytest.raises(ValueError, match="curve date"):
        bc.run(replace(cfg, curve=None), par_curve=future)
    with pytest.raises(ValueError, match="curve date"):
        data_inputs.resolve(replace(cfg, curve=None))


def test_future_screen_rows_are_not_issuer_or_peer_context():
    future = scores().with_columns(pl.lit("2026-11-16").alias("as_of"))
    result = bc.run(config(), scores=future)
    assert result.issuer is result.consistency is None
    assert result.flags().filter(pl.col("driver") == "credit_trend")["reading"][0] == "n/a"
    mixed = scores().with_columns(
        pl.when(pl.col("ticker") == "P1")
        .then(pl.lit("2026-11-16"))
        .otherwise(pl.col("as_of"))
        .alias("as_of")
    )
    assert bc.run(config(), scores=mixed).issuer.comparison["peer_count"].to_list() == [2] * 6


@pytest.mark.parametrize("source", ["yfinance"])
def test_licensed_quote_provenance_survives_every_derived_table_and_snapshot(source):
    raw = raw_config()
    raw["market"]["source"] = source
    result = bc.run(parse(raw))
    for frame in (result.measures_frame(), result.cash_flows(), result.yields, result.scenarios):
        with pytest.raises(provenance.ProvenanceError):
            provenance.assert_publishable(frame)
    assert parse(tomllib.loads(reporting.effective_inputs(result))).market.source == source
    raw["market"]["source"] = "unknown"
    with pytest.raises(ValueError, match="market.source"):
        parse(raw)


def test_missing_oas_has_no_observation_date_or_oas_measure_rows():
    result = bc.run(config())
    assert "OAS: n/a." in reporting.render_summary(result)
    assert not result.measures_frame().filter(pl.col("measure").str.starts_with("oas_")).height


def test_measure_display_uses_bp_precise_yields_and_dv01():
    result = bc.run(config())
    rows = {r["measure"]: r for r in reporting.measure_display(result).iter_rows(named=True)}
    assert rows["ytm"]["value"] == "8.00%"
    assert rows["g spread"]["value"] == "200" and rows["g spread"]["unit"] == "bp"
    assert rows["dv01"]["value"] == f"{result.measures.dv01:.5f}"
    assert rows["horizon end yield"]["value"] == f"{result.horizon.end_yield:.2%}"
    assert result.measures_frame().filter(pl.col("measure") == "g_spread")["unit"][0] == "decimal"


def test_resolved_curve_fills_a_blank_source_note_for_reload():
    cfg = config()
    cfg = replace(cfg, curve=None, sources={**cfg.sources, "curve.par_yields": ""})
    result = bc.run(cfg, par_curve=config().curve)
    frozen = parse(tomllib.loads(reporting.effective_inputs(result)))
    assert frozen.sources["curve.par_yields"].startswith("Resolved Treasury curve")
    assert frozen.curve == result.par_curve


def test_source_resolution_rechecks_expired_fred_disk_cache(tmp_path, monkeypatch):
    cfg = config()
    monkeypatch.setattr(fred.utils, "get_project_root", lambda: tmp_path)
    monkeypatch.setattr(fred, "_RECORDS_MEMO", {"fred_MSPUS": ["unrelated"]})
    current = [1.16]
    calls = []

    def observations(series):
        calls.append(series)
        return [{"date": str(SETTLEMENT), "value": current[0]}]

    monkeypatch.setattr(fred, "_fetch_observations", observations)
    _, first = data_inputs.resolve(cfg)
    assert first["oas_bp"].unique().to_list() == [pytest.approx(116)]
    for path in (tmp_path / ".data/fred").glob("*.json"):
        old = time.time() - 2 * 86400
        os.utime(path, (old, old))
    current[0] = 2.16
    _, second = data_inputs.resolve(cfg)
    assert second["oas_bp"].unique().to_list() == [pytest.approx(216)]
    assert len(calls) == 14
    assert fred._RECORDS_MEMO["fred_MSPUS"] == ["unrelated"]
    before = dict(fred._RECORDS_MEMO)
    data_inputs.resolve(cfg, use_fred=False)
    assert len(calls) == 14 and fred._RECORDS_MEMO == before


def test_scaffold_null_identity_is_a_blank_placeholder():
    raw = tomllib.loads(bc.scaffold("new", {"ticker": None, "company_name": None}))
    assert raw["bond"]["issuer_ticker"] == raw["bond"]["issuer_name"] == ""
