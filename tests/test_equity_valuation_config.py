"""Tests for the per-ticker valuation files (markets_workbench.equity.valuation_config).

A synthetic screen row is seeded, written, read back and run. The seeded numbers are
worked by hand in the comments.
"""

from __future__ import annotations

import copy
import math
import re
import tomllib

import polars as pl
import pytest

from markets_workbench.equity import paths
from markets_workbench.equity import valuation as v
from markets_workbench.equity import valuation_config as vc

RF, ERP = 0.04, 0.05

ROW = {
    "ticker": "abc",
    "company_name": "ABC Corp",
    "sector": "Industrials",
    "theme": "corporate",
    "as_of": "2026-09-30",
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
    "beta": 1.2,
    "net_income_ttm": 210e6,
    "dividends_fy": 80e6,
    "roe_fy": 0.14,
}
# CAPM: Blume beta 0.67 x 1.2 + 0.33 = 1.134; r_e = 4% + 1.134 x 5% = 9.67%
COST_OF_EQUITY = 0.0967

# A life insurer whose 1.5B of total equity carries 200M of preferred stock and 100M of
# noncontrolling interest, so 1.2B is common at the latest quarter (1.15B at fiscal year
# end); 210M of net income is 185M to common after preferred dividends and the NCI share.
INSURER = {
    **ROW,
    "theme": "insurance_life",
    "equity_fye": 1.5e9,
    "common_equity_q": 1.2e9,
    "common_equity_fy": 1.15e9,
    "preferred_used_q": 200e6,
    "net_income_ttm": 210e6,
    "net_income_common_ttm": 185e6,
}

BENEISH_YEAR = {
    "sales": 2e9,
    "cogs": 1.2e9,
    "receivables": 200e6,
    "current_assets": 800e6,
    "ppe": 1e9,
    "depreciation": 90e6,
    "total_assets": 3e9,
    "sga": 300e6,
    "current_liabilities": 500e6,
    "long_term_debt": 1e9,
}


def _seed(row: dict | None = None, **changes) -> dict:
    return vc.scaffold({**(row or ROW), **changes}, risk_free=RF, equity_risk_premium=ERP)


def _raw(data: dict | None = None) -> dict:
    return tomllib.loads(vc.render_scaffold(data or _seed()))


def _raw_with_optional_tables() -> dict:
    raw = copy.deepcopy(_raw())
    raw["lbo"] = {"ebitda": 380e6, "entry_multiple": 10.0, "exit_multiple": 10.0, "debt_pct": 0.5}
    raw["beneish"] = {
        "current": {**BENEISH_YEAR, "income_continuing": 200e6, "cfo": 250e6},
        "prior": dict(BENEISH_YEAR),
    }
    return raw


def _scores() -> pl.DataFrame:
    rows = [
        # ticker, sector, theme, passes, ev_ebitda_fy, ev_sales_ttm, pe_ttm, pb
        ("ABC", "Industrials", "corporate", True, 10.0, 2.0, 20.0, None),
        ("P1", "Industrials", "corporate", True, 8.0, 1.5, 15.0, None),
        ("P2", "Industrials", "corporate", True, 12.0, 2.5, 25.0, None),
        ("P3", "Industrials", "corporate", True, 14.0, 3.0, None, None),
        ("FAIL", "Industrials", "corporate", False, 99.0, 99.0, 99.0, None),
        ("OTHER", "Technology", "corporate", True, 30.0, 8.0, 40.0, None),
        ("LIFE", "Industrials", "insurance_life", True, None, None, 9.0, 1.1),
    ]
    frame = pl.DataFrame(
        rows,
        schema={
            "ticker": pl.String,
            "sector": pl.String,
            "theme": pl.String,
            "passes_filters": pl.Boolean,
            "ev_ebitda_fy": pl.Float64,
            "ev_sales_ttm": pl.Float64,
            "pe_ttm": pl.Float64,
            "pb": pl.Float64,
        },
        orient="row",
    )
    abc = {k: val for k, val in ROW.items() if k not in frame.columns}
    return frame.with_columns(
        [
            pl.when(pl.col("ticker") == "ABC").then(pl.lit(val)).otherwise(None).alias(k)
            for k, val in abc.items()
        ]
    )


# ------------------------------------------------------------------ scaffold


def test_scaffold_seeds_every_number():
    data = _seed()
    assert data["company"] == {
        "ticker": "ABC",
        "name": "ABC Corp",
        "lens": "corporate",
        "as_of": "2026-09-30",
        "price_source": "yfinance",
    }
    assert data["market"] == {
        "price": 50.0,
        "price_date": "2026-09-30",
        "shares": 105e6,  # shares, the current count, ahead of diluted_shares_fy
        "net_debt": 600e6,  # -net_cash
        "minority_interest": 0.0,
        "preferred": 0.0,
        "non_operating_assets": 0.0,
    }
    w = data["wacc"]
    assert w["risk_free"] == RF and w["equity_risk_premium"] == ERP
    assert w["beta"] == 1.2
    assert w["pretax_cost_of_debt"] == pytest.approx(0.05)  # 50M / 1B
    assert w["tax_rate"] == 0.24
    assert w["debt_weight"] == pytest.approx(0.1667)  # 1B / (1B + 5B)
    assert w["size_premium"] == 0.0
    d = data["dcf"]
    assert d["revenue"] == 2e9
    assert d["horizon"] == 5
    # 10% fading by (2.5% - 10%) / 4 = -1.875 points a year to 2.5% in year 5
    assert d["revenue_growth"] == pytest.approx([0.10, 0.08125, 0.0625, 0.04375, 0.025], abs=1e-4)
    assert d["ebit_margin"] == 0.15  # ebit_margin_fy ahead of operating_margin_ttm
    assert d["terminal_growth"] == 0.025
    assert d["tax_rate"] == 0.24
    assert d["capex_pct_revenue"] == pytest.approx(0.07)  # 133M / 1.9B
    assert d["da_pct_revenue"] == pytest.approx(0.05)  # 95M / 1.9B
    assert "sales_to_capital" not in d
    assert d["mid_year"] is False
    assert data["multiples"] == {"ebitda": 380e6, "earnings": 210e6, "book_value": 1.5e9}
    assert data["ddm"] == {
        "last_dividend": pytest.approx(0.8),  # 80M / 100M fiscal-year diluted shares
        "terminal_growth": 0.025,
    }
    # left out of [ddm] so it follows [wacc]; the seed-time CAPM is kept for the comment
    assert data["derived"] == {"ddm.required_return": pytest.approx(COST_OF_EQUITY)}
    assert "residual_income" not in data
    assert data["notes"] == []


def test_scaffold_scenarios_and_grids():
    data = _seed()
    growth = data["dcf"]["revenue_growth"]
    s = data["scenarios"]
    assert {k: spec["probability"] for k, spec in s.items()} == {
        "bull": 0.25,
        "base": 0.5,
        "bear": 0.25,
    }
    assert s["base"] == {"probability": 0.5}
    assert s["bull"]["revenue_growth"] == pytest.approx([g + 0.02 for g in growth])
    assert s["bear"]["revenue_growth"] == pytest.approx([g - 0.02 for g in growth])
    assert s["bull"]["ebit_margin"] == pytest.approx(0.17)
    assert s["bear"]["ebit_margin"] == pytest.approx(0.13)
    wacc_grid, margin_grid = data["grids"]
    base = v.wacc(
        risk_free=RF,
        equity_risk_premium=ERP,
        beta=1.2,
        pretax_cost_of_debt=0.05,
        tax_rate=0.24,
        debt_weight=0.1667,
    ).wacc
    assert wacc_grid["rows"]["field"] == "wacc"
    assert wacc_grid["rows"]["values"] == pytest.approx(
        [base + d for d in (-0.02, -0.01, 0, 0.01, 0.02)], abs=1e-4
    )
    assert wacc_grid["cols"] == {
        "field": "terminal_growth",
        "values": pytest.approx([0.015, 0.02, 0.025, 0.03, 0.035]),
    }
    assert margin_grid["rows"]["values"] == pytest.approx([0.11, 0.13, 0.15, 0.17, 0.19])
    mean = sum(growth) / 5
    assert margin_grid["cols"]["field"] == "revenue_growth"
    assert margin_grid["cols"]["values"] == pytest.approx(
        [mean + d for d in (-0.04, -0.02, 0, 0.02, 0.04)], abs=1e-4
    )


def test_scaffold_null_inputs_give_none_and_notes():
    data = _seed(
        beta=None,
        ebit_margin_fy=None,
        operating_margin_ttm=None,
        net_cash=None,
        interest_expense_fy=None,
        capex_fy=None,
        nopat_tax_rate=None,
        dividends_fy=None,
        revenue_cagr_2y=None,
        ebitda_fy=None,
        shares=None,
    )
    assert data["wacc"]["beta"] is None
    assert data["dcf"]["ebit_margin"] is None
    assert data["market"]["net_debt"] == 0.0
    assert data["market"]["shares"] == 100e6  # falls back to diluted_shares_fy
    assert data["wacc"]["pretax_cost_of_debt"] == pytest.approx(RF + 0.02)
    assert data["wacc"]["tax_rate"] == data["dcf"]["tax_rate"] == 0.21
    assert data["dcf"]["sales_to_capital"] == 2.0
    assert "capex_pct_revenue" not in data["dcf"] and "da_pct_revenue" not in data["dcf"]
    # revenue_ttm_yoy replaces the missing two-year CAGR
    assert data["dcf"]["revenue_growth"][0] == pytest.approx(0.12)
    assert data["multiples"]["ebitda"] is None
    assert "ddm" not in data
    assert data["grids"] == []
    assert "ebit_margin" not in data["scenarios"]["bull"]  # no margin to shift
    joined = "\n".join(data["notes"])
    for fragment in (
        "wacc.beta",
        "market.shares",
        "dcf.ebit_margin",
        "market.net_debt",
        "wacc.pretax_cost_of_debt",
        "nopat_tax_rate is null",
        "capex_fy missing",
        "ddm: not added",
        "multiples.ebitda",
        "grids: wacc by terminal_growth",
        "grids: ebit_margin by revenue_growth",
    ):
        assert fragment in joined


def test_scaffold_clips_tax_cost_of_debt_and_growth():
    high = _seed(nopat_tax_rate=0.5, interest_expense_fy=300e6, revenue_cagr_2y=3.0)
    assert high["wacc"]["tax_rate"] == 0.35
    assert high["wacc"]["pretax_cost_of_debt"] == 0.12  # 30% clipped
    assert high["dcf"]["revenue_growth"][0] == 1.0  # 300% clipped before the fade
    assert any("clipped to 1.00" in n for n in high["notes"])
    low = _seed(nopat_tax_rate=-0.1, interest_expense_fy=1e6)
    assert low["wacc"]["tax_rate"] == 0.0
    assert low["wacc"]["pretax_cost_of_debt"] == 0.02  # 0.1% clipped


def test_scaffold_seeds_current_shares_and_annual_dividend_per_share():
    data = _seed()
    assert data["market"]["shares"] == 105e6  # shares, the count market_cap uses
    assert data["sources"]["market.shares"].startswith("screen shares, the count market_cap")
    assert data["ddm"]["last_dividend"] == pytest.approx(0.8)  # 80M / 100M FY diluted
    assert not any(n.startswith(("market.shares", "ddm.last_dividend")) for n in data["notes"])
    # no current count: the fiscal-year diluted average stands in, with a note
    fallback = _seed(shares=None)
    assert fallback["market"]["shares"] == 100e6
    assert "diluted_shares_fy" in fallback["sources"]["market.shares"]
    assert any(n.startswith("market.shares: shares (the current") for n in fallback["notes"])
    assert fallback["ddm"]["last_dividend"] == pytest.approx(0.8)  # still the annual count
    # no fiscal-year count: dividends per share on the current count, with a note
    current = _seed(diluted_shares_fy=None)
    assert current["ddm"]["last_dividend"] == pytest.approx(80 / 105, abs=1e-4)
    assert any(n.startswith("ddm.last_dividend: diluted_shares_fy") for n in current["notes"])


def test_scaffold_insurer_seeds_common_equity_and_preferred():
    data = _seed(INSURER)
    assert data["company"]["lens"] == "insurance_life"
    assert data["market"]["preferred"] == 200e6  # preferred_used_q
    assert data["market"]["minority_interest"] == 0.0
    # P/E and P/B on the screen's common basis, not total earnings and equity_fye
    assert data["multiples"] == {"ebitda": 380e6, "earnings": 185e6, "book_value": 1.2e9}
    assert data["residual_income"] == {
        "book_value": 1.2e9,  # common_equity_q
        "roe": 0.14,
        "payout_ratio": 0.4,
        "persistence": 0.6,
        "horizon": 5,
    }
    assert data["derived"] == {
        "residual_income.cost_of_equity": pytest.approx(COST_OF_EQUITY),
        "ddm.required_return": pytest.approx(COST_OF_EQUITY),
    }
    assert any("residual income is the primary model" in n for n in data["notes"])
    # the fiscal-year common book when the latest quarter is missing
    fy = _seed(INSURER, common_equity_q=None)
    assert fy["multiples"]["book_value"] == fy["residual_income"]["book_value"] == 1.15e9
    # no common book or earnings: unseeded with notes, never equity_fye or net_income_ttm
    bare = _seed(INSURER, common_equity_q=None, common_equity_fy=None, net_income_common_ttm=None)
    assert bare["multiples"]["book_value"] is None
    assert bare["residual_income"]["book_value"] is None
    assert bare["multiples"]["earnings"] is None
    joined = "\n".join(bare["notes"])
    assert "equity_fye is not used" in joined
    assert "multiples.earnings: net_income_common_ttm is null" in joined
    # a corporate row keeps total figures and a zero preferred claim
    corporate = _seed()
    assert corporate["multiples"]["book_value"] == 1.5e9
    assert corporate["market"]["preferred"] == 0.0


def test_scaffold_insurer_debt_falls_back_to_the_insurer_debt_item():
    # A managed-care filer's shape: the frames report no debt (debt_source none_reported, total_debt 0),
    # so net_cash is just cash and short-term investments, 400M; the insurer debt item
    # carries 1.2B at the latest balance sheet and 1.1B at fiscal year end.
    row = {**INSURER, "total_debt": 0.0, "net_cash": 400e6, "debt_used_q": 1.2e9}
    data = _seed(row, debt_used_fy=1.1e9)
    assert data["market"]["net_debt"] == 800e6  # 1.2B - 400M
    assert data["wacc"]["pretax_cost_of_debt"] == 0.0417  # 50M / 1.2B
    assert data["wacc"]["debt_weight"] == 0.1935  # 1.2B / (1.2B + 5B)
    assert data["sources"]["market.net_debt"] == (
        "screen debt_used_q - net_cash (cash and short-term investments), run 2026-09-30"
    )
    assert data["sources"]["wacc.debt_weight"] == (
        "screen debt_used_q / (debt_used_q + market_cap), run 2026-09-30"
    )
    assert any(
        n.startswith("market.net_debt, wacc.pretax_cost_of_debt, wacc.debt_weight: total_debt is 0")
        and "debt_used_q" in n
        for n in data["notes"]
    )
    assert vc.config_from_dict(_raw(data)).market.net_debt == 800e6
    # a null frames total and no latest quarter: the fiscal-year item, 1.1B - 400M
    fy = _seed(row, total_debt=None, debt_used_q=None, debt_used_fy=1.1e9)
    assert fy["market"]["net_debt"] == 700e6
    assert any("total_debt is null" in n and "debt_used_fy" in n for n in fy["notes"])
    # no cash figure either: the gross insurer debt, with a note
    gross = _seed(row, net_cash=None)
    assert gross["market"]["net_debt"] == 1.2e9
    assert any("set to debt_used_q with no cash offset" in n for n in gross["notes"])
    # a reported frames total wins, and a corporate row never falls back
    reported = _seed(INSURER, debt_used_q=3e9)
    assert reported["market"]["net_debt"] == 600e6 and reported["wacc"]["debt_weight"] == 0.1667
    corporate = _seed(ROW, total_debt=0.0, net_cash=400e6, debt_used_q=1.2e9)
    assert corporate["market"]["net_debt"] == -400e6
    assert corporate["wacc"]["debt_weight"] == 0.0
    # no insurer debt either: the zero-debt seeds, as before
    bare = _seed(row, debt_used_q=None)
    assert bare["market"]["net_debt"] == -400e6 and bare["wacc"]["debt_weight"] == 0.0


def test_scaffold_insurer_debt_keeps_a_reported_zero():
    # Only an unreported frames total falls back, and a zero at the latest balance sheet
    # is not replaced by an older fiscal-year balance.
    row = {**INSURER, "total_debt": 0.0, "net_cash": 400e6, "debt_used_q": 1.2e9}
    unreported = _seed(row, debt_source="none_reported")
    assert unreported["market"]["net_debt"] == 800e6
    for source in vc.FRAMES_DEBT_REPORTED:
        reported_zero = _seed(row, debt_source=source)
        assert reported_zero["market"]["net_debt"] == -400e6
        assert reported_zero["wacc"]["debt_weight"] == 0.0
        assert not any("debt_used_q" in n for n in reported_zero["notes"])
    repaid = _seed(row, debt_source="none_reported", debt_used_q=0.0, debt_used_fy=1.1e9)
    assert repaid["market"]["net_debt"] == -400e6
    assert repaid["wacc"]["debt_weight"] == 0.0
    assert not any("debt_used_fy" in n for n in repaid["notes"])


def test_scaffold_unknown_lens_falls_back_to_corporate():
    data = _seed(theme="none")
    assert data["company"]["lens"] == "corporate"
    assert any("company.lens" in n for n in data["notes"])


def test_scaffold_floors_a_low_beta_with_a_note():
    data = _seed(beta=-1.0)
    assert data["wacc"]["beta"] == vc.MIN_SEED_BETA == 0.2
    assert data["sources"]["wacc.beta"].startswith("floor 0.2; screen beta -1.0 is below it")
    # raw Blume beta 0.67 x -1.0 + 0.33 = -0.34: r_e = 4% - 1.7% = 2.3%, below the 4% rf
    note = next(n for n in data["notes"] if n.startswith("wacc.beta"))
    assert "raw beta -1.0 is below the 0.2 floor" in note
    assert "cost of equity of 0.0230 against a risk-free rate of 0.0400" in note
    # floored: Blume 0.67 x 0.2 + 0.33 = 0.464, r_e = 4% + 0.464 x 5% = 6.32%
    assert data["derived"]["ddm.required_return"] == pytest.approx(0.0632)
    assert vc.config_from_dict(_raw(data)).cost_of_equity() == pytest.approx(0.0632)
    at_floor = _seed(beta=0.2)
    assert at_floor["wacc"]["beta"] == 0.2
    assert not any(n.startswith("wacc.beta") for n in at_floor["notes"])


def test_scaffold_warns_when_discount_rate_is_below_terminal_growth():
    # beta 0.5 at rf 0 and ERP 2%: Blume 0.665, r_e = 1.33%, below 2.5% terminal growth
    data = vc.scaffold({**ROW, "beta": 0.5}, risk_free=0.0, equity_risk_premium=0.02)
    assert any("need both above terminal growth" in n for n in data["notes"])


def test_scaffold_needs_a_ticker():
    with pytest.raises(ValueError, match="ticker"):
        _seed(ticker=None)


# ------------------------------------------------------------------ write and load


def test_write_load_round_trip(tmp_path):
    data = _seed()
    path = vc.write_scaffold(tmp_path / "valuation" / "ABC.toml", data)
    text = path.read_text(encoding="utf-8")
    assert "price = 50.0  # screen close, run 2026-09-30" in text
    assert "capex_pct_revenue = 0.07  # screen |capex_fy| / revenue_fy, run 2026-09-30" in text
    assert vc.render_scaffold(data) == text  # deterministic
    config = vc.load_config(path)
    assert config.company == vc.Company("ABC", "ABC Corp", "corporate", "2026-09-30", "yfinance")
    assert config.market.price == 50.0 and config.market.shares == 105e6
    assert config.market.net_debt == 600e6
    assert config.wacc.debt_weight == pytest.approx(0.1667)
    assert config.dcf["revenue_growth"] == tuple(data["dcf"]["revenue_growth"])
    assert config.dcf["horizon"] == 5 and config.dcf["mid_year"] is False
    assert config.multiples == vc.Multiples(None, 380e6, 210e6, 1.5e9)
    assert "# required_return = 0.0967  # follows the [wacc] CAPM" in text
    assert config.ddm == {"last_dividend": 0.8, "terminal_growth": 0.025}
    assert config.ddm_inputs().required_return == pytest.approx(COST_OF_EQUITY)
    assert config.residual_income is None and config.lbo is None and config.beneish is None
    assert list(config.scenarios) == ["bull", "base", "bear"]
    assert config.scenarios["bull"].overrides["ebit_margin"] == pytest.approx(0.17)
    assert [g.name for g in config.grids] == [
        "wacc_by_terminal_growth",
        "ebit_margin_by_revenue_growth",
    ]
    # every grid key carries a comment, so the Excel Sources sheet has no blanks
    grids_text = text.split("[[grids]]", 1)[1]
    keys = ("name =", "rows =", "cols =")
    grid_lines = [ln for ln in grids_text.splitlines() if ln.startswith(keys)]
    assert len(grid_lines) == 6 and all("  # " in ln for ln in grid_lines)
    assert (
        'name = "wacc_by_terminal_growth"  # FCFF value per share, wacc (rows) by '
        "terminal_growth (cols), each centered on its seed" in text
    )
    assert (
        "values = [0.015, 0.02, 0.025, 0.03, 0.035] }  # 5 values, -0.01 to +0.01 by "
        "0.005, centered on the default terminal growth 0.025" in text
    )
    assert config.cost_of_equity() == pytest.approx(COST_OF_EQUITY)
    assert config.fcff_inputs().wacc == pytest.approx(config.wacc_result().wacc)


def test_write_scaffold_refuses_to_overwrite(tmp_path):
    path = vc.write_scaffold(tmp_path / "ABC.toml", _seed())
    with pytest.raises(FileExistsError):
        vc.write_scaffold(path, _seed())
    vc.write_scaffold(path, _seed(close=60.0), overwrite=True)
    assert vc.load_config(path).market.price == 60.0


def test_unseeded_values_are_commented_out_and_block_loading(tmp_path):
    data = _seed(ebit_margin_fy=None, operating_margin_ttm=None)
    path = vc.write_scaffold(tmp_path / "ABC.toml", data)
    text = path.read_text(encoding="utf-8")
    assert "# ebit_margin =   # not seeded; see the notes at the top" in text
    assert "# - dcf.ebit_margin: ebit_margin_fy and operating_margin_ttm are null" in text
    with pytest.raises(ValueError, match=r"\[dcf\] is missing \['ebit_margin'\]"):
        vc.load_config(path)


def test_discount_rates_follow_wacc_unless_set_in_the_file():
    data = _seed(INSURER)
    text = vc.render_scaffold(data)
    assert "# cost_of_equity = 0.0967  # follows the [wacc] CAPM" in text
    assert "# required_return = 0.0967  # follows the [wacc] CAPM" in text
    raw = copy.deepcopy(tomllib.loads(text))
    assert "cost_of_equity" not in raw["residual_income"]
    assert "required_return" not in raw["ddm"]
    # editing beta reaches every model: Blume 0.67 x 1.5 + 0.33 = 1.335,
    # r_e = 4% + 1.335 x 5% = 10.675%
    raw["wacc"]["beta"] = 1.5
    config = vc.config_from_dict(raw)
    assert config.cost_of_equity() == pytest.approx(0.10675)
    assert config.residual_income_inputs().cost_of_equity == pytest.approx(0.10675)
    assert config.ddm_inputs().required_return == pytest.approx(0.10675)
    result = vc.run(config)
    # DDM: 0.80 x 1.025 / (10.675% - 2.5%) = 10.031
    assert result.ddm.value == pytest.approx(0.8 * 1.025 / (0.10675 - 0.025))
    # an explicit value in the file is kept whatever beta says
    raw["residual_income"]["cost_of_equity"] = 0.09
    raw["ddm"]["required_return"] = 0.08
    pinned = vc.config_from_dict(raw)
    assert pinned.residual_income_inputs().cost_of_equity == 0.09
    assert pinned.ddm_inputs().required_return == 0.08


# ------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda r: r["scenarios"]["bull"].update(probability=0.3), "sum to 1"),
        (lambda r: r["dcf"].update(sales_to_capital=2.0), "exactly one of"),
        (lambda r: r["dcf"].pop("capex_pct_revenue"), "exactly one of"),
        (lambda r: r["grids"][0]["rows"].update(field="beta"), "not a \\[dcf\\] field"),
        (lambda r: r["grids"][1]["cols"].update(field="ebit_margin"), "different fields"),
        (lambda r: r["company"].update(lens="bank"), "company.lens"),
        (lambda r: r.update(dfc={}), "unknown tables"),
        (lambda r: r["dcf"].update(revnue=1.0), "unknown keys"),
        (lambda r: r["market"].pop("shares"), "missing"),
        (lambda r: r["dcf"].update(terminal_growth=0.5), "terminal_growth must be below wacc"),
        (lambda r: r["scenarios"]["bear"].update(shares=1.0), "unknown keys"),
        (lambda r: r["ddm"].update(terminal_growth=0.2), "\\[ddm\\]"),
    ],
)
def test_validation_errors(mutate, message):
    raw = copy.deepcopy(_raw())
    mutate(raw)
    with pytest.raises(ValueError, match=message):
        vc.config_from_dict(raw)


@pytest.mark.parametrize(
    "path",
    [
        "market.net_debt",
        "market.minority_interest",
        "market.preferred",
        "market.non_operating_assets",
        "multiples.revenue",
        "multiples.ebitda",
        "multiples.earnings",
        "multiples.book_value",
        "ddm.high_growth",
        "lbo.interest_rate",
        "beneish.current.sales",
    ],
)
def test_single_number_fields_reject_lists(path):
    raw = _raw_with_optional_tables()
    vc.config_from_dict(raw)  # loads before the edit
    *tables, key = path.split(".")
    table = raw
    for name in tables:
        table = table[name]
    table[key] = [0.1] * 5
    with pytest.raises(ValueError, match=rf"{re.escape(path)} takes a single number, not a list"):
        vc.config_from_dict(raw)


def test_per_year_fields_take_lists():
    raw = _raw_with_optional_tables()  # [dcf] and scenario growth paths are lists already
    raw["lbo"]["ebitda_growth"] = [0.05] * 5
    config = vc.config_from_dict(raw)
    assert config.dcf["revenue_growth"] == tuple(raw["dcf"]["revenue_growth"])
    assert config.scenarios["bull"].overrides["revenue_growth"] == tuple(
        raw["scenarios"]["bull"]["revenue_growth"]
    )
    assert config.lbo["ebitda_growth"] == (0.05,) * 5
    insurer = copy.deepcopy(_raw(_seed(INSURER)))
    insurer["residual_income"]["roe"] = [0.14, 0.13, 0.12, 0.12, 0.12]
    ri = vc.config_from_dict(insurer).residual_income
    assert ri["roe"] == (0.14, 0.13, 0.12, 0.12, 0.12)


def test_optional_lbo_and_beneish_tables_parse_and_run():
    raw = _raw_with_optional_tables()
    result = vc.run(vc.config_from_dict(raw))
    # flat EBITDA, no debt paydown inputs: exit EV equals entry EV
    assert result.lbo is not None and result.lbo.exit_ev == pytest.approx(3.8e9)
    assert result.beneish is not None and result.beneish.m_score is not None
    raw["beneish"]["current"].pop("cfo")
    with pytest.raises(ValueError, match="beneish.current"):
        vc.config_from_dict(raw)


# ------------------------------------------------------------------ peers


def test_peers_for_same_sector_and_lens_passing_only():
    peers = vc.peers_for(_scores(), "abc")
    assert peers.get_column("ticker").to_list() == ["P1", "P2", "P3"]
    assert peers.columns == ["ticker", "sector", "theme", "ev_ebitda", "ev_sales", "pe", "pb"]
    assert peers.get_column("pe").to_list() == [15.0, 25.0, None]


def test_peers_for_unknown_ticker_and_missing_columns():
    assert vc.peers_for(_scores(), "ZZZ").is_empty()
    slim = _scores().drop("pb", "passes_filters")
    peers = vc.peers_for(slim, "ABC")
    assert "pb" not in peers.columns
    assert "FAIL" in peers.get_column("ticker").to_list()  # no filter column, nothing dropped


# ------------------------------------------------------------------ run


def test_run_on_scaffold():
    config = vc.config_from_dict(_raw())
    result = vc.run(config, vc.peers_for(_scores(), "ABC"))
    assert result.wacc == config.wacc_result()
    assert result.projection.height == 5
    assert result.fcff.per_share_gordon is not None and math.isfinite(result.fcff.per_share_gordon)
    assert result.target is not None and math.isfinite(result.target.target)
    scenarios = dict(result.scenarios.select("scenario", "value").iter_rows())
    assert scenarios["base"] == pytest.approx(result.fcff.per_share_gordon)
    assert scenarios["bull"] > scenarios["base"] > scenarios["bear"]
    assert set(result.grids) == {"wacc_by_terminal_growth", "ebit_margin_by_revenue_growth"}
    for grid in result.grids.values():
        assert grid.height == 25
        assert grid.get_column("solved").sum() > 0
        assert grid.columns[2:] == ["per_share", "solved"]
    margin_grid = result.grids["ebit_margin_by_revenue_growth"]
    assert margin_grid.get_column("solved").all()
    summary = result.summary()
    assert summary.columns == ["model", "value_per_share", "upside_vs_price"]
    models = summary.get_column("model").to_list()
    assert models == [
        "fcff_gordon",
        "ddm",
        "peer_ev_ebitda",
        "peer_ev_sales",
        "peer_pe",
        "scenario_target",
    ]
    for value, upside in summary.select("value_per_share", "upside_vs_price").iter_rows():
        assert upside == pytest.approx(value / 50.0 - 1)
    # DDM: 0.80 x 1.025 / (9.67% - 2.5%) = 11.437
    ddm = summary.filter(pl.col("model") == "ddm").item(0, "value_per_share")
    assert ddm == pytest.approx(0.8 * 1.025 / (COST_OF_EQUITY - 0.025))
    # peer EV/EBITDA median 12x: (12 x 380M - 600M net debt) / 105M shares = 37.714
    ev_ebitda = summary.filter(pl.col("model") == "peer_ev_ebitda").item(0, "value_per_share")
    assert ev_ebitda == pytest.approx(3960 / 105)


def test_run_insurer_values_residual_income_per_share():
    config = vc.config_from_dict(_raw(_seed(INSURER)))
    result = vc.run(config)
    assert result.peers is None
    assert result.inputs.preferred_stock == 200e6  # the FCFF cross-check deducts preferred
    assert result.residual_income is not None
    summary = result.summary()
    ri = summary.filter(pl.col("model") == "residual_income").item(0, "value_per_share")
    assert ri == pytest.approx(result.residual_income.value / 105e6)
    # ROE 14% above a 9.67% cost of equity: value above common book (1.2B / 105M = 11.43)
    assert ri > 1.2e9 / 105e6


def test_write_outputs(tmp_path):
    result = vc.run(vc.config_from_dict(_raw()), vc.peers_for(_scores(), "ABC"))
    paths = vc.write_outputs(result, tmp_path / "ABC")
    assert sorted(p.name for p in paths) == sorted(
        f"{name}_2026-09-30.csv"
        for name in (
            "projection",
            "summary",
            "scenarios",
            "peers",
            "grid_wacc_by_terminal_growth",
            "grid_ebit_margin_by_revenue_growth",
        )
    )
    assert pl.read_csv(tmp_path / "ABC" / "summary_2026-09-30.csv").height == 6
    assert not any(p.name.startswith("merger_") for p in paths)  # no [merger] table


def test_an_as_of_cannot_write_outside_the_output_folder(tmp_path):
    """as_of names the files, and a shared file controls it: it must not name a folder."""
    raw = _raw()
    raw["company"]["as_of"] = "x/../../ESCAPED"
    result = vc.run(vc.config_from_dict(raw), vc.peers_for(_scores(), "ABC"))
    out = tmp_path / "deep" / "ABC"
    paths = vc.write_outputs(result, out)
    assert paths and all(p.resolve().parent == out.resolve() for p in paths)
    assert "summary_x-..-..-ESCAPED.csv" in {p.name for p in paths}


def test_an_unquoted_toml_date_as_of_still_names_the_files(tmp_path):
    """TOML reads `as_of = 2026-09-30` as a date, which names files like the text form."""
    import datetime

    raw = _raw()
    raw["company"]["as_of"] = datetime.date(2026, 9, 30)
    result = vc.run(vc.config_from_dict(raw), vc.peers_for(_scores(), "ABC"))
    paths = vc.write_outputs(result, tmp_path)
    assert "summary_2026-09-30.csv" in {p.name for p in paths}


# ------------------------------------------------------------------ [merger]

#: ABC (the acquirer: $50 x 105M shares in [market]) buys a $40 target with 20M shares.
MERGER_TOML = """
[merger]
target_name = "Target Co"
target_price = 40.0  # undisturbed close
target_price_date = 2026-11-06
target_shares = 20e6
premiums = [0.20, 0.25, 0.30]
synergies = [0.0, 50e6]
probabilities = [0.0, 0.25, 0.5]
source = "test fixture"
"""


def _merger_config(tmp_path) -> vc.ValuationConfig:
    path = tmp_path / "ABC.toml"
    path.write_text(vc.render_scaffold(_seed()) + MERGER_TOML, encoding="utf-8")
    return vc.load_config(path)


def test_merger_table_parses():
    raw = copy.deepcopy(_raw())
    raw["merger"] = tomllib.loads(MERGER_TOML)["merger"]
    deal = vc.config_from_dict(raw).merger
    assert deal == vc.MergerAssumptions(
        target_name="Target Co",
        target_price=40.0,
        target_shares=20e6,
        premiums=(0.2, 0.25, 0.3),
        probabilities=(0.0, 0.25, 0.5),
        synergies=(0.0, 50e6),
        target_price_date="2026-11-06",
        source="test fixture",
    )
    del raw["merger"]["synergies"]
    assert vc.config_from_dict(raw).merger.synergies == (0.0,)
    assert vc.config_from_dict(_raw()).merger is None


def test_merger_writes_grid_and_weighted_csvs(tmp_path):
    result = vc.run(_merger_config(tmp_path), vc.peers_for(_scores(), "ABC"))
    paths = vc.write_outputs(result, tmp_path / "ABC")
    names = {p.name for p in paths}
    assert {"merger_grid_2026-09-30.csv", "merger_weighted_2026-09-30.csv"} <= names
    assert len(names) == 8  # the six tables of test_write_outputs plus the two

    grid = pl.read_csv(tmp_path / "ABC" / "merger_grid_2026-09-30.csv")
    assert grid.height == 6
    # 20% premium, no synergies: offer 48, ratio 48 / 50 = 0.96, 19.2M new shares;
    # combined 50 x 105M + 40 x 20M = 6,050M over 124.2M shares = 48.71
    row = grid.row(0, named=True)
    assert row["exchange_ratio"] == pytest.approx(0.96)
    assert row["new_shares"] == pytest.approx(19.2e6)
    assert row["acquirer_value_per_share_post"] == pytest.approx(6050 / 124.2)
    assert row["value_transfer"] == pytest.approx(0.2 * 40 * 20e6)

    weighted = pl.read_csv(tmp_path / "ABC" / "merger_weighted_2026-09-30.csv")
    assert weighted.height == 9  # three probabilities x three premiums, no synergies
    assert weighted.get_column("synergies").to_list() == [0.0] * 9
    standalone = result.fcff.per_share_gordon
    assert weighted.get_column("standalone_per_share").to_list() == pytest.approx([standalone] * 9)
    half = weighted.filter((pl.col("probability") == 0.5) & (pl.col("premium") == 0.2))
    assert half.item(0, "weighted_per_share") == pytest.approx(0.5 * standalone + 0.5 * 6050 / 124.2)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda t: t.pop("target_price"), r"\[merger\] is missing \['target_price'\]"),
        (lambda t: t.update(premiums=[]), "merger.premiums must be a non-empty list"),
        (lambda t: t.update(premiums=0.2), "merger.premiums must be a non-empty list"),
        (lambda t: t.update(premiums=[-1.5]), r"\[merger\] premiums must be at least -1"),
        (lambda t: t.update(probabilities=[0.5, 1.2]), "probabilities must be between 0 and 1"),
        (lambda t: t.update(target_price=0.0), "target_price must be positive"),
        (lambda t: t.update(target_shares=[1.0]), "merger.target_shares must be a number"),
        (lambda t: t.update(synergy=[0.0]), r"\[merger\] has unknown keys \['synergy'\]"),
    ],
)
def test_merger_validation(mutate, message):
    raw = copy.deepcopy(_raw())
    raw["merger"] = tomllib.loads(MERGER_TOML)["merger"]
    mutate(raw["merger"])
    with pytest.raises(ValueError, match=message):
        vc.config_from_dict(raw)


# ------------------------------------------------------------------ CLI


def test_per_year_fields_take_shape_tables():
    raw = copy.deepcopy(_raw())
    # linear from -2% to 22% over five years: steps of 6 points
    raw["dcf"]["ebit_margin"] = {"shape": "linear", "start": -0.02, "end": 0.22}
    raw["dcf"]["tax_rate"] = {"shape": "flat", "start": 0.21}
    raw["scenarios"]["bull"]["ebit_margin"] = {
        "shape": "curve",
        "start": 0.0,
        "end": 0.4,
        "curvature": 2.0,
    }
    config = vc.config_from_dict(raw)
    assert config.dcf["ebit_margin"] == pytest.approx((-0.02, 0.04, 0.10, 0.16, 0.22))
    assert config.dcf["tax_rate"] == (0.21,) * 5
    assert config.dcf_shapes == {
        "ebit_margin": paths.PathSpec("linear", start=-0.02, end=0.22),
        "tax_rate": paths.PathSpec("flat", start=0.21),
    }
    # f = 0, 0.25, 0.5, 0.75, 1 squared, times 0.4
    assert config.scenarios["bull"].overrides["ebit_margin"] == pytest.approx(
        (0.0, 0.025, 0.1, 0.225, 0.4)
    )
    result = vc.run(config)
    assert result.projection.get_column("ebit_margin").to_list() == pytest.approx(
        [-0.02, 0.04, 0.10, 0.16, 0.22]
    )
    # a file with no shape records none
    assert vc.config_from_dict(_raw()).dcf_shapes == {}


def test_shape_tables_follow_the_horizon():
    raw = copy.deepcopy(_raw())
    raw["dcf"]["horizon"] = 3
    for table in (raw["dcf"], raw["scenarios"]["bull"], raw["scenarios"]["bear"]):
        table["revenue_growth"] = {"shape": "linear", "start": 0.10, "end": 0.02}
    config = vc.config_from_dict(raw)
    assert config.dcf["revenue_growth"] == pytest.approx((0.10, 0.06, 0.02))
    assert vc.run(config).projection.height == 3
    # without a horizon the listed paths give it; with neither there is nothing to expand over
    raw = copy.deepcopy(_raw())
    del raw["dcf"]["horizon"]
    raw["dcf"]["ebit_margin"] = {"shape": "linear", "start": 0.10, "end": 0.20}
    assert len(vc.config_from_dict(raw).dcf["ebit_margin"]) == len(raw["dcf"]["revenue_growth"])
    raw["dcf"]["revenue_growth"] = {"shape": "flat", "start": 0.05}
    with pytest.raises(ValueError, match=r"\[dcf\] needs horizon when a per-year field uses a shape"):
        vc.config_from_dict(raw)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("dcf.ebit_margin", {"shape": "linear", "start": 0.1}, "dcf.ebit_margin: linear needs"),
        ("dcf.ebit_margin", {"shape": "s", "start": 0.1}, "dcf.ebit_margin: shape must be one of"),
        (
            "dcf.ebit_margin",
            {"shape": "table", "values": [0.1, 0.2]},
            "dcf.ebit_margin: table has 2 values but the horizon is 5 years",
        ),
        (
            "scenarios.bull.ebit_margin",
            {"shape": "curve", "start": 0.1, "end": 0.2, "curvature": 0},
            "scenarios.bull.ebit_margin: curvature must be positive",
        ),
        (
            "dcf.terminal_growth",
            {"shape": "flat", "start": 0.02},
            "dcf.terminal_growth must be a number",
        ),
    ],
)
def test_shape_table_errors(path, value, message):
    raw = copy.deepcopy(_raw())
    *tables, key = path.split(".")
    table = raw
    for name in tables:
        table = table[name]
    table[key] = value
    with pytest.raises(ValueError, match=re.escape(message)):
        vc.config_from_dict(raw)


def test_shape_tables_are_for_dcf_and_scenarios_only():
    insurer = copy.deepcopy(_raw(_seed(INSURER)))
    insurer["residual_income"]["roe"] = {"shape": "linear", "start": 0.14, "end": 0.12}
    with pytest.raises(ValueError, match="residual_income.roe takes a number or a list"):
        vc.config_from_dict(insurer)


def test_target_years_grows_the_scenarios_at_the_cost_of_equity():
    raw = copy.deepcopy(_raw())
    today = vc.run(vc.config_from_dict(raw))
    raw["market"]["target_years"] = 1.0
    config = vc.config_from_dict(raw)
    dated = vc.run(config)
    roll = 1 + config.cost_of_equity()
    assert vc.target_roll(config) == pytest.approx(roll)
    assert dated.target.target == pytest.approx(today.target.target * roll)
    for (name, value), (_, base) in zip(
        dated.scenarios.select("scenario", "value").rows(),
        today.scenarios.select("scenario", "value").rows(),
        strict=True,
    ):
        assert value == pytest.approx(base * roll), name
    # The FCFF rows stay values today; only the scenario target is dated.
    assert dated.fcff.per_share_gordon == pytest.approx(today.fcff.per_share_gordon)
    assert vc.target_roll(vc.config_from_dict(_raw())) == 1.0


@pytest.mark.parametrize("years", [-0.5, 6.0])
def test_target_years_must_be_between_zero_and_five(years):
    raw = copy.deepcopy(_raw())
    raw["market"]["target_years"] = years
    with pytest.raises(ValueError, match="target_years"):
        vc.config_from_dict(raw)
