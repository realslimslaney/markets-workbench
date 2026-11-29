"""The ``bond`` command on temporary bond files: no network, no paid data.

``markets_workbench.cli.main(["bond", NAME, ...])`` reads ``<workspace>/bonds/NAME.toml``
(the workspace is ``MW_WORKSPACE``) and writes to ``.data/fixed_income/NAME/`` of the
project root (``MW_HOME`` here) unless ``--out`` names a folder.
"""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest

from markets_workbench import cli, demo, settings, utils
from markets_workbench.fixed_income import bond_config as bc
from markets_workbench.fixed_income import curve, reporting
from markets_workbench.fixed_income.synthetic import config, scores


@pytest.fixture
def bonds(tmp_path, monkeypatch):
    """A copy of the example workspace with FRED blocked; returns (bond folder, outputs)."""
    workspace = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), workspace)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(workspace))
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path / "home"))
    monkeypatch.delenv(settings.DEMO_ENV, raising=False)
    monkeypatch.setattr(curve, "fetch_treasury_curve", lambda *a, **k: pytest.fail("network"))
    monkeypatch.setattr(curve, "fetch_oas_history", lambda *a, **k: pytest.fail("network"))
    return workspace / "bonds", tmp_path / "home" / ".data" / "fixed_income"


def _seed(folder: Path, name: str = "ABC_2031", text: str | None = None) -> Path:
    """The synthetic bond's effective inputs, a file that runs offline on its own curve."""
    path = folder / f"{name}.toml"
    path.write_text(text or reporting.effective_inputs(bc.run(config())), encoding="utf-8")
    return path


def _without_curve(text: str) -> str:
    """The inputs with the [curve] table removed and its source notes kept."""
    return text[: text.index("[curve]")] + text[text.index("[horizon]") :]


def _screen(folder: Path, text: str | None = None) -> Path:
    """``screen.csv`` beside the bond folder: the synthetic issuer rows, or ``text``."""
    path = folder.parent / "screen.csv"
    if text is None:
        scores().write_csv(path)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_scaffold_and_standalone_cli(bonds, capsys):
    folder, data = bonds
    assert cli.main(["bond", "ABC_2031", "--scaffold", "--ticker", "XYZ"]) == 0
    path = folder / "ABC_2031.toml"
    assert path.exists()
    assert tomllib.loads(path.read_text())["bond"]["issuer_ticker"] == "XYZ"
    with pytest.raises(SystemExit, match="already exists"):
        cli.main(["bond", "ABC_2031", "--scaffold"])
    # The template leaves every observation for the owner to fill.
    with pytest.raises(SystemExit, match=r"\[bond\] missing coupon_rate"):
        cli.main(["bond", "ABC_2031", "--no-fred"])
    _seed(folder)
    capsys.readouterr()
    assert cli.main(["bond", "ABC_2031", "--no-fred"]) == 0
    assert (data / "ABC_2031" / "summary_2026-11-15.md").exists()
    printed = capsys.readouterr().out
    assert "Issuer comparisons unavailable" in printed
    assert f"Saved {data / 'ABC_2031' / 'measures_2026-11-15.csv'}" in printed


def test_overwrite_replaces_a_scaffold(bonds):
    folder, _ = bonds
    path = _seed(folder)
    assert cli.main(["bond", "ABC_2031", "--scaffold", "--overwrite"]) == 0
    raw = tomllib.loads(path.read_text())
    assert raw["bond"]["issuer_ticker"] == "" and "coupon_rate" not in raw["bond"]


def test_scaffold_seeds_the_issuer_from_the_screen(bonds):
    folder, _ = bonds
    _screen(folder)
    assert cli.main(["bond", "ABC_2031", "--scaffold", "--ticker", "abc"]) == 0
    bond = tomllib.loads((folder / "ABC_2031.toml").read_text())["bond"]
    assert (bond["issuer_ticker"], bond["issuer_name"]) == ("ABC", "ABC")


def test_the_example_bond_runs_on_its_own_curve(bonds, capsys):
    _, data = bonds
    assert cli.main(["bond", "acme_2031", "--no-fred"]) == 0
    printed = capsys.readouterr().out
    assert "Acme 5.25% senior notes due 2031 (fictional)" in printed
    assert (data / "acme_2031" / "summary_2026-11-18.md").exists()


def test_out_and_a_path_argument(bonds, tmp_path):
    folder, data = bonds
    path = _seed(folder)
    out = tmp_path / "elsewhere"
    assert cli.main(["bond", str(path), "--no-fred", "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} >= {
        "measures_2026-11-15.csv",
        "summary_2026-11-15.md",
        "inputs_2026-11-15.toml",
    }
    assert not data.exists()


def test_a_missing_bond_file_is_reported(bonds):
    with pytest.raises(SystemExit, match="Cannot load bond file"):
        cli.main(["bond", "no_such_bond", "--no-fred"])


def test_cli_missing_curve_keeps_earlier_tables(bonds):
    folder, data = bonds
    path = _seed(folder)
    assert cli.main(["bond", str(path), "--no-fred"]) == 0
    assert (data / "ABC_2031" / "measures_2026-11-15.csv").exists()
    path.write_text(_without_curve(path.read_text()), encoding="utf-8")
    with pytest.raises(SystemExit, match="No Treasury curve"):
        cli.main(["bond", str(path), "--no-fred"])
    assert (data / "ABC_2031" / "measures_2026-11-15.csv").exists()


def test_issuer_comparisons_come_from_the_workspace_screen(bonds, capsys):
    folder, data = bonds
    _seed(folder)
    _screen(folder)
    assert cli.main(["bond", "ABC_2031", "--no-fred"]) == 0
    assert "Issuer comparisons unavailable" not in capsys.readouterr().out
    assert (data / "ABC_2031" / "credit_2026-11-15.csv").exists()


@pytest.mark.parametrize("bad_screen", ["unreadable", "schema"])
def test_bad_optional_screen_allows_scaffold_and_standalone_cli(bonds, capsys, bad_screen):
    folder, data = bonds
    if bad_screen == "unreadable":
        _screen(folder, "ticker,sector\nABC,Technology,extra,fields\n")
    else:
        _screen(folder, "wrong_column\n1\n")
    assert cli.main(["bond", "plain_note", "--scaffold"]) == 0
    assert (folder / "plain_note.toml").exists()
    assert cli.main(["bond", "ABC_2031", "--scaffold", "--ticker", "ABC"]) == 0
    raw = tomllib.loads((folder / "ABC_2031.toml").read_text())
    assert raw["bond"]["issuer_ticker"] == "ABC"
    _seed(folder)
    assert cli.main(["bond", "ABC_2031", "--no-fred"]) == 0
    assert "Optional issuer data unavailable" in capsys.readouterr().out
    assert (data / "ABC_2031" / "measures_2026-11-15.csv").exists()


def test_cli_curve_date_validation_and_file_precedence(bonds, capsys):
    folder, _ = bonds
    text = reporting.effective_inputs(bc.run(config()))
    _seed(folder, text=text)
    assert cli.main(["bond", "ABC_2031", "--no-fred", "--curve-date", "2027-01-01"]) == 0
    assert "supplied file curve takes priority" in capsys.readouterr().out
    _seed(folder, text=_without_curve(text))
    with pytest.raises(SystemExit, match="curve-date must not be after settlement"):
        cli.main(["bond", "ABC_2031", "--curve-date", "2027-01-01"])


def test_demo_mode_supplies_the_curve_without_fred(bonds, monkeypatch, capsys):
    folder, data = bonds
    monkeypatch.setenv(settings.DEMO_ENV, "1")
    _seed(folder, text=_without_curve(reporting.effective_inputs(bc.run(config()))))
    assert cli.main(["bond", "ABC_2031"]) == 0
    assert f"Treasury curve: 2026-11-15 ({demo.SOURCE})" in capsys.readouterr().out
    inputs = tomllib.loads((data / "ABC_2031" / "inputs_2026-11-15.toml").read_text())
    assert inputs["curve"]["source"] == demo.SOURCE
