"""The command line: every subcommand on the bundled examples, offline."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from markets_workbench import cli, demo, settings

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """A copy of the example workspace, with demo mode on so nothing reaches the network."""
    target = tmp_path / "workspace"
    shutil.copytree(demo.examples_dir(), target)
    monkeypatch.setenv(settings.WORKSPACE_ENV, str(target))
    monkeypatch.setenv(settings.DEMO_ENV, "1")
    return target


def test_module_entrypoint_prints_help():
    result = subprocess.run(
        [sys.executable, "-m", "markets_workbench"], capture_output=True, text=True, check=True
    )
    assert "markets-workbench" in result.stdout
    commands = ("app", "demo", "doctor", "add", "valuation", "implied", "segments", "bond")
    for command in (*commands, "schwab-login"):
        assert command in result.stdout
    assert not result.stderr


def test_version_flag(capsys):
    try:
        cli.main(["--version"])
    except SystemExit as stop:
        assert stop.code == 0
    assert capsys.readouterr().out.strip() == cli.package_version()


def test_add_saves_the_company_row_and_seeds_a_valuation_file(workspace, capsys):
    """Demo mode: the fictional company comes from the bundled facts, with no network."""
    assert cli.main(["add", "bltz"]) == 0
    printed = capsys.readouterr().out
    assert "Added Bolt Motion Systems Inc. (BLTZ)" in printed and "(source: demo)" in printed
    assert (workspace / "screen.csv").is_file()
    seeded = workspace / "valuation" / "BLTZ.toml"
    assert seeded.is_file() and "just valuation BLTZ" in printed
    # the seeded file runs as written
    assert cli.main(["valuation", "BLTZ", "--out", str(workspace / "out")]) == 0
    assert "Bolt Motion Systems Inc. (BLTZ)" in capsys.readouterr().out


def test_add_never_replaces_a_valuation_file_unless_asked(workspace, capsys):
    kept = (workspace / "valuation" / "ACME.toml").read_bytes()
    assert cli.main(["add", "ACME"]) == 0
    assert "already exists and was left unchanged" in capsys.readouterr().out
    assert (workspace / "valuation" / "ACME.toml").read_bytes() == kept
    assert cli.main(["add", "ACME", "--overwrite"]) == 0
    assert (workspace / "valuation" / "ACME.toml").read_bytes() != kept


def test_add_no_file_saves_only_the_row(workspace, capsys):
    assert cli.main(["add", "CORA", "--no-file"]) == 0
    assert "Wrote" not in capsys.readouterr().out
    assert not (workspace / "valuation" / "CORA.toml").exists()


def test_add_explains_a_ticker_it_cannot_find(workspace):
    with pytest.raises(SystemExit, match="SEC EDGAR lists no company with ticker ZZZZ"):
        cli.main(["add", "ZZZZ"])
    with pytest.raises(SystemExit, match="is not a ticker"):
        cli.main(["add", "not a ticker!"])


def test_valuation_scaffold_seeds_from_the_saved_row_without_fetching(workspace, capsys):
    with pytest.raises(SystemExit, match="Add the company first: just add CORA"):
        cli.main(["valuation", "cora", "--scaffold"])
    assert cli.main(["add", "CORA", "--no-file"]) == 0
    with pytest.raises(SystemExit, match="BLTZ is not in"):
        cli.main(["valuation", "BLTZ", "--scaffold"])
    capsys.readouterr()
    assert cli.main(["valuation", "cora", "--scaffold"]) == 0
    seeded = workspace / "valuation" / "CORA.toml"
    assert seeded.is_file() and "just valuation CORA" in capsys.readouterr().out
    first = seeded.read_bytes()
    with pytest.raises(SystemExit, match="already exists; use --overwrite"):
        cli.main(["valuation", "CORA", "--scaffold"])
    assert cli.main(["valuation", "CORA", "--scaffold", "--overwrite"]) == 0
    assert seeded.read_bytes() == first  # the same row seeds the same file


def test_valuation_runs_the_example_and_saves_tables(workspace, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["valuation", "acme", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "Acme Industrial Corp. (ACME) at $48.20" in printed
    assert "fcff_gordon" in printed
    assert {p.name.split("_")[0] for p in out.glob("*.csv")} >= {"projection", "summary"}


def test_valuation_accepts_a_path(workspace, tmp_path, capsys):
    path = workspace / "valuation" / "ACME.toml"
    assert cli.main(["valuation", str(path), "--out", str(tmp_path / "out")]) == 0
    assert "ACME" in capsys.readouterr().out


def test_valuation_reports_a_missing_file(workspace):
    with pytest.raises(SystemExit, match="No file at ZZZZ"):
        cli.main(["valuation", "ZZZZ"])


def test_valuation_reports_a_bad_file(workspace, tmp_path):
    bad = workspace / "valuation" / "BAD.toml"
    bad.write_text('[company]\nticker = "BAD"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="BAD.toml"):
        cli.main(["valuation", "BAD", "--out", str(tmp_path / "out")])


def test_implied_prints_the_growth_the_price_implies(workspace, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["implied", "acme", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "11.6% growth for 5 years" in printed
    assert any(p.suffix == ".html" for p in out.iterdir())


def test_implied_price_override_changes_the_answer(workspace, tmp_path, capsys):
    assert cli.main(["implied", "acme", "--price", "30", "--out", str(tmp_path / "o")]) == 0
    printed = capsys.readouterr().out
    # 410 million shares at $30 is $12.3 billion, which needs only 1.1% growth
    assert "Price at $30.00 $12.3B: 1.1% growth" in printed and "11.6% growth" not in printed


@pytest.mark.parametrize(
    "text",
    [
        '[company]\nticker = "BAD"\n',  # no [base] table
        '[company]\nticker = "BAD"\nname = "Bad"\n[base]\nrevenue = -1.0\n',  # invalid input
        "[company\n",  # not TOML
    ],
    ids=["missing-table", "invalid-input", "not-toml"],
)
def test_implied_reports_a_bad_file_without_a_traceback(workspace, text):
    path = workspace / "implied" / "bad.toml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit) as stop:
        cli.main(["implied", "bad"])
    assert "bad.toml" in str(stop.value.code)


def test_a_bug_inside_the_implied_run_is_not_blamed_on_the_file(workspace, monkeypatch):
    """Only the loader's errors describe the file; a KeyError from the model is a bug and
    keeps its traceback."""
    from markets_workbench.equity import implied_report

    def broken(config):
        raise KeyError("an internal column")

    monkeypatch.setattr(implied_report, "run", broken)
    with pytest.raises(KeyError, match="an internal column"):
        cli.main(["implied", "acme"])


def test_segments_values_the_example(workspace, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["segments", "acme", "--out", str(out)]) == 0
    assert "Value per share $44.14" in capsys.readouterr().out
    assert any(out.iterdir())


def test_doctor_never_prints_a_secret(monkeypatch, capsys):
    secret = "db-" + "NOTAREALKEY" * 2  # built at run time: no key-shaped literal
    monkeypatch.setenv("DATABENTO_API_KEY", secret)
    monkeypatch.setenv("FRED_API_KEY", "abcdef" + "0" * 26)
    assert cli.main(["doctor"]) == 0
    printed = capsys.readouterr().out
    assert secret not in printed and secret[:6] not in printed and secret[-4:] not in printed
    assert "abcdef" not in printed and "DATABENTO_API_KEY" in printed


def test_demo_prepares_a_workspace_copy_before_starting(monkeypatch, tmp_path):
    started = {}

    def fake_app(args):
        started["workspace"] = settings.workspace_dir()
        started["demo"] = settings.demo_enabled()
        return 0

    monkeypatch.setattr(cli, "cmd_app", fake_app)
    monkeypatch.setattr(settings, "data_dir", lambda: tmp_path / ".data")
    # setenv (not delenv) so teardown restores what cmd_demo writes to os.environ
    monkeypatch.setenv(settings.WORKSPACE_ENV, "")
    monkeypatch.setenv(settings.DEMO_ENV, "0")
    monkeypatch.setenv("MW_OPTIONS_SNAPSHOT_DIR", "")
    assert cli.main(["demo", "--headless"]) == 0
    assert started["demo"] is True
    assert started["workspace"] == (tmp_path / ".data" / "demo" / "workspace").resolve()
    assert (started["workspace"] / "valuation" / "ACME.toml").is_file()


def test_app_launches_streamlit_with_the_workbench(monkeypatch):
    calls = []
    monkeypatch.setattr(cli.subprocess, "call", lambda command, env: calls.append(command) or 0)
    assert cli.main(["app", "--headless"]) == 0
    command = calls[0]
    assert command[1:4] == ["-m", "streamlit", "run"]
    assert Path(command[4]) == ROOT / "apps" / "workbench" / "app.py"
    assert command[-2:] == ["--server.headless", "true"]
    # local only by default: never served to the network unless asked
    assert command[5:7] == ["--server.address", "localhost"]
    assert cli.main(["app", "--address", "0.0.0.0"]) == 0
    assert calls[1][5:7] == ["--server.address", "0.0.0.0"]


def test_schwab_login_explains_missing_keys_without_a_browser(monkeypatch):
    from markets_workbench.options import schwab

    def refuse(path=None):
        raise schwab.SchwabAuthNeeded("SCHWAB_APP_KEY and SCHWAB_APP_SECRET are not set.")

    monkeypatch.setattr(schwab, "login", refuse)
    with pytest.raises(SystemExit, match="SCHWAB_APP_KEY and SCHWAB_APP_SECRET are not set"):
        cli.main(["schwab-login"])


def test_schwab_login_reports_the_saved_token(monkeypatch, tmp_path, capsys):
    from markets_workbench.options import schwab

    monkeypatch.setattr(schwab, "login", lambda path=None: tmp_path / "token.json")
    assert cli.main(["schwab-login"]) == 0
    assert "token.json" in capsys.readouterr().out
