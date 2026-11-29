"""Tests for the project path helpers: the project root, MW_HOME and the ``.env`` lookups."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from markets_workbench import databento_prices as dbp
from markets_workbench import utils

ROOT = Path(__file__).resolve().parents[1]
#: A variable no real setup defines, so a test can own it.
NAME = "MW_TEST_UTILS_TOKEN"


def _project(folder: Path, marker: str = "pyproject.toml") -> Path:
    """A folder that holds ``marker``, with a nested source folder and file."""
    (folder / "src" / "pkg").mkdir(parents=True)
    (folder / "src" / "pkg" / "mod.py").write_text("", encoding="utf-8")
    if marker == ".git":
        (folder / ".git").mkdir()
    else:
        (folder / marker).write_text("", encoding="utf-8")
    return folder


@pytest.fixture
def owned(monkeypatch: pytest.MonkeyPatch) -> str:
    """``NAME`` unset for the test and removed again afterwards, even when ``.env`` set it."""
    monkeypatch.setenv(NAME, "placeholder")  # records that the variable was absent
    monkeypatch.delenv(NAME)
    return NAME


def test_start_finds_the_nearest_folder_with_a_marker(tmp_path):
    outer = _project(tmp_path / "outer")
    inner = _project(outer / "inner")
    assert utils.get_project_root(inner / "src" / "pkg") == inner.resolve()
    assert utils.get_project_root(outer / "src") == outer.resolve()


def test_start_may_be_a_file(tmp_path):
    project = _project(tmp_path / "project")
    assert utils.get_project_root(project / "src" / "pkg" / "mod.py") == project.resolve()


def test_a_git_folder_marks_a_project_too(tmp_path):
    project = _project(tmp_path / "clone", marker=".git")
    assert utils.get_project_root(project / "src") == project.resolve()


def test_start_without_a_marker_above_it_raises(tmp_path):
    if any((p / m).exists() for p in (tmp_path, *tmp_path.parents) for m in utils._MARKERS):
        pytest.skip("a folder above the temporary directory holds a project marker")
    with pytest.raises(FileNotFoundError, match="Project root not found"):
        utils.get_project_root(tmp_path / "nowhere")


def test_mw_home_moves_the_root(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv(utils.HOME_ENV, str(home))
    assert utils.get_project_root() == home.resolve()


def test_mw_home_expands_the_user_folder(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv(utils.HOME_ENV, "~/workbench")
    assert utils.get_project_root() == (tmp_path / "workbench").resolve()


def test_start_beats_mw_home(tmp_path, monkeypatch):
    project = _project(tmp_path / "project")
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path / "home"))
    assert utils.get_project_root(project) == project.resolve()


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_mw_home_falls_back_to_this_checkout(monkeypatch, value):
    monkeypatch.setenv(utils.HOME_ENV, value)
    assert utils.get_project_root() == ROOT


def test_get_env_prefers_the_environment_over_dotenv(tmp_path, monkeypatch, owned):
    (tmp_path / ".env").write_text(f"{owned}=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path))
    monkeypatch.setenv(owned, "from-shell")
    assert utils.get_env(owned) == "from-shell"


def test_get_env_reads_dotenv_in_the_project_root(tmp_path, monkeypatch, owned):
    (tmp_path / ".env").write_text(f"{owned}=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path))
    assert utils.get_env(owned) == "from-dotenv"


def test_get_env_is_none_when_set_nowhere(tmp_path, monkeypatch, owned):
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path))  # no .env here
    assert utils.get_env(owned) is None


def test_get_env_is_none_when_dotenv_cannot_load(tmp_path, monkeypatch, owned):
    import dotenv

    def broken(*args, **kwargs):
        raise OSError("unreadable .env")

    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path))
    monkeypatch.setattr(dotenv, "load_dotenv", broken)
    assert utils.get_env(owned) is None


def test_mw_home_in_dotenv_is_ignored(tmp_path, monkeypatch, owned, caplog):
    """MW_HOME chooses which .env is read, so a line in .env must not move the root."""
    project = _project(tmp_path / "project")
    elsewhere = tmp_path / "elsewhere"
    (project / ".env").write_text(
        f"{utils.HOME_ENV}={elsewhere}\n{owned}=from-dotenv\n", encoding="utf-8"
    )
    monkeypatch.setenv(utils.HOME_ENV, "placeholder")  # records that the variable was absent
    monkeypatch.delenv(utils.HOME_ENV)
    monkeypatch.setattr(utils, "_search", lambda start: project)  # this checkout is `project`
    monkeypatch.setattr(utils, "_home_in_dotenv_warned", False)
    with caplog.at_level(logging.WARNING, logger=utils.__name__):
        assert utils.get_env(owned) == "from-dotenv"
        assert utils.get_env(owned) == "from-dotenv"
    assert utils.HOME_ENV not in os.environ
    assert utils.get_project_root() == project
    assert caplog.text.count(f"{utils.HOME_ENV} in .env is ignored") == 1


def test_mw_home_from_the_shell_still_moves_the_root_with_a_dotenv(tmp_path, monkeypatch, owned):
    home = _project(tmp_path / "home")
    (home / ".env").write_text(f"{owned}=from-dotenv\n", encoding="utf-8")
    monkeypatch.setenv(utils.HOME_ENV, str(home))
    assert utils.get_env(owned) == "from-dotenv"
    assert os.environ[utils.HOME_ENV] == str(home)
    assert utils.get_project_root() == home.resolve()


def test_databento_ledger_lives_in_the_project_roots_data_folder(tmp_path, monkeypatch):
    monkeypatch.setenv(utils.HOME_ENV, str(tmp_path))
    ledger = tmp_path.resolve() / ".data" / "databento_spend.json"
    assert dbp._ledger_path() == ledger
    # A purchase is counted against the daily cap of the clone that made it.
    dbp._record_spend(0.04)
    assert ledger.is_file()
    assert dbp._spent_today() == pytest.approx(0.04)
