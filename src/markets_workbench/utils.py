"""Paths and settings shared by the package: the project root and ``.env`` lookups."""

from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)

#: Set to a folder to keep ``.data/`` and ``.env`` there instead of the project root. Only
#: the shell can set it: :func:`get_env` drops it from ``.env``.
HOME_ENV = "MW_HOME"
_MARKERS = ("pyproject.toml", ".git")
_home_in_dotenv_warned = False


def _search(start: Path) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if any((parent / marker).exists() for marker in _MARKERS):
            return parent
    return None


def get_project_root(start: str | Path | None = None) -> Path:
    """The folder that holds ``.data/`` (the caches) and ``.env`` (your keys).

    In order: ``start`` searched upward for ``pyproject.toml`` or ``.git``; the
    ``MW_HOME`` environment variable; this file's checkout (a clone run with ``uv run``);
    the current directory searched upward; and finally the current directory itself, so an
    installed copy still has somewhere to cache.
    """
    if start is not None:
        found = _search(Path(start))
        if found is None:
            raise FileNotFoundError(f"Project root not found from start={start}")
        return found
    home = os.environ.get(HOME_ENV, "").strip()
    if home:
        return Path(home).expanduser().resolve()
    return _search(Path(__file__)) or _search(Path.cwd()) or Path.cwd().resolve()


def get_env(name: str) -> str | None:
    """An environment variable, loading the project's ``.env`` the first time one is unset.

    Values already in the environment (a CI secret, a shell export) win over ``.env``.
    ``MW_HOME`` is never taken from ``.env``: it chooses which ``.env`` is read, so a line
    there would move the project root partway through a run. It is dropped, with a warning.
    Returns None when the variable is set nowhere.
    """
    value = os.environ.get(name)
    if value is None:
        home_in_shell = HOME_ENV in os.environ
        try:
            from dotenv import load_dotenv

            load_dotenv(get_project_root() / ".env")
        except Exception:
            return None
        if not home_in_shell and os.environ.pop(HOME_ENV, None) is not None:
            _warn_home_in_dotenv()
        value = os.environ.get(name)
    return value


def _warn_home_in_dotenv() -> None:
    """Say once per process that ``.env`` tried to set ``MW_HOME``."""
    global _home_in_dotenv_warned
    if not _home_in_dotenv_warned:
        _home_in_dotenv_warned = True
        log.warning(
            "%s in .env is ignored: it chooses which .env is read, so set it in your shell",
            HOME_ENV,
        )
