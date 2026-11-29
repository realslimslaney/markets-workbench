"""Paths and settings shared by the package: the project root and ``.env`` lookups."""

from __future__ import annotations

import os
from pathlib import Path

#: Set to a folder to keep ``.data/`` and ``.env`` there instead of the project root.
HOME_ENV = "MW_HOME"
_MARKERS = ("pyproject.toml", ".git")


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
    Returns None when the variable is set nowhere.
    """
    value = os.environ.get(name)
    if value is None:
        try:
            from dotenv import load_dotenv

            load_dotenv(get_project_root() / ".env")
        except Exception:
            return None
        value = os.environ.get(name)
    return value
