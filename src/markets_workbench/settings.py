"""Where your files live and whether the workbench runs on demo data.

Your valuation files, bond files and option watch list live in the *workspace* folder:
``workspace/`` in the project root by default (gitignored), or the folder in
``MW_WORKSPACE``. ``MW_DEMO=1`` (``just demo``) points the workspace at a copy of the
bundled examples under ``.data/demo/`` and makes every data source synthetic, so each page
runs with no keys and no network.
"""

from __future__ import annotations

from pathlib import Path

from markets_workbench import utils

WORKSPACE_ENV = "MW_WORKSPACE"
DEMO_ENV = "MW_DEMO"


def demo_enabled() -> bool:
    """True when ``MW_DEMO`` is ``1``, ``true`` or ``yes`` (any case)."""
    return (utils.get_env(DEMO_ENV) or "").strip().lower() in {"1", "true", "yes"}


def workspace_dir() -> Path:
    """The folder that holds your files: ``MW_WORKSPACE``, else ``<project root>/workspace``.

    ``MW_WORKSPACE`` may come from the environment or ``.env``; a relative path is read from
    the project root, not the working directory.
    """
    configured = (utils.get_env(WORKSPACE_ENV) or "").strip()
    if not configured:
        return utils.get_project_root() / "workspace"
    path = Path(configured).expanduser()
    return (path if path.is_absolute() else utils.get_project_root() / path).resolve()


def data_dir() -> Path:
    """The cache folder, ``<project root>/.data`` (gitignored)."""
    return utils.get_project_root() / ".data"
