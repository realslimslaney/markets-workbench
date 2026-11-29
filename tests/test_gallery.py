"""The gallery builds every figure offline, from demo data only."""

from __future__ import annotations

import importlib.util
import socket
import sys
from pathlib import Path

import pytest

from markets_workbench import gallery

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("the gallery must not touch the network")

    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.mark.parametrize("slug", list(gallery.SECTIONS))
def test_each_section_builds_offline(no_network, slug):
    heading, build = gallery.SECTIONS[slug]
    figures = build()
    assert figures, heading
    for title, figure in figures:
        assert title and figure.data, f"{slug}: {title} has no traces"


def test_build_script_writes_one_file_per_section(no_network, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "build_gallery", ROOT / "scripts" / "build_gallery.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["build_gallery"] = module
    spec.loader.exec_module(module)
    assert module.main(tmp_path) == 0
    written = sorted(p.stem for p in tmp_path.glob("*.md"))
    assert written == sorted(gallery.SECTIONS)
    text = (tmp_path / "options.md").read_text(encoding="utf-8")
    assert "```{=html}" in text and "plotly" in text
