"""Tests for the workbench download builders (markets_workbench.equity.downloads).

The synthetic valuation file of ``tests/test_equity_excel_model.py`` is run and built
in memory, then read back with openpyxl and compared cell by cell with the workbook
the CLI path writes to disk.
"""

from __future__ import annotations

import io
import tempfile
import tomllib
from pathlib import Path

import openpyxl
import pytest

from markets_workbench.equity import downloads
from markets_workbench.equity import excel_model as xm
from markets_workbench.equity import valuation_config as vc
from tests.test_equity_excel_model import _text
from tests.test_equity_valuation_config import ROW, _scores


@pytest.fixture
def temp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private temporary root, to check the builder leaves nothing behind."""
    root = tmp_path / "temp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def _run(text: str):
    config = vc.config_from_dict(tomllib.loads(text))
    peers = vc.peers_for(_scores(), config.company.ticker)
    return config, vc.run(config, peers), peers


def _values(source) -> dict[str, list[tuple]]:
    wb = openpyxl.load_workbook(source, data_only=True)
    return {ws.title: list(ws.iter_rows(values_only=True)) for ws in wb.worksheets}


def test_workbook_bytes_match_the_excel_export(tmp_path: Path, temp_root: Path) -> None:
    text = _text()
    config, result, peers = _run(text)
    data = downloads.workbook_bytes(config, result, peers=peers, source_text=text, historical=ROW)
    assert data[:2] == b"PK"  # an xlsx is a zip archive
    in_memory = openpyxl.load_workbook(io.BytesIO(data))
    assert in_memory.sheetnames == list(xm.SHEETS)
    assert xm.ASSUMPTIONS in in_memory.sheetnames
    assert "target_price" in in_memory.defined_names

    on_disk = xm.build_valuation_workbook(
        config, result, peers=peers, path=tmp_path / "ABC.xlsx", historical=ROW, source_text=text
    )
    assert _values(io.BytesIO(data)) == _values(on_disk)
    assert list(temp_root.iterdir()) == []


def test_workbook_bytes_raise_the_build_error_and_clean_up(temp_root: Path) -> None:
    raw = tomllib.loads(_text())
    raw["scenarios"] = {"Bull Case": {"probability": 1.0}}
    config = vc.config_from_dict(raw)
    with pytest.raises(ValueError, match="selector"):
        downloads.workbook_bytes(config, vc.run(config), peers=None, source_text=None)
    assert list(temp_root.iterdir()) == []


@pytest.mark.parametrize("ticker", ["abc", "BRK.B", "a/b", "con", "nul. "])
def test_download_name_uses_the_export_naming(ticker: str) -> None:
    assert downloads.download_name(ticker, ".xlsx") == xm.export_path(Path(), ticker).name


def test_download_name_takes_any_suffix() -> None:
    assert downloads.download_name("abc", ".pptx") == "ABC.pptx"
    assert downloads.download_name("abc", "_onepager.pdf") == "ABC_onepager.pdf"
    assert downloads.download_name("con", ".pptx") == "CON_.pptx"


def test_registry_lists_the_excel_model() -> None:
    assert downloads.DOWNLOADS[0] is downloads.EXCEL
    assert downloads.EXCEL.label == "Download Excel"
    assert downloads.EXCEL.suffix == ".xlsx"
    assert downloads.EXCEL.mime == downloads.XLSX_MIME
    assert downloads.EXCEL.build is downloads.workbook_bytes
    suffixes = [d.suffix for d in downloads.DOWNLOADS]
    assert len(set(suffixes)) == len(suffixes)
