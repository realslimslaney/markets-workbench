"""Files the workbench Valuation page offers for download, built in memory.

Each :class:`Download` pairs a button label and a file-name suffix with a builder that
takes a valuation file, its run and the screen inputs and returns the file's bytes.
:data:`DOWNLOADS` lists them in button order. Only the Excel model is built today; another
format joins as one more entry with the same builder signature. The only I/O is a temporary folder the
builders write through.
"""

from __future__ import annotations

import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from markets_workbench.equity import excel_model
from markets_workbench.equity.valuation_config import ValuationConfig, ValuationRun

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


class Builder(Protocol):
    """Builds one download from a valuation file and its run; returns the file's bytes.

    Raises ValueError for a file it cannot build. The Valuation page caches that as a
    warning and retries any other error on the next rerun.
    """

    def __call__(
        self,
        config: ValuationConfig,
        result: ValuationRun,
        *,
        peers: pl.DataFrame | None,
        source_text: str | None,
        historical: Mapping[str, Any] | None = None,
    ) -> bytes: ...


@dataclass(frozen=True)
class Download:
    """One download: button label, file-name suffix (with extension), MIME type, builder."""

    label: str
    suffix: str
    mime: str
    build: Builder


def download_name(ticker: str, suffix: str) -> str:
    """``<TICKER><suffix>`` with the Windows-safe stem of :func:`excel_model.export_path`.

    ``download_name("brk.b", ".xlsx")`` is ``"BRK.B.xlsx"``; a reserved device name such
    as ``CON`` becomes ``CON_``.
    """
    return excel_model.export_path(Path(), ticker).stem + suffix


def workbook_bytes(
    config: ValuationConfig,
    result: ValuationRun,
    *,
    peers: pl.DataFrame | None,
    source_text: str | None,
    historical: Mapping[str, Any] | None = None,
) -> bytes:
    """The formula-driven Excel model of ``config`` and its run, as .xlsx bytes.

    Writes :func:`excel_model.build_valuation_workbook` into a temporary folder and
    returns the file's bytes; the folder is removed afterwards. Arguments are those of
    the builder. Raises what it raises (ValueError for a scenario that changes the
    horizon, a scenario named ``dcf`` or a formula over Excel's length limit).
    """
    with tempfile.TemporaryDirectory(prefix="workbench-download-") as folder:
        path = excel_model.build_valuation_workbook(
            config,
            result,
            peers=peers,
            path=Path(folder) / download_name(config.company.ticker, ".xlsx"),
            historical=historical,
            source_text=source_text,
        )
        return path.read_bytes()


#: The Excel model of the file's base run.
EXCEL = Download(label="Download Excel", suffix=".xlsx", mime=XLSX_MIME, build=workbook_bytes)
#: Every download the Valuation page offers, in button order.
DOWNLOADS: tuple[Download, ...] = (EXCEL,)
