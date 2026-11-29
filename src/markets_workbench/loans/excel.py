"""Excel export for the loan calculators.

Builds the whole workbook in memory with xlsxwriter. Every cell is a pasted value, not
a live formula; the only hyperlink in the file is the link back to the calculator page
on the Inputs sheet, and nothing in the workbook references an external resource.

Value "kinds" drive number formats: text, usd, pct, date, int, num, months.
"""

from __future__ import annotations

import io
from datetime import date, datetime

import xlsxwriter

FORMATS = {
    "usd": "$#,##0.00",
    "pct": "0.000%",
    "date": "yyyy-mm-dd",
    "int": "#,##0",
    "num": "#,##0.00",
    "months": '#,##0 "months"',
}


def build_workbook(
    tool_name: str,
    page_url: str,
    inputs: list[tuple[str, object, str]],
    summary: list[tuple[str, object, str]],
    columns: list[tuple[str, str, str]],
    rows: list[dict],
    notes: list[str],
) -> bytes:
    """Assemble the three-sheet workbook and return it as bytes.

    Args:
        tool_name: Calculator name shown on the Inputs sheet (e.g. "Mortgage").
        page_url: URL of the calculator page; the file's only hyperlink.
        inputs: (label, value, kind) triples of every user input, exactly as used.
        summary: (label, value, kind) triples of headline results.
        columns: (row key, header, kind) triples defining the Amortization sheet.
        rows: Schedule rows (dicts keyed by the ``columns`` keys).
        notes: Plain-English lines explaining how the computed fields relate.

    Returns:
        The .xlsx file contents.
    """
    buffer = io.BytesIO()
    workbook = xlsxwriter.Workbook(buffer, {"in_memory": True})
    workbook.set_properties(
        {
            "title": f"{tool_name} - Loan calculator",
            "comments": f"Generated locally in your browser by {page_url}",
        }
    )
    title_fmt = workbook.add_format({"bold": True, "font_size": 14})
    header_fmt = workbook.add_format({"bold": True, "bottom": 1})
    label_fmt = workbook.add_format({"bold": True})
    value_fmts = {kind: workbook.add_format({"num_format": fmt}) for kind, fmt in FORMATS.items()}
    value_fmts["text"] = workbook.add_format({})

    def write_value(sheet, row_idx: int, col_idx: int, value: object, kind: str) -> None:
        fmt = value_fmts.get(kind, value_fmts["text"])
        if value is None:
            sheet.write_blank(row_idx, col_idx, None, fmt)
        elif isinstance(value, (date, datetime)):
            sheet.write_datetime(row_idx, col_idx, value, value_fmts["date"])
        elif isinstance(value, bool):
            sheet.write_string(row_idx, col_idx, "yes" if value else "no", fmt)
        elif isinstance(value, (int, float)):
            sheet.write_number(row_idx, col_idx, value, fmt)
        else:
            sheet.write_string(row_idx, col_idx, str(value), fmt)

    inputs_sheet = workbook.add_worksheet("Inputs")
    inputs_sheet.set_column(0, 0, 46)
    inputs_sheet.set_column(1, 1, 20)
    inputs_sheet.write_string(0, 0, f"{tool_name} - Loan calculator export", title_fmt)
    inputs_sheet.write_string(
        1, 0, f"Generated {datetime.now():%Y-%m-%d %H:%M} locally in your browser at:"
    )
    inputs_sheet.write_url(2, 0, page_url, string=page_url)
    r = 4
    inputs_sheet.write_string(r, 0, "Inputs used for every number in this file", header_fmt)
    inputs_sheet.write_blank(r, 1, None, header_fmt)
    for label, value, kind in inputs:
        r += 1
        inputs_sheet.write_string(r, 0, label, label_fmt)
        write_value(inputs_sheet, r, 1, value, kind)
    r += 2
    inputs_sheet.write_string(r, 0, "How the fields relate", header_fmt)
    inputs_sheet.write_blank(r, 1, None, header_fmt)
    for note in notes:
        r += 1
        inputs_sheet.write_string(r, 0, note)

    summary_sheet = workbook.add_worksheet("Summary")
    summary_sheet.set_column(0, 0, 34)
    summary_sheet.set_column(1, 1, 20)
    summary_sheet.write_string(0, 0, "Summary", title_fmt)
    for i, (label, value, kind) in enumerate(summary, start=2):
        summary_sheet.write_string(i, 0, label, label_fmt)
        write_value(summary_sheet, i, 1, value, kind)

    schedule_sheet = workbook.add_worksheet("Amortization")
    for c, (_, header, kind) in enumerate(columns):
        schedule_sheet.set_column(c, c, max(len(header) + 2, 12 if kind == "date" else 14))
        schedule_sheet.write_string(0, c, header, header_fmt)
    for i, row in enumerate(rows, start=1):
        for c, (key, _, kind) in enumerate(columns):
            write_value(schedule_sheet, i, c, row.get(key), kind)
    schedule_sheet.freeze_panes(1, 0)

    workbook.close()
    return buffer.getvalue()
