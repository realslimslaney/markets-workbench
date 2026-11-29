"""Tests for the valuation data refresh status (no network, no purchases)."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from markets_workbench.equity import refresh

ROOT = Path(__file__).resolve().parents[1]

VALUATION_TOML = """
# Checked against the 10-Q for the quarter ended 2026-06-30 (filed 2026-07-30).
[company]
ticker = "abc"

[market]
price = 50.0
price_date = "2026-10-30"
"""


def _content(tmp_path: Path) -> Path:
    for folder in ("valuation", "implied", "research", "segments"):
        (tmp_path / folder).mkdir(parents=True)
    (tmp_path / "valuation" / "ABC.toml").write_text(VALUATION_TOML, encoding="utf-8")
    (tmp_path / "implied" / "abc.toml").write_text(
        '[company]\nticker = "ABC"\n\n[market]\nprice = 52.5\nprice_date = 2026-11-13\n',
        encoding="utf-8",
    )
    (tmp_path / "implied" / "xyz.toml").write_text(
        '[company]\nticker = "XYZ"\n\n[market]\n"IPO range low" = 1e9\n', encoding="utf-8"
    )
    (tmp_path / "segments" / "abc_published.toml").write_text(
        '[company]\nticker = "ABC"\n', encoding="utf-8"
    )
    (tmp_path / "research" / "ABC_sources.csv").write_text(
        "id,date,note\nS01,2026-11-05,10-Q for the third quarter\n", encoding="utf-8"
    )
    return tmp_path


def _closes() -> pl.DataFrame:
    return pl.DataFrame(
        {"ticker": ["ABC"], "date": [date(2026, 11, 13)], "close": [52.5], "adv_usd": [1e8]}
    )


# ------------------------------------------------------------------ reading the files


def test_equity_files_reads_valuation_and_implied_and_skips_segments(tmp_path):
    files = refresh.valuation_files(_content(tmp_path))
    assert [f.label for f in files] == ["valuation/ABC.toml", "implied/abc.toml", "implied/xyz.toml"]
    assert [f.kind for f in files] == [refresh.VALUATION, refresh.IMPLIED, refresh.IMPLIED]


def test_read_valuation_file_takes_ticker_price_and_date(tmp_path):
    first, second, third = refresh.valuation_files(_content(tmp_path))
    assert (first.ticker, first.price, first.price_date) == ("ABC", 50.0, date(2026, 10, 30))
    # A TOML date value reads the same as a quoted one.
    assert second.price_date == date(2026, 11, 13)
    # No price in the file: both fields are None, and the ticker still reads.
    assert (third.ticker, third.price, third.price_date) == ("XYZ", None, None)


def test_read_valuation_file_appends_the_research_sources(tmp_path):
    first, _, third = refresh.valuation_files(_content(tmp_path))
    assert "S01,2026-11-05" in first.text
    assert "S01" not in third.text


def test_read_valuation_file_falls_back_to_the_file_name_for_the_ticker(tmp_path):
    path = tmp_path / "abc.toml"
    path.write_text("[market]\nprice = 16.71\nprice_date = 'not a date'\n", encoding="utf-8")
    item = refresh.read_valuation_file(path, refresh.VALUATION)
    assert (item.ticker, item.price, item.price_date) == ("ABC", 16.71, None)


# ------------------------------------------------------------------ the price window


@pytest.mark.parametrize(
    ("cache_end", "expected"),
    [
        (date(2026, 11, 6), (date(2026, 11, 7), date(2026, 11, 13))),
        (date(2026, 11, 13), None),
        (date(2026, 11, 14), None),
        (None, None),
    ],
)
def test_window_to_buy(cache_end, expected):
    assert refresh.window_to_buy(cache_end, date(2026, 11, 13)) == expected


# ------------------------------------------------------------------ the latest report


def _filings(rows: list[tuple[str, date | None]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"form": [r[0] for r in rows], "filed": [r[1] for r in rows]},
        schema={"form": pl.Utf8, "filed": pl.Date},
    )


def test_latest_report_is_the_newest_periodic_report():
    filings = _filings(
        [
            ("8-K", date(2026, 11, 12)),
            ("10-Q", date(2026, 7, 30)),
            ("10-Q", date(2026, 11, 5)),
            ("10-K", date(2026, 2, 26)),
        ]
    )
    assert refresh.latest_report(filings) == ("10-Q", date(2026, 11, 5))


def test_latest_report_counts_amendments_and_a_registration_statement():
    filings = _filings([("S-1", date(2026, 9, 1)), ("S-1/A", date(2026, 11, 10))])
    assert refresh.latest_report(filings) == ("S-1/A", date(2026, 11, 10))


def test_latest_report_is_none_without_a_report():
    assert refresh.latest_report(_filings([])) is None
    assert refresh.latest_report(_filings([("8-K", date(2026, 11, 12)), ("10-Q", None)])) is None


def test_report_cited_looks_for_the_iso_filing_date():
    text = "10-Q for the quarter ended 2026-06-30 (filed 2026-07-30)"
    assert refresh.report_cited(text, date(2026, 7, 30))
    assert not refresh.report_cited(text, date(2026, 11, 5))


# ------------------------------------------------------------------ the status table


def test_file_status_flags_a_price_behind_the_screen(tmp_path):
    files = refresh.valuation_files(_content(tmp_path))
    status = refresh.file_status(files, _closes())
    assert status.schema == refresh.SCHEMA
    first, second, third = status.iter_rows(named=True)
    assert first["reprice"] is True
    assert first["days_behind"] == 14
    assert (first["screen_close"], first["screen_date"]) == (52.5, date(2026, 11, 13))
    # Priced at the screen's session: nothing to do.
    assert (second["reprice"], second["days_behind"]) == (False, 0)
    # The screen has no close for the ticker: null, not a flag.
    assert third["reprice"] is None
    assert third["screen_close"] is None


def test_file_status_flags_an_undated_price_when_the_screen_has_a_close(tmp_path):
    path = tmp_path / "ABC.toml"
    path.write_text('[company]\nticker = "ABC"\n\n[market]\nprice = 50.0\n', encoding="utf-8")
    status = refresh.file_status([refresh.read_valuation_file(path, refresh.VALUATION)], _closes())
    assert status["reprice"].to_list() == [True]
    assert status["days_behind"].to_list() == [None]


def test_file_status_marks_whether_the_latest_report_is_cited(tmp_path):
    files = refresh.valuation_files(_content(tmp_path))
    reports = {"ABC": ("10-Q", date(2026, 11, 5)), "XYZ": None}
    status = refresh.file_status(files, _closes(), reports)
    first, second, third = status.iter_rows(named=True)
    # The valuation file cites only the July filing, but its sources CSV dates the November one.
    assert (first["report"], first["report_filed"]) == ("10-Q", date(2026, 11, 5))
    assert first["report_cited"] is True
    # The reverse-DCF file has no sources text of its own beyond the shared CSV.
    assert second["report_cited"] is True
    assert (third["report"], third["report_filed"], third["report_cited"]) == (None, None, None)


def test_file_status_reports_an_uncited_filing(tmp_path):
    content = _content(tmp_path)
    (content / "research" / "ABC_sources.csv").unlink()
    files = refresh.valuation_files(content)
    status = refresh.file_status(files, _closes(), {"ABC": ("10-Q", date(2026, 11, 5))})
    assert status["report_cited"].to_list() == [False, False, None]


def test_file_status_with_an_empty_snapshot(tmp_path):
    files = refresh.valuation_files(_content(tmp_path))
    status = refresh.file_status(files, pl.DataFrame())
    assert status["reprice"].to_list() == [None, None, None]
    assert status.height == 3


def test_lines_word_each_file_that_needs_a_look(tmp_path):
    content = _content(tmp_path)
    (content / "research" / "ABC_sources.csv").unlink()
    files = refresh.valuation_files(content)
    status = refresh.file_status(files, _closes(), {"ABC": ("10-Q", date(2026, 11, 5))})
    out = refresh.lines(status)
    assert out[0] == (
        "valuation/ABC.toml: priced at 50.00 on 2026-10-30; the screen closes at 52.50 on 2026-11-13."
    )
    assert "valuation/ABC.toml: does not cite the 10-Q filed 2026-11-05" in out[1]
    assert sum("implied/abc.toml" in line for line in out) == 1
    assert not any("xyz" in line for line in out)


def test_lines_are_empty_when_nothing_is_stale(tmp_path):
    path = tmp_path / "ABC.toml"
    path.write_text(
        '# 10-Q filed 2026-11-05\n[company]\nticker = "ABC"\n\n[market]\nprice = 52.5\n'
        'price_date = "2026-11-13"\n',
        encoding="utf-8",
    )
    files = [refresh.read_valuation_file(path, refresh.VALUATION)]
    status = refresh.file_status(files, _closes(), {"ABC": ("10-Q", date(2026, 11, 5))})
    assert refresh.lines(status) == []


def _one_file(tmp_path: Path, market: str) -> list[refresh.ValuationFile]:
    path = tmp_path / "valuation" / "ABC.toml"
    path.parent.mkdir()
    path.write_text(f'[company]\nticker = "ABC"\n\n[market]\n{market}', encoding="utf-8")
    return [refresh.read_valuation_file(path, refresh.VALUATION)]


@pytest.mark.parametrize(
    ("market", "worded"),
    [
        # A price date and no price: the case that raised TypeError on the number format.
        ('price_date = "2026-10-30"\n', "has no price (price_date 2026-10-30)"),
        ('price = "n/a"\nprice_date = "2026-10-30"\n', "has no price (price_date 2026-10-30)"),
        ("price = 50.0\n", "priced at 50.00 with no price_date"),
        ("", "has no price"),
    ],
)
def test_lines_word_a_file_that_lacks_its_price_or_its_date(tmp_path, market, worded):
    status = refresh.file_status(_one_file(tmp_path, market), _closes())
    assert status["reprice"].to_list() == [True]
    assert refresh.lines(status) == [
        f"valuation/ABC.toml: {worded}; the screen closes at 52.50 on 2026-11-13."
    ]


# ------------------------------------------------------------------ the closing lines

ALL_CLEAR = "Every valuation file is priced at the screen's session and cites its latest report."
CURRENT = 'price = 52.5\nprice_date = "2026-11-13"\n# 10-Q filed 2026-11-05\n'
REPORT = {"ABC": ("10-Q", date(2026, 11, 5))}


def test_summary_is_the_all_clear_only_when_every_file_was_compared_and_none_is_stale(tmp_path):
    status = refresh.file_status(_one_file(tmp_path, CURRENT), _closes(), REPORT)
    assert refresh.summary(status) == [ALL_CLEAR]


def test_summary_counts_stale_files_on_each_check(tmp_path):
    content = _content(tmp_path)
    (content / "research" / "ABC_sources.csv").unlink()
    (content / "implied" / "xyz.toml").unlink()
    status = refresh.file_status(refresh.valuation_files(content), _closes(), REPORT)
    assert refresh.summary(status) == [
        "Price: 1 at the screen's session, 1 to re-price, 0 not compared.",
        "Latest report: 0 cited, 2 not cited, 0 not compared.",
    ]


def test_summary_does_not_pass_the_report_check_when_the_lookup_was_skipped(tmp_path):
    # --no-filings: every report column is null, which the all clear once took for a pass.
    status = refresh.file_status(_one_file(tmp_path, CURRENT), _closes())
    assert refresh.lines(status) == []
    assert refresh.summary(status, reports_checked=False) == [
        "Price: 1 at the screen's session, 0 to re-price, 0 not compared.",
        "Latest report: not checked for any file (the filing lookup was skipped).",
    ]


def test_summary_names_a_file_whose_report_was_not_found(tmp_path):
    # An empty filing frame (a failed lookup, or a company with no report) gives None.
    reports = {"ABC": refresh.latest_report(_filings([]))}
    status = refresh.file_status(_one_file(tmp_path, CURRENT), _closes(), reports)
    assert refresh.lines(status) == []
    assert refresh.summary(status) == [
        "Price: 1 at the screen's session, 0 to re-price, 0 not compared.",
        "Latest report: 0 cited, 0 not cited, 1 not compared (no report found for "
        "valuation/ABC.toml).",
    ]


def test_summary_names_a_file_whose_ticker_has_no_screen_close(tmp_path):
    content = _content(tmp_path)
    (content / "research" / "XYZ_sources.csv").write_text(
        "id,date\nS01,2026-11-05\n", encoding="utf-8"
    )
    reports = {"ABC": ("10-Q", date(2026, 11, 5)), "XYZ": ("S-1", date(2026, 11, 5))}
    status = refresh.file_status(refresh.valuation_files(content), _closes(), reports)
    assert status["report_cited"].to_list() == [True, True, True]
    assert refresh.summary(status) == [
        "Price: 1 at the screen's session, 1 to re-price, 1 not compared (the screen has no "
        "close for implied/xyz.toml).",
        "Latest report: 3 cited, 0 not cited, 0 not compared.",
    ]


def test_summary_with_an_empty_snapshot_compares_no_price(tmp_path):
    files = refresh.valuation_files(_content(tmp_path))
    status = refresh.file_status(files, pl.DataFrame())
    assert refresh.lines(status) == []
    assert refresh.summary(status, reports_checked=False)[0] == (
        "Price: 0 at the screen's session, 0 to re-price, 3 not compared (the screen has no "
        "close for valuation/ABC.toml, implied/abc.toml, implied/xyz.toml)."
    )


def test_summary_without_valuation_files():
    status = refresh.file_status([], _closes())
    assert refresh.summary(status) == ["No valuation files were found, so nothing was compared."]


# ------------------------------------------------------------------ the repository's files


# ------------------------------------------------------------------ the command
