"""Melting wide frames for the workbench's line charts."""

from __future__ import annotations

from datetime import date, timedelta

import polars as pl
import pytest

from markets_workbench.equity import lines, terminal


def _frame() -> pl.DataFrame:
    return pl.DataFrame(
        {"year": [1, 2], "revenue": [2e9, 3e9], "fcff": [None, 5e8], "margin": [0.1, 0.2]}
    )


def test_long_lines_melts_in_column_order_and_scales() -> None:
    long = lines.long_lines(_frame(), "year", {"revenue": "Revenue", "margin": "Margin"}, scale=2.0)
    assert long.columns == ["year", "line", "value"]
    assert long.rows() == [
        (1, "Revenue", 4e9),
        (2, "Revenue", 6e9),
        (1, "Margin", 0.2),
        (2, "Margin", 0.4),
    ]


def test_a_line_starts_at_its_first_value_and_a_missing_column_is_skipped() -> None:
    long = lines.long_lines(_frame(), "year", {"fcff": "FCFF", "absent": "Nope"})
    assert long.rows() == [(2, "FCFF", 5e8)]


def test_a_missing_period_stays_as_a_null_row_between_its_neighbors() -> None:
    frame = pl.DataFrame(
        {
            "year": [1, 2, 3, 4, 5],
            "fcf": [None, 10.0, None, 20.0, None],
            "revenue": [1.0, 2.0, 3.0, 4.0, 5.0],
            "empty": [None, None, None, None, None],
        },
        schema_overrides={"empty": pl.Float64},
    )
    columns = {"fcf": "FCF", "revenue": "Revenue", "empty": "Empty"}
    long = lines.long_lines(frame, "year", columns)
    # The null between two values is kept so the line can break there; the nulls before
    # the first value and after the last are not, and a line with no values has no rows.
    assert long.filter(pl.col("line") == "FCF").rows() == [
        (2, "FCF", 10.0),
        (3, "FCF", None),
        (4, "FCF", 20.0),
    ]
    assert long.filter(pl.col("line") == "Revenue").height == 5
    assert long.filter(pl.col("line") == "Empty").is_empty()


def test_the_window_does_not_depend_on_row_order() -> None:
    frame = pl.DataFrame({"year": [4, 2, 3, 1], "fcf": [20.0, 10.0, None, None]})
    long = lines.long_lines(frame, "year", {"fcf": "FCF"}).sort("year")
    assert long.rows() == [(2, "FCF", 10.0), (3, "FCF", None), (4, "FCF", 20.0)]


def test_the_line_breaks_at_a_null_instead_of_bridging_it() -> None:
    line = lines.line_spec(_dated(100), "date", y_title="P")["layer"][0]
    assert line["mark"]["type"] == "line"
    assert line["mark"]["invalid"] == "break-paths-show-path-domains"


def test_a_value_with_no_neighbors_gets_a_visible_dot() -> None:
    """A line's only observation has no segment to draw, so the chart would look empty."""
    spec = lines.line_spec(_dated(100), "date", y_title="P")
    (lone,) = [layer for layer in spec["layer"] if layer.get("transform", [{}])[0].get("window")]
    window, keep = lone["transform"]
    assert [(op["op"], op["field"]) for op in window["window"]] == [
        ("lag", "value"),
        ("lead", "value"),
    ]
    assert window["groupby"] == ["line"] and window["sort"] == [{"field": "date"}]
    assert "isValid(datum.value)" in keep["filter"]
    assert lone["mark"]["type"] == "point"
    # Always visible: unlike the hover dots, it has no opacity condition.
    assert "opacity" not in lone["encoding"]


@pytest.mark.parametrize("columns", [{"absent": "Nope"}, {}])
def test_nothing_to_draw_keeps_the_columns(columns: dict[str, str]) -> None:
    long = lines.long_lines(_frame(), "year", columns)
    assert long.is_empty()
    assert long.schema == pl.Schema({"year": pl.Int64, "line": pl.Utf8, "value": pl.Float64})


def test_an_empty_frame_draws_nothing() -> None:
    assert lines.long_lines(_frame().clear(), "year", {"revenue": "Revenue"}).is_empty()


@pytest.mark.parametrize(
    ("peak", "expected"),
    [
        (2e12, (1e-12, "T")),
        (-3e9, (1e-9, "B")),
        (4e6, (1e-6, "M")),
        (900.0, (1.0, "")),
    ],
)
def test_money_unit_follows_the_largest_magnitude(peak: float, expected: tuple[float, str]) -> None:
    frame = pl.DataFrame({"a": [1.0, peak], "b": [None, 2.0]})
    scale, unit = lines.money_unit(frame, {"a": "A", "b": "B", "absent": "C"})
    assert unit == expected[1]
    assert scale == pytest.approx(expected[0])


def test_money_unit_with_nothing_to_measure() -> None:
    assert lines.money_unit(_frame().clear(), {"revenue": "Revenue"}) == (1.0, "")


def _dated(days: int, names: tuple[str, ...] = ("A",)) -> pl.DataFrame:
    return pl.DataFrame(
        [
            (date(2010, 1, 1) + timedelta(days=i), name, float(i))
            for name in names
            for i in range(0, days + 1, max(days // 10, 1))
        ],
        schema={"date": pl.Date, "line": pl.Utf8, "value": pl.Float64},
        orient="row",
    )


def _layers(spec: dict) -> tuple[dict, dict]:
    return spec["layer"][0], next(layer for layer in spec["layer"] if "params" in layer)


@pytest.mark.parametrize("days", [120, 365, 5 * 365])
def test_every_date_label_names_its_year(days: int) -> None:
    line, _ = _layers(lines.line_spec(_dated(days), "date", y_title="Percent"))
    assert line["encoding"]["x"]["axis"]["format"] == "%b %Y"


def test_a_very_long_window_shows_bare_years() -> None:
    line, _ = _layers(lines.line_spec(_dated(30 * 365), "date", y_title="Percent"))
    assert line["encoding"]["x"]["axis"]["format"] == "%Y"


def test_forecast_years_read_as_whole_numbers() -> None:
    frame = lines.long_lines(_frame(), "year", {"revenue": "Revenue"})
    line, hover = _layers(lines.line_spec(frame, "year", y_title="$B", x_title="Forecast year"))
    axis = line["encoding"]["x"]["axis"]
    assert (axis["format"], axis["tickMinStep"], axis["title"]) == ("d", 1, "Forecast year")
    assert line["encoding"]["x"]["type"] == "quantitative"
    assert hover["encoding"]["tooltip"][0]["title"] == "Forecast year"


def test_a_decimal_x_axis_has_no_date_or_year_format() -> None:
    frame = pl.DataFrame({"maturity": [0.25, 10.0], "line": ["Latest"] * 2, "value": [4.0, 5.0]})
    axis = _layers(lines.line_spec(frame, "maturity", y_title="Percent"))[0]["encoding"]["x"]["axis"]
    assert "format" not in axis


@pytest.mark.parametrize("names", [("A",), ("A", "B", "C")])
def test_every_chart_has_a_small_legend_on_top(names: tuple[str, ...]) -> None:
    line, _ = _layers(lines.line_spec(_dated(100, names), "date", y_title="Percent"))
    legend = line["encoding"]["color"]["legend"]
    assert legend["orient"] == "top"
    assert legend["title"] is None
    assert legend["labelFontSize"] <= 11


def test_lines_keep_the_given_order_and_the_palette() -> None:
    frame = _dated(100, ("B", "A"))
    scale = _layers(lines.line_spec(frame, "date", y_title="P", names=["A", "B", "Z"]))[0]
    scale = scale["encoding"]["color"]["scale"]
    assert scale["domain"] == ["A", "B"]
    assert scale["range"] == list(terminal.SERIES)


def test_the_order_defaults_to_the_frame() -> None:
    line, _ = _layers(lines.line_spec(_dated(100, ("B", "A")), "date", y_title="P"))
    assert line["encoding"]["color"]["scale"]["domain"] == ["B", "A"]


def test_hovering_anywhere_lists_every_line_at_that_date() -> None:
    _, hover = _layers(lines.line_spec(_dated(100, ("A", "B")), "date", y_title="P"))
    # Null rows are gaps: they are dropped before the pivot so they read n/a, not zero.
    assert hover["transform"][0] == {"filter": "isValid(datum.value)"}
    assert hover["transform"][1] == {"pivot": "line", "value": "value", "groupby": ["date"]}
    tooltip = hover["encoding"]["tooltip"]
    assert [t["title"] for t in tooltip] == ["Date", "A", "B"]
    assert tooltip[0]["format"] == "%b %d, %Y"
    select = hover["params"][0]["select"]
    assert select["nearest"] and select["fields"] == ["date"]


def test_a_line_with_no_value_at_a_date_reads_na_in_the_hover() -> None:
    _, hover = _layers(lines.line_spec(_dated(100, ("A",)), "date", y_title="P"))
    text = hover["transform"][2]
    assert text["as"] == hover["encoding"]["tooltip"][1]["field"]
    assert "isValid(datum['A'])" in text["calculate"]
    assert "'n/a'" in text["calculate"]


def test_awkward_line_names_stay_inside_the_expression() -> None:
    names = ("BRK.B", "Moody's")
    _, hover = _layers(lines.line_spec(_dated(100, names), "date", y_title="P"))
    assert "datum['BRK.B']" in hover["transform"][2]["calculate"]
    assert "datum['Moody\\'s']" in hover["transform"][3]["calculate"]
    assert [t["title"] for t in hover["encoding"]["tooltip"]][1:] == list(names)
