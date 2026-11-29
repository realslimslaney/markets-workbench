"""Long frames and the chart spec for the workbench's line charts (pure).

A chart draws one line per value of a column, so a wide frame of projections or statement
items is melted here into ``[x, line, value]``; :func:`line_spec` draws that frame.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import polars as pl

from markets_workbench.equity.terminal import MUTED, SERIES

#: Past this span a date axis shows bare years; months would crowd it.
_YEARS_ONLY_DAYS = 12 * 365
_HOVER = "hover"
#: Vega-Lite mark setting: a null value ends the path there instead of being skipped over.
_BREAK_AT_NULLS = "break-paths-show-path-domains"


def long_lines(
    frame: pl.DataFrame, x: str, columns: Mapping[str, str], *, scale: float = 1.0
) -> pl.DataFrame:
    """One row per point and line: ``[x, "line", "value"]``, with ``value`` times ``scale``.

    ``columns`` maps a column of ``frame`` to its line name, in drawing order. A column the
    frame lacks is skipped. A line starts at its first value and ends at its last; a null
    between them stays as a null row, which :func:`line_spec` draws as a break in the line,
    so a missing period is never bridged as if it had data. Empty, with the same columns,
    when nothing is left to draw.
    """
    present = {column: name for column, name in columns.items() if column in frame.columns}
    empty = pl.DataFrame(
        schema={x: frame.schema.get(x, pl.Int64), "line": pl.Utf8, "value": pl.Float64}
    )
    if frame.is_empty() or not present:
        return empty
    has_value = pl.col("value").is_not_null()
    return pl.concat(
        [
            frame.select(
                pl.col(x),
                pl.lit(name, dtype=pl.Utf8).alias("line"),
                (pl.col(column).cast(pl.Float64) * scale).alias("value"),
            )
            for column, name in present.items()
        ]
    ).filter(
        pl.col(x).is_between(
            pl.col(x).filter(has_value).min().over("line"),
            pl.col(x).filter(has_value).max().over("line"),
        )
    )


def money_unit(frame: pl.DataFrame, columns: Mapping[str, str]) -> tuple[float, str]:
    """``(scale, unit)`` so the largest value in ``columns`` reads in T, B or M of dollars.

    For example ``(1e-9, "B")``. Values under a million stay in dollars, with an empty unit.
    """
    magnitudes = [
        frame.get_column(column).cast(pl.Float64).abs().max()
        for column in columns
        if column in frame.columns
    ]
    peak = max((m for m in magnitudes if m is not None), default=0.0)
    for threshold, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if peak >= threshold:
            return 1 / threshold, unit
    return 1.0, ""


def _x_axis(frame: pl.DataFrame, x: str, title: str, *, temporal: bool) -> dict[str, Any]:
    """Axis of a line chart: every date label names its year, forecast years are whole."""
    axis: dict[str, Any] = {"title": title or None, "labelOverlap": True, "grid": False}
    if temporal:
        dates = frame.get_column(x).drop_nulls()
        span = (dates.max() - dates.min()).days if len(dates) else 0
        axis |= {"format": "%Y" if span > _YEARS_ONLY_DAYS else "%b %Y", "tickCount": 6}
    elif frame.schema[x].is_integer():
        axis |= {"format": "d", "tickMinStep": 1}
    return axis


def _tip_field(index: int) -> str:
    return f"_tip_{index}"


def _tooltip_text(name: str, field: str, value_format: str) -> dict[str, str]:
    """Vega transform: a line's value as text, ``n/a`` where it has none at that ``x``."""
    quoted = name.replace("\\", "\\\\").replace("'", "\\'")
    value = f"datum['{quoted}']"
    return {
        "calculate": f"isValid({value}) && isFinite({value}) ? format({value}, '{value_format}') : 'n/a'",
        "as": field,
    }


def line_spec(
    frame: pl.DataFrame,
    x: str,
    *,
    y_title: str,
    x_title: str = "",
    height: int = 300,
    names: Sequence[str] | None = None,
    value_format: str = ".2f",
) -> dict[str, Any]:
    """Vega-Lite spec of a :func:`long_lines` frame, for ``st.vega_lite_chart``.

    ``st.line_chart`` cannot set its axis, legend or tooltip, so the workbench draws from
    this. Date labels always carry the year (``Jul 2025``, or just ``2025`` past twelve
    years). A small legend sits above every chart, one line included, so a line can be
    named without hovering on it, and hovering anywhere lists every line at that ``x``.

    A null value breaks its line, and the hover reads ``n/a`` there. A value with no
    neighbor on either side, such as a line's only observation, has no segment to draw,
    so it shows as a dot.

    ``names`` fixes the lines' order and so their colors, in the terminal palette's slot
    order; by default they follow the frame. Names the frame lacks are left out.
    """
    present = frame.get_column("line").unique(maintain_order=True).to_list()
    order = present if names is None else [name for name in names if name in present]
    temporal = frame.schema[x].is_temporal()
    x_type = "temporal" if temporal else "quantitative"
    x_encoding = {"field": x, "type": x_type, "axis": _x_axis(frame, x, x_title, temporal=temporal)}
    y_encoding = {"field": "value", "type": "quantitative", "title": y_title}
    color = {
        "field": "line",
        "type": "nominal",
        "scale": {"domain": order, "range": list(SERIES)},
        "legend": {
            "orient": "top",
            "title": None,
            "symbolType": "stroke",
            "symbolSize": 120,
            "labelFontSize": 11,
            "labelLimit": 240,
            "offset": 2,
        },
    }
    shown_on_hover = {"condition": {"param": _HOVER, "empty": False, "value": 1}, "value": 0}
    x_tooltip: dict[str, Any] = {
        "field": x,
        "type": x_type,
        "title": x_title or ("Date" if temporal else x.capitalize()),
    }
    if temporal:
        x_tooltip["format"] = "%b %d, %Y"
    return {
        "height": height,
        "layer": [
            {
                "mark": {"type": "line", "strokeWidth": 1.6, "invalid": _BREAK_AT_NULLS},
                "encoding": {"x": x_encoding, "y": y_encoding, "color": color},
            },
            {
                # Values with no neighbor on either side have no segment, so they get a dot.
                "transform": [
                    {
                        "window": [
                            {"op": "lag", "field": "value", "as": "_before"},
                            {"op": "lead", "field": "value", "as": "_after"},
                        ],
                        "sort": [{"field": x}],
                        "groupby": ["line"],
                    },
                    {
                        "filter": "isValid(datum.value) && !isValid(datum._before)"
                        " && !isValid(datum._after)"
                    },
                ],
                "mark": {"type": "point", "filled": True, "size": 36, "opacity": 1},
                "encoding": {"x": x_encoding, "y": y_encoding, "color": color},
            },
            {
                "mark": {"type": "point", "filled": True, "size": 36},
                "encoding": {
                    "x": x_encoding,
                    "y": y_encoding,
                    "color": color,
                    "opacity": shown_on_hover,
                },
            },
            {
                "transform": [
                    # A null row is a gap, so it must not reach the pivot as a value.
                    {"filter": "isValid(datum.value)"},
                    {"pivot": "line", "value": "value", "groupby": [x]},
                    *(
                        _tooltip_text(name, _tip_field(i), value_format)
                        for i, name in enumerate(order)
                    ),
                ],
                "mark": {"type": "rule", "color": MUTED},
                "encoding": {
                    "x": x_encoding,
                    "opacity": shown_on_hover,
                    "tooltip": [
                        x_tooltip,
                        *(
                            {"field": _tip_field(i), "type": "nominal", "title": name}
                            for i, name in enumerate(order)
                        ),
                    ],
                },
                "params": [
                    {
                        "name": _HOVER,
                        "select": {
                            "type": "point",
                            "fields": [x],
                            "nearest": True,
                            "on": "pointermove",
                            "clear": "pointerout",
                        },
                    }
                ],
            },
        ],
    }
