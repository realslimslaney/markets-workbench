"""The option figures: smile, term structure, greeks and their end labels, surface, history."""

from __future__ import annotations

from datetime import timedelta

import polars as pl
import pytest

from markets_workbench.options import chains, charts, history
from markets_workbench.options import synthetic as fx


@pytest.mark.parametrize("stops", [(), ("red",)])
def test_surface_rejects_too_few_color_stops(stops):
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    with pytest.raises(ValueError, match="at least two color stops"):
        charts.surface_figure(priced.frame, stops=stops)


def test_surface_spans_both_color_stops():
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    heatmap = charts.surface_figure(priced.frame, stops=("red", "blue")).data[0]
    assert heatmap.colorscale == ((0.0, "red"), (1.0, "blue"))


@pytest.mark.parametrize("band", [None, 0.2])
def test_figures_build_on_a_priced_chain(band):
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    term = chains.term_structure(priced)
    month = fx.expiries()[1]
    smile = charts.smile_figure(priced.frame, fx.expiries(), band=band)
    assert len(smile.data) == 3
    if band is not None:
        assert max(abs(x) for x in smile.data[0].x) <= band
    assert len(charts.term_figure(term).data) == 1
    greeks = charts.greeks_figure(priced.frame, month, compare_source=True, band=band)
    lines = [t for t in greeks.data if t.mode == "lines"]
    assert len(lines) == 10  # five greeks, calls and puts; no source greeks here
    assert len(greeks.data) == 20  # each line with its end label
    heat = charts.surface_figure(priced.frame)
    assert heat.data[0].type == "heatmap" and len(heat.data[0].y) == 3
    assert charts.surface_figure(priced.frame, kind="3d").data[0].type == "surface"
    assert len(charts.open_interest_figure(priced.frame, month).data) == 2


def _end_labels(fig) -> dict[tuple[str, str], object]:
    """The greeks figure's label traces, keyed by (y axis, legend group)."""
    return {(t.yaxis, t.legendgroup): t for t in fig.data if t.mode == "text"}


def _last_point(fig, yaxis: str, right: str) -> tuple[float, float]:
    line = next(
        t for t in fig.data if t.mode == "lines" and t.yaxis == yaxis and t.legendgroup == right
    )
    return [(x, y) for x, y in zip(line.x, line.y) if y is not None][-1]


def _greeks_frame(strikes, rights, greek, values, source=None) -> pl.DataFrame:
    """A minimal enriched chain for one expiry: every row out of the money with an IV."""
    n = len(strikes)
    return pl.DataFrame(
        {
            "expiry": [fx.expiries()[1]] * n,
            "strike": strikes,
            "right": rights,
            "otm": [True] * n,
            "iv": [0.3] * n,
            "log_moneyness": [0.0] * n,
            greek: values,
            f"source_{greek}": pl.Series(source or [None] * n, dtype=pl.Float64),
        }
    )


def test_greeks_panels_label_each_line_at_its_last_point():
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    fig = charts.greeks_figure(priced.frame, fx.expiries()[1])
    labels = _end_labels(fig)
    axes = ["y", "y2", "y3", "y4", "y5"]  # delta, gamma, vega, theta, rho
    assert set(labels) == {(axis, right) for axis in axes for right in ("call", "put")}
    for (axis, right), label in labels.items():
        assert label.text == ("\u00a0" + charts.SIDE_LABELS[right],)
        # On the line's own last point, in its legend group: hidden with it, zoomed with it.
        assert (label.x[0], label.y[0]) == pytest.approx(_last_point(fig, axis, right))
        assert label.showlegend is False and label.cliponaxis is False
        assert label.hoverinfo == "skip"
    # Gamma and vega coincide for calls and puts: the call's label above, the put's below.
    for axis in ("y2", "y3"):
        assert labels[(axis, "call")].textposition == "top right"
        assert labels[(axis, "put")].textposition == "bottom right"
    # Delta's ends are far apart: each label level with its own end.
    assert labels[("y", "call")].textposition == labels[("y", "put")].textposition == "middle right"


def test_a_side_that_ends_early_is_labeled_where_it_ends():
    # Calls at 90 and 110, a put at 90 only: equal at the shared strike, different ends.
    frame = _greeks_frame([90.0, 110.0, 90.0], ["call", "call", "put"], "gamma", [0.02, 0.01, 0.02])
    labels = _end_labels(charts.greeks_figure(frame, fx.expiries()[1], greeks=("gamma",)))
    assert (labels[("y", "call")].x[0], labels[("y", "call")].y[0]) == (110.0, 0.01)
    assert (labels[("y", "put")].x[0], labels[("y", "put")].y[0]) == (90.0, 0.02)


def test_close_line_ends_set_their_labels_above_and_below():
    # The lines end 0.0001 apart on a 0.02 range: well under one label's height.
    frame = _greeks_frame(
        [90.0, 110.0, 90.0, 110.0],
        ["call", "call", "put", "put"],
        "theta",
        [-0.06, -0.0400, -0.05, -0.0399],
    )
    labels = _end_labels(charts.greeks_figure(frame, fx.expiries()[1], greeks=("theta",)))
    assert labels[("y", "put")].textposition == "top right"  # the put ends higher
    assert labels[("y", "call")].textposition == "bottom right"


def test_label_spacing_measures_the_source_traces_too():
    # 0.004 apart is about two label heights on the modeled values' own 0.024 range, but
    # the Schwab source lines stretch the axis to about -1.1 to 1.1: under a pixel apart.
    frame = _greeks_frame(
        [90.0, 110.0, 90.0, 110.0],
        ["call", "call", "put", "put"],
        "theta",
        [-0.06, -0.040, -0.05, -0.036],
        source=[-1.0, 1.0, -1.0, 1.0],
    )
    expiry = fx.expiries()[1]
    alone = _end_labels(charts.greeks_figure(frame, expiry, greeks=("theta",)))
    assert alone[("y", "put")].textposition == "middle right"
    compared = charts.greeks_figure(frame, expiry, greeks=("theta",), compare_source=True)
    labels = _end_labels(compared)
    assert labels[("y", "put")].textposition == "top right"
    assert labels[("y", "call")].textposition == "bottom right"


def test_surface_grid_interpolates_inside_the_quotes_only():
    priced = chains.enrich(fx.snapshot(), rate=fx.RATE)
    grid, expiries, values, strikes = charts.surface_grid(priced.frame, band=0.5, step=0.1)
    assert grid == pytest.approx([-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    assert expiries == fx.expiries()
    # The fixture's strikes span ln(70/F) to ln(130/F), about -0.36 to +0.26.
    month = values[1]
    assert month[0] is None and month[-1] is None
    assert month[grid.index(0.0)] == pytest.approx(0.45 - 0.05 * 30 / 365, abs=0.01)
    forward = priced.frame.filter(pl.col("expiry") == fx.expiries()[1]).item(0, "forward")
    assert strikes[1][grid.index(0.0)] == pytest.approx(forward)


def test_history_figure_is_in_eastern_time_and_vol_points(tmp_path):
    basis = history.standard_basis(None)
    history.record(fx.snapshot(), basis, base=tmp_path)
    rec = history.record(fx.snapshot(fetched=fx.FETCHED + timedelta(hours=1)), basis, base=tmp_path)
    fig = charts.history_figure(rec.rows, "risk_reversal_25d_30d")
    assert [str(x)[11:16] for x in fig.data[0].x] == ["15:00", "16:00"]  # 20:00 UTC = 15:00 ET
    assert fig.data[0].y[0] == pytest.approx(rec.rows.item(0, "risk_reversal_25d_30d") * 100)
