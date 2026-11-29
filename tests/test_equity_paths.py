"""Tests for the per-year path shapes (markets_workbench.equity.paths). Values worked by hand."""

from __future__ import annotations

import tomllib

import pytest

from markets_workbench.equity import paths
from markets_workbench.equity.paths import PathSpec


def test_expand_flat_linear_and_table():
    assert paths.expand(PathSpec("flat", start=0.05), 3) == (0.05, 0.05, 0.05)
    # 0.10 to 0.30 over five years: steps of 0.05
    assert paths.expand(PathSpec("linear", start=0.10, end=0.30), 5) == pytest.approx(
        (0.10, 0.15, 0.20, 0.25, 0.30)
    )
    assert paths.expand(PathSpec("table", values=(0.1, 0.3, 0.2)), 3) == (0.1, 0.3, 0.2)


def test_expand_curve_bends_toward_the_end_or_the_start():
    linear = paths.expand(PathSpec("linear", start=-0.02, end=0.22), 5)
    assert paths.expand(PathSpec("curve", start=-0.02, end=0.22, curvature=1.0), 5) == (
        pytest.approx(linear)
    )
    # k = 2, n = 3: f = 0, 0.5, 1 so the middle year is 0 + 0.4 x 0.25 = 0.10 (linear 0.20)
    back = paths.expand(PathSpec("curve", start=0.0, end=0.4, curvature=2.0), 3)
    assert back == pytest.approx((0.0, 0.10, 0.4))
    # k = 0.5: the middle year is 0.4 x sqrt(0.5) = 0.2828, above the linear 0.20
    front = paths.expand(PathSpec("curve", start=0.0, end=0.4, curvature=0.5), 3)
    assert front[1] == pytest.approx(0.4 * 0.5**0.5)
    # endpoints are exact, and a falling path with a sign change works
    falling = paths.expand(PathSpec("curve", start=0.10, end=-0.05, curvature=3.0), 7)
    assert falling[0] == 0.10 and falling[-1] == -0.05
    assert all(a >= b for a, b in zip(falling, falling[1:], strict=False))


def test_expand_one_year_is_the_start_and_bad_horizons_raise():
    assert paths.expand(PathSpec("linear", start=0.1, end=0.3), 1) == (0.1,)
    with pytest.raises(ValueError, match="horizon"):
        paths.expand(PathSpec("flat", start=0.1), 0)
    with pytest.raises(ValueError, match="3 values but the horizon is 5"):
        paths.expand(PathSpec("table", values=(0.1, 0.2, 0.3)), 5)


def test_resample_keeps_the_ends_and_interpolates():
    path = (0.10, 0.20, 0.40)
    assert paths.resample(path, 3) == path
    # positions 0, 0.5, 1, 1.5, 2 along the old path
    assert paths.resample(path, 5) == pytest.approx((0.10, 0.15, 0.20, 0.30, 0.40))
    # five years to three: positions 0, 2, 4
    assert paths.resample((0.0, 0.1, 0.2, 0.3, 0.4), 3) == pytest.approx((0.0, 0.2, 0.4))
    assert paths.resample((0.07,), 4) == (0.07,) * 4
    assert paths.resample(path, 1) == (0.10,)
    with pytest.raises(ValueError, match="empty"):
        paths.resample((), 3)


def test_describe_names_flat_linear_and_table():
    assert paths.describe(0.21) == PathSpec("flat", start=0.21)
    assert paths.describe((0.05, 0.05, 0.05)) == PathSpec("flat", start=0.05)
    assert paths.describe((0.10, 0.08, 0.06, 0.04)) == PathSpec("linear", start=0.10, end=0.04)
    assert paths.describe((0.10, 0.08, 0.02)) == PathSpec("table", values=(0.10, 0.08, 0.02))
    spec = paths.describe((0.8813, 0.6611, 0.4407, 0.2204, 0.025))  # rounded linear fade
    assert spec.shape == "table"


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"start": 0.1}, "shape must be one of"),
        ({"shape": "s-curve", "start": 0.1}, "shape must be one of"),
        ({"shape": "linear", "start": 0.1}, "linear needs start and end"),
        ({"shape": "flat", "start": 0.1, "end": 0.2}, "a flat path takes"),
        ({"shape": "curve", "start": 0.1, "end": 0.2, "curvature": 0}, "curvature must be"),
        ({"shape": "curve", "start": 0.1, "end": 0.2, "curvature": -1.0}, "curvature must be"),
        ({"shape": "linear", "start": "high", "end": 0.2}, "finite start"),
        ({"shape": "linear", "start": 0.1, "end": True}, "needs start and end"),
        ({"shape": "table", "values": []}, "non-empty"),
        ({"shape": "table", "values": 0.1}, "values must be a list"),
        ({"shape": "table"}, "table needs values"),
    ],
)
def test_from_toml_errors_name_the_key(value, message):
    with pytest.raises(ValueError, match=message) as err:
        paths.from_toml(value, "dcf.ebit_margin")
    assert str(err.value).startswith("dcf.ebit_margin: ")


@pytest.mark.parametrize(
    "spec",
    [
        PathSpec("flat", start=0.21),
        PathSpec("linear", start=-0.0208, end=0.22),
        PathSpec("curve", start=-0.0208, end=0.22, curvature=2.5),
    ],
)
def test_to_toml_round_trips(spec):
    text = paths.to_toml(spec)
    assert paths.from_toml(tomllib.loads(f"x = {text}")["x"], "x") == spec


def test_to_toml_writes_a_table_as_the_list_form_and_rounds():
    text = paths.to_toml(PathSpec("table", values=(0.1, 1 / 3, -0.0)))
    assert text == "[0.1, 0.333333, 0.0]"
    assert tomllib.loads(f"x = {text}")["x"] == [0.1, 0.333333, 0.0]
    assert paths.to_toml(PathSpec("curve", start=-0.0208, end=0.22, curvature=2.0)) == (
        '{ shape = "curve", start = -0.0208, end = 0.22, curvature = 2.0 }'
    )


def test_path_spec_rejects_bad_input():
    with pytest.raises(ValueError, match="shape must be one of"):
        PathSpec("step", start=0.1)
    with pytest.raises(ValueError, match="finite"):
        PathSpec("flat", start=float("nan"))
    with pytest.raises(ValueError, match="finite numbers"):
        PathSpec("table", values=(0.1, float("inf")))
