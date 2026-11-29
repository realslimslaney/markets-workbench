"""Per-year path shapes for the valuation inputs (pure; no I/O).

A per-year input of the FCFF model (revenue growth, EBIT margin, tax rate, capex, D&A
and working capital as shares of revenue) is a tuple with one value per explicit year.
:class:`PathSpec` names the shape of such a path and :func:`expand` turns it into the
tuple for a horizon of n years. With f = t / (n - 1) for year index t = 0 .. n - 1
(f = 0 when n = 1, so a one-year path is its start):

- ``flat``: ``start`` every year.
- ``linear``: ``start + (end - start) * f``.
- ``curve``: ``start + (end - start) * f ** curvature``. A curvature of 1 is the linear
  path; above 1 the path moves slowly at first and quickly at the end (back-loaded);
  below 1 it moves quickly at first (front-loaded). It holds for any signs of ``start``
  and ``end``, which a constant growth rate between them would not.
- ``table``: the listed ``values``, one per year.

:func:`resample` stretches or shrinks a listed path to another horizon by linear
interpolation, :func:`describe` names the shape of a value read from a file,
:func:`from_toml` reads the inline-table form a valuation file may use
(``ebit_margin = { shape = "linear", start = -0.02, end = 0.22 }``) and :func:`to_toml`
writes it. The workbench Valuation page builds paths with these; see
``docs/explanation/methodology.md`` section on valuation files.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: The shapes a path can take, in the order the Valuation page lists them.
SHAPES: tuple[str, ...] = ("flat", "linear", "curve", "table")
#: The keys each shape takes besides ``shape``: (required, optional).
SHAPE_KEYS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "flat": (("start",), ()),
    "linear": (("start", "end"), ()),
    "curve": (("start", "end"), ("curvature",)),
    "table": (("values",), ()),
}
#: First differences within this of each other read as one linear path.
LINEAR_TOLERANCE = 1e-9
#: Decimals kept when a path is written as TOML.
TOML_DIGITS = 6


def _finite(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class PathSpec:
    """The shape of a per-year path.

    Args:
        shape: one of :data:`SHAPES`.
        start: the year-1 value (flat, linear, curve), a decimal such as 0.05.
        end: the final-year value (linear, curve).
        curvature: the exponent k of the curve, positive; 1 is linear.
        values: the listed values (table), one per year.

    Raises ValueError for an unknown shape, a missing or non-finite number, a curvature
    that is not positive, or an empty table.
    """

    shape: str
    start: float | None = None
    end: float | None = None
    curvature: float = 1.0
    values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {list(SHAPES)}, got {self.shape!r}")
        if self.shape == "table":
            object.__setattr__(self, "values", tuple(self.values))
            if not self.values:
                raise ValueError("table needs a non-empty list of values")
            if not all(_finite(x) for x in self.values):
                raise ValueError("table values must be finite numbers")
            return
        if not _finite(self.start):
            raise ValueError(f"{self.shape} needs a finite start")
        if self.shape in ("linear", "curve") and not _finite(self.end):
            raise ValueError(f"{self.shape} needs start and end")
        if self.shape == "curve" and not (_finite(self.curvature) and self.curvature > 0):
            raise ValueError("curvature must be positive")


def expand(spec: PathSpec, horizon: int) -> tuple[float, ...]:
    """``spec`` as one value per year over ``horizon`` years (formulas in the module text).

    A table must list exactly ``horizon`` values; use :func:`resample` first to change
    its length. Raises ValueError for a horizon below 1 or a table of another length.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a whole number of at least 1")
    if spec.shape == "table":
        if len(spec.values) != horizon:
            raise ValueError(
                f"table has {len(spec.values)} values but the horizon is {horizon} years"
            )
        return tuple(float(x) for x in spec.values)
    start = float(spec.start)  # type: ignore[arg-type]
    if spec.shape == "flat":
        return (start,) * horizon
    end = float(spec.end)  # type: ignore[arg-type]
    k = float(spec.curvature) if spec.shape == "curve" else 1.0
    out = []
    for t in range(horizon):
        f = t / (horizon - 1) if horizon > 1 else 0.0
        # The last year is the end exactly, free of rounding in f ** k.
        out.append(end if horizon > 1 and t == horizon - 1 else start + (end - start) * f**k)
    return tuple(out)


def resample(values: Sequence[float], horizon: int) -> tuple[float, ...]:
    """A listed path stretched or shrunk to ``horizon`` years by linear interpolation.

    Year t of the new path sits at position t / (n - 1) along the old one, so the first
    and last values are kept and the path keeps its shape. The same length returns the
    values unchanged; one listed value repeats; a horizon of 1 keeps the first value.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a whole number of at least 1")
    old = [float(x) for x in values]
    if not old:
        raise ValueError("cannot resample an empty path")
    if len(old) == horizon:
        return tuple(old)
    if len(old) == 1 or horizon == 1:
        return (old[0],) * horizon
    out = []
    for t in range(horizon):
        position = t / (horizon - 1) * (len(old) - 1)
        low = min(int(math.floor(position)), len(old) - 2)
        weight = position - low
        out.append(old[low] + (old[low + 1] - old[low]) * weight)
    out[-1] = old[-1]
    return tuple(out)


def describe(value: float | Sequence[float]) -> PathSpec:
    """The shape of a value as a file holds it: a number or a list.

    A number, or a list of equal values, is flat. A list whose first differences agree
    within :data:`LINEAR_TOLERANCE` is linear from its first to its last value. Any other
    list is a table.
    """
    if _finite(value):
        return PathSpec("flat", start=float(value))  # type: ignore[arg-type]
    items = tuple(float(x) for x in value)  # type: ignore[union-attr]
    if not items:
        raise ValueError("cannot describe an empty path")
    steps = [b - a for a, b in zip(items, items[1:], strict=False)]
    if all(abs(s) <= LINEAR_TOLERANCE for s in steps):
        return PathSpec("flat", start=items[0])
    if all(abs(s - steps[0]) <= LINEAR_TOLERANCE for s in steps):
        return PathSpec("linear", start=items[0], end=items[-1])
    return PathSpec("table", values=items)


def from_toml(value: Mapping[str, Any], where: str) -> PathSpec:
    """A shape table of a valuation file as a :class:`PathSpec`.

    ``{ shape = "linear", start = -0.02, end = 0.22 }``; a curve may add ``curvature``
    and a table gives ``values``. Raises ValueError naming ``where`` for a missing or
    unknown shape, a key the shape does not take, or a value :class:`PathSpec` rejects.
    """
    shape = value.get("shape")
    if shape not in SHAPES:
        raise ValueError(f"{where}: shape must be one of {list(SHAPES)}, got {shape!r}")
    required, optional = SHAPE_KEYS[shape]
    extra = sorted(set(value) - {"shape", *required, *optional})
    if extra:
        allowed = ["shape", *required, *optional]
        raise ValueError(f"{where}: a {shape} path takes {allowed}, not {extra}")
    missing = [k for k in required if k not in value]
    if missing:
        raise ValueError(f"{where}: {shape} needs {' and '.join(required)}")
    kwargs = {k: value[k] for k in (*required, *optional) if k in value}
    if "values" in kwargs:
        if not isinstance(kwargs["values"], list | tuple):
            raise ValueError(f"{where}: values must be a list")
        kwargs["values"] = tuple(kwargs["values"])
    try:
        return PathSpec(shape, **kwargs)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None


def _toml_number(value: float) -> str:
    """A float as TOML text, rounded to :data:`TOML_DIGITS` decimals (``-0.0`` as ``0.0``)."""
    return repr(round(float(value), TOML_DIGITS) + 0.0)


def to_toml(spec: PathSpec) -> str:
    """``spec`` as the TOML value a valuation file takes.

    A table is the plain list the files already use (``[0.1, 0.08, 0.05]``); the other
    shapes are an inline table (``{ shape = "curve", start = -0.02, end = 0.22,
    curvature = 2.0 }``). :func:`from_toml` reads the inline table back.
    """
    if spec.shape == "table":
        return "[" + ", ".join(_toml_number(x) for x in spec.values) + "]"
    parts = [f'shape = "{spec.shape}"', f"start = {_toml_number(spec.start)}"]  # type: ignore[arg-type]
    if spec.shape in ("linear", "curve"):
        parts.append(f"end = {_toml_number(spec.end)}")  # type: ignore[arg-type]
    if spec.shape == "curve":
        parts.append(f"curvature = {_toml_number(spec.curvature)}")
    return "{ " + ", ".join(parts) + " }"
