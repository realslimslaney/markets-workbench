"""A small evaluator for the Excel formulas the valuation model writes (tests only).

Excel is not available in CI, so the tests recompute workbooks from their formulas
instead of trusting the cached values. This module parses the subset of Excel syntax
that ``markets_workbench.equity.excel_model`` writes (arithmetic, comparison, cell and range
references with an optional sheet, defined names) and the functions it uses, and
evaluates a cell through its references. ``IF`` is lazy and unary minus binds tighter
than ``^``, as in Excel. Errors are :class:`XlError` values that propagate through
arithmetic; ``ISNUMBER`` of an error is False.
"""

from __future__ import annotations

import re
import statistics
from dataclasses import dataclass
from typing import Any

from openpyxl.utils.cell import get_column_letter, range_boundaries

_TOKEN = re.compile(
    r"""\s*(?:
    (?P<string>"(?:[^"]|"")*")
    |(?P<ref>(?:[A-Za-z_][A-Za-z0-9_]*!)?\$?[A-Z]{1,3}\$?\d+(?::\$?[A-Z]{1,3}\$?\d+)?)
        (?![A-Za-z0-9_(])
    |(?P<number>\d+\.?\d*(?:[Ee][+-]?\d+)?)
    |(?P<func>[A-Za-z_][A-Za-z0-9_.]*)\(
    |(?P<name>[A-Za-z_][A-Za-z0-9_.]*)
    |(?P<op><=|>=|<>|[-+*/^&=<>(),])
    )""",
    re.X,
)


class XlError(Exception):
    """An Excel error value such as #DIV/0!, #VALUE!, #N/A or #NUM!."""


@dataclass(frozen=True)
class _Range:
    rows: list[list[Any]]

    def flat(self) -> list[Any]:
        return [value for row in self.rows for value in row]


def tokenize(text: str) -> list[tuple[str, str]]:
    tokens, pos = [], 0
    while pos < len(text):
        if text[pos:].strip() == "":
            break
        match = _TOKEN.match(text, pos)
        if match is None or match.end() == pos:
            raise ValueError(f"cannot tokenize {text[pos : pos + 20]!r} in {text!r}")
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, text: str) -> None:
        self.tokens = tokenize(text)
        self.i = 0

    def peek(self) -> tuple[str | None, str | None]:
        return self.tokens[self.i] if self.i < len(self.tokens) else (None, None)

    def take(self) -> tuple[str | None, str | None]:
        token = self.peek()
        self.i += 1
        return token

    def is_op(self, *ops: str) -> bool:
        kind, value = self.peek()
        return kind == "op" and value in ops

    def expect(self, op: str) -> None:
        kind, value = self.take()
        if kind != "op" or value != op:
            raise ValueError(f"expected {op!r}, got {value!r}")

    def parse(self) -> tuple:
        node = self.comparison()
        if self.i != len(self.tokens):
            raise ValueError(f"trailing tokens: {self.tokens[self.i :]}")
        return node

    def comparison(self) -> tuple:
        node = self.concat()
        while self.is_op("=", "<>", "<", ">", "<=", ">="):
            op = self.take()[1]
            node = ("cmp", op, node, self.concat())
        return node

    def concat(self) -> tuple:
        node = self.additive()
        while self.is_op("&"):
            self.take()
            node = ("cat", node, self.additive())
        return node

    def additive(self) -> tuple:
        node = self.term()
        while self.is_op("+", "-"):
            op = self.take()[1]
            node = ("bin", op, node, self.term())
        return node

    def term(self) -> tuple:
        node = self.power()
        while self.is_op("*", "/"):
            op = self.take()[1]
            node = ("bin", op, node, self.power())
        return node

    def power(self) -> tuple:
        node = self.unary()
        while self.is_op("^"):
            self.take()
            node = ("bin", "^", node, self.unary())
        return node

    def unary(self) -> tuple:
        if self.is_op("-", "+"):
            op = self.take()[1]
            operand = self.unary()
            return ("neg", operand) if op == "-" else operand
        return self.primary()

    def primary(self) -> tuple:
        kind, value = self.take()
        if kind == "number":
            return ("num", float(value))
        if kind == "string":
            return ("str", value[1:-1].replace('""', '"'))
        if kind == "ref":
            sheet, _, cells = value.rpartition("!")
            return ("ref", sheet or None, cells.replace("$", ""))
        if kind == "name":
            return ("name", value)
        if kind == "func":
            args = []
            if not self.is_op(")"):
                args.append(self.comparison())
                while self.is_op(","):
                    self.take()
                    args.append(self.comparison())
            self.expect(")")
            return ("func", value.upper(), args)
        if kind == "op" and value == "(":
            node = self.comparison()
            self.expect(")")
            return node
        raise ValueError(f"unexpected token {value!r}")


def parse(formula: str) -> tuple:
    """The syntax tree of ``formula`` (with or without the leading ``=``)."""
    return _Parser(formula.removeprefix("=")).parse()


def _number(value: Any) -> float:
    if isinstance(value, XlError):
        raise value
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, int | float):
        return float(value)
    raise XlError("#VALUE!")


def _truth(value: Any) -> bool:
    if isinstance(value, XlError):
        raise value
    if value is None:
        return False
    if isinstance(value, bool | int | float):
        return bool(value)
    raise XlError("#VALUE!")


def _compare(op: str, left: Any, right: Any) -> bool:
    for side in (left, right):
        if isinstance(side, XlError):
            raise side
    if left is None:
        left = "" if isinstance(right, str) else 0.0
    if right is None:
        right = "" if isinstance(left, str) else 0.0

    def rank(x: Any) -> int:
        return 2 if isinstance(x, bool) else 1 if isinstance(x, str) else 0

    if rank(left) != rank(right):
        a, b = rank(left), rank(right)
    elif isinstance(left, str):
        a, b = left.lower(), right.lower()
    else:
        a, b = float(left), float(right)
    return {
        "=": a == b,
        "<>": a != b,
        "<": a < b,
        ">": a > b,
        "<=": a <= b,
        ">=": a >= b,
    }[op]


def _numbers(values: list[Any]) -> list[float]:
    """Numbers among range values: text, blanks and booleans are skipped."""
    out = []
    for value in values:
        if isinstance(value, XlError):
            raise value
        if isinstance(value, int | float) and not isinstance(value, bool):
            out.append(float(value))
    return out


def _quartile(values: list[float], quart: float) -> float:
    if not values:
        raise XlError("#NUM!")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * quart / 4
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


class Evaluator:
    """Evaluates cells of an openpyxl workbook loaded with ``data_only=False``."""

    def __init__(self, workbook: Any) -> None:
        self.wb = workbook
        self.names = {name: dn.attr_text for name, dn in workbook.defined_names.items()}
        self.overrides: dict[tuple[str, str], Any] = {}
        self.memo: dict[tuple[str, str], Any] = {}

    def set(self, sheet: str, coord: str, value: Any) -> None:
        """Replace a cell's content (an input) and forget every computed value."""
        self.overrides[(sheet, coord.replace("$", ""))] = value
        self.memo.clear()

    def set_name(self, name: str, value: Any) -> None:
        sheet, coord = self.names[name].split("!")
        self.set(sheet, coord, value)

    def name(self, name: str) -> Any:
        sheet, coord = self.names[name].split("!")
        return self.cell(sheet, coord)

    def cell(self, sheet: str, coord: str) -> Any:
        key = (sheet, coord.replace("$", ""))
        if key in self.memo:
            return self.memo[key]
        raw = self.overrides.get(key, self.wb[sheet][key[1]].value)
        if isinstance(raw, str) and raw.startswith("="):
            try:
                value = self._eval(parse(raw), sheet)
            except XlError as err:
                value = err
            if isinstance(value, _Range):
                value = XlError("#VALUE!")
        else:
            value = raw
        self.memo[key] = value
        return value

    def formula(self, sheet: str, coord: str) -> str | None:
        raw = self.wb[sheet][coord].value
        return raw if isinstance(raw, str) and raw.startswith("=") else None

    def _ref(self, sheet: str, cells: str) -> Any:
        if ":" not in cells:
            return self.cell(sheet, cells)
        min_col, min_row, max_col, max_row = range_boundaries(cells)
        return _Range(
            [
                [self.cell(sheet, f"{get_column_letter(c)}{r}") for c in range(min_col, max_col + 1)]
                for r in range(min_row, max_row + 1)
            ]
        )

    def _eval(self, node: tuple, sheet: str) -> Any:
        kind = node[0]
        if kind in ("num", "str"):
            return node[1]
        if kind == "ref":
            return self._ref(node[1] or sheet, node[2])
        if kind == "name":
            target = self.names.get(node[1])
            if target is None:
                raise XlError("#NAME?")
            ref_sheet, cells = target.split("!")
            return self._ref(ref_sheet, cells.replace("$", ""))
        if kind == "neg":
            return -_number(self._eval(node[1], sheet))
        if kind == "bin":
            a, b = _number(self._eval(node[2], sheet)), _number(self._eval(node[3], sheet))
            op = node[1]
            if op == "+":
                return a + b
            if op == "-":
                return a - b
            if op == "*":
                return a * b
            if op == "/":
                if b == 0:
                    raise XlError("#DIV/0!")
                return a / b
            if a < 0 and b != int(b):
                raise XlError("#NUM!")
            return a**b
        if kind == "cmp":
            return _compare(node[1], self._eval(node[2], sheet), self._eval(node[3], sheet))
        if kind == "cat":
            return f"{self._eval(node[1], sheet)}{self._eval(node[2], sheet)}"
        if kind == "func":
            return self._func(node[1], node[2], sheet)
        raise ValueError(f"unknown node {node!r}")

    def _values(self, args: list[tuple], sheet: str) -> list[Any]:
        out: list[Any] = []
        for arg in args:
            value = self._eval(arg, sheet)
            out.extend(value.flat() if isinstance(value, _Range) else [value])
        return out

    def _func(self, name: str, args: list[tuple], sheet: str) -> Any:
        if name == "IF":
            if _truth(self._eval(args[0], sheet)):
                return self._eval(args[1], sheet)
            return self._eval(args[2], sheet) if len(args) > 2 else False
        if name == "ISNUMBER":
            try:
                value = self._eval(args[0], sheet)
            except XlError:
                return False
            return isinstance(value, int | float) and not isinstance(value, bool)
        if name == "ISERROR":
            try:
                value = self._eval(args[0], sheet)
            except XlError:
                return True
            return isinstance(value, XlError)
        if name == "ROWS":
            value = self._eval(args[0], sheet)
            return float(len(value.rows)) if isinstance(value, _Range) else 1.0
        if name == "NA":
            raise XlError("#N/A")
        if name in ("AND", "OR"):
            truths = [_truth(v) for v in self._values(args, sheet) if not isinstance(v, str)]
            return all(truths) if name == "AND" else any(truths)
        if name == "SUM":
            total = 0.0
            for arg in args:
                value = self._eval(arg, sheet)
                total += sum(_numbers(value.flat())) if isinstance(value, _Range) else _number(value)
            return total
        if name == "SUMPRODUCT":
            # Text and blanks count as zero, as in Excel.
            ranges = [self._eval(arg, sheet).flat() for arg in args]
            total = 0.0
            for items in zip(*ranges, strict=True):
                product = 1.0
                for item in items:
                    product *= sum(_numbers([item]))
                total += product
            return total
        if name in ("SUMIF", "COUNTIF"):
            values = self._eval(args[0], sheet).flat()
            criteria = self._eval(args[1], sheet)
            match = re.fullmatch(r"(<=|>=|<>|<|>|=)?(.*)", str(criteria))
            op, bound = match.group(1) or "=", float(match.group(2))
            # Both skip error cells in the range rather than returning the error, and a
            # numeric criterion matches numbers only.
            kept = [x for x in values if not isinstance(x, XlError)]
            hits = [x for x in _numbers(kept) if _compare(op, x, bound)]
            return sum(hits) if name == "SUMIF" else float(len(hits))
        if name == "COUNT":
            return float(len(_numbers(self._values(args, sheet))))
        if name == "MEDIAN":
            numbers = _numbers(self._values(args, sheet))
            if not numbers:
                raise XlError("#NUM!")
            return statistics.median(numbers)
        if name == "QUARTILE":
            numbers = _numbers(self._eval(args[0], sheet).flat())
            return _quartile(numbers, _number(self._eval(args[1], sheet)))
        if name in ("MIN", "MAX"):
            numbers = _numbers(self._values(args, sheet))
            return (min if name == "MIN" else max)(numbers) if numbers else 0.0
        if name == "ABS":
            return abs(_number(self._eval(args[0], sheet)))
        if name == "INDEX":
            rng = self._eval(args[0], sheet)
            i = int(_number(self._eval(args[1], sheet)))
            if len(args) > 2:
                j = int(_number(self._eval(args[2], sheet)))
                return rng.rows[i - 1][j - 1]
            if len(rng.rows) == 1:
                return rng.rows[0][i - 1]
            return rng.rows[i - 1][0]
        if name == "MATCH":
            target = self._eval(args[0], sheet)
            for k, value in enumerate(self._eval(args[1], sheet).flat(), start=1):
                if value is not None and _compare("=", value, target):
                    return float(k)
            raise XlError("#N/A")
        raise ValueError(f"function {name} is not supported by the test evaluator")
