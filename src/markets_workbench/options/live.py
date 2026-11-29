"""Small pure helpers for following a chain live: the watch list in
``workspace/options.toml``, market hours, data age and the status line.

Times follow :mod:`markets_workbench.options.pricing`: aware datetimes as given, naive ones
read as UTC; everything shown is Eastern.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from datetime import datetime, time
from pathlib import Path

from markets_workbench.options.pricing import EASTERN, as_utc
from markets_workbench.options.snapshot import ChainSnapshot

OPEN, CLOSE = time(9, 30), time(16, 0)
#: Auto refresh choices on the page, in minutes.
REFRESH_MINUTES = (1, 5, 15)
#: The group a flat ``tickers = [...]`` list (the older layout) is read into.
DEFAULT_GROUP = "Watch list"


class WatchListError(ValueError):
    """``options.toml`` holds something the watch list cannot use; the message names it."""


def _default_groups() -> dict[str, tuple[str, ...]]:
    return {DEFAULT_GROUP: ("SPY",)}


@dataclass(frozen=True)
class WatchList:
    """``options.toml``: the tickers offered on the page in named groups, the page's
    default, an ``email`` ticker list (read for compatibility, unused here), a note per
    ticker, and each ticker's continuous dividend yield (zero unless set), the yield the
    saved history prices with."""

    groups: dict[str, tuple[str, ...]] = field(default_factory=_default_groups)
    default: str = "SPY"
    email: tuple[str, ...] = ("SPY",)
    notes: dict[str, str] = field(default_factory=dict)
    dividend_yield: dict[str, float] = field(default_factory=dict)

    @property
    def tickers(self) -> tuple[str, ...]:
        """Every ticker of every group, once, in group order."""
        return tuple(dict.fromkeys(t for members in self.groups.values() for t in members))

    def group_of(self, ticker: str) -> str | None:
        """The first group holding ``ticker``, or None."""
        ticker = ticker.strip().upper()
        return next((name for name, members in self.groups.items() if ticker in members), None)

    def with_group(self, name: str, tickers: list[str], *, position: int | None = None) -> WatchList:
        """A copy with group ``name`` set to ``tickers`` (upper-cased, without repeats),
        placed at ``position`` among the groups (default: last); unchanged when
        ``tickers`` is empty."""
        members = tuple(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
        if not members:
            return self
        others = [(n, m) for n, m in self.groups.items() if n != name]
        at = len(others) if position is None else max(0, min(position, len(others)))
        return replace(self, groups=dict([*others[:at], (name, members), *others[at:]]))

    def yield_for(self, ticker: str) -> float:
        return self.dividend_yield.get(ticker.strip().upper(), 0.0)

    def has_yield(self, ticker: str) -> bool:
        """Whether ``options.toml`` sets a dividend yield for ``ticker``."""
        return ticker.strip().upper() in self.dividend_yield


def _tickers(value, where: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or not all(isinstance(t, str) for t in value):
        raise WatchListError(f"options.toml: {where} must be a list of ticker strings")
    return tuple(dict.fromkeys(t.strip().upper() for t in value if t.strip()))


def _by_ticker(table, where: str, prefix: str = "") -> dict[str, object]:
    """A ``[notes]`` or ``[dividend_yield]`` table keyed by upper-case ticker. TOML reads an
    unquoted dotted key (``BRK.B = 0.01``) as a nested table; it is joined back here."""
    if table is None:
        return {}
    if not isinstance(table, dict):
        raise WatchListError(f"options.toml: [{where}] must be a table")
    out: dict[str, object] = {}
    for key, value in table.items():
        name = f"{prefix}{key}".upper()
        if isinstance(value, dict):
            out.update(_by_ticker(value, where, f"{name}."))
        else:
            out[name] = value
    return out


def _yields(table) -> dict[str, float]:
    out = {}
    for ticker, value in _by_ticker(table, "dividend_yield").items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise WatchListError(
                f"options.toml: dividend_yield for {ticker} must be a number, not {value!r}"
            )
        out[ticker] = float(value)
    return out


def load_watch_list(path: Path) -> WatchList:
    """Read ``options.toml``; the defaults when the file is missing or lists no tickers.

    Tickers come from the ``[groups]`` table (group name to ticker list) or, in the older
    layout, a flat ``tickers`` list. Raises :class:`WatchListError`, naming the problem,
    when the file is not valid TOML or a value has the wrong type.
    """
    if not path.exists():
        return WatchList()
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as exc:
        raise WatchListError(f"options.toml is not valid TOML: {exc}") from exc
    if "groups" in data:
        if not isinstance(data["groups"], dict):
            raise WatchListError("options.toml: [groups] must be a table of ticker lists")
        groups = {str(n): _tickers(v, f"groups.{n}") for n, v in data["groups"].items()}
    else:
        groups = {DEFAULT_GROUP: _tickers(data.get("tickers"), "tickers")}
    groups = {name: members for name, members in groups.items() if members} or _default_groups()
    first = next(iter(groups.values()))[0]
    default = str(data.get("default") or first).strip().upper()
    if not any(default in members for members in groups.values()):
        name = next(iter(groups))
        groups[name] = (default, *groups[name])
    return WatchList(
        groups=groups,
        default=default,
        email=_tickers(data.get("email"), "email") or (default,),
        notes={k: str(v) for k, v in _by_ticker(data.get("notes"), "notes").items()},
        dividend_yield=_yields(data.get("dividend_yield")),
    )


def market_open(now: datetime) -> bool:
    """Regular US equity session, 9:30 to 16:00 Eastern on a weekday (holidays not known)."""
    local = as_utc(now).astimezone(EASTERN)
    return local.weekday() < 5 and OPEN <= local.time() < CLOSE


def age_text(seconds: float) -> str:
    """``42s``, ``3m 05s``, ``2h 04m``."""
    seconds = max(int(seconds), 0)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m {seconds % 60:02d}s"
    return f"{seconds // 3600}h {seconds % 3600 // 60:02d}m"


def eastern(moment: datetime | None, fmt: str = "%H:%M:%S") -> str:
    """``moment`` formatted in Eastern time; ``n/a`` for None."""
    return "n/a" if moment is None else as_utc(moment).astimezone(EASTERN).strftime(fmt)


def status_line(snapshot: ChainSnapshot, now: datetime) -> str:
    """When the data was loaded, how long that took, its age, and its newest quote."""
    quote = snapshot.latest_quote
    same_day = quote is not None and eastern(quote, "%Y-%m-%d") == eastern(
        snapshot.fetched_at, "%Y-%m-%d"
    )
    age = (as_utc(now) - as_utc(snapshot.fetched_at)).total_seconds()
    return (
        f"Data as of {eastern(snapshot.fetched_at, '%Y-%m-%d %H:%M:%S')} ET, loaded in "
        f"{snapshot.load_seconds:.1f} s, age {age_text(age)}. Source {snapshot.label} "
        f"({snapshot.delay_note}); latest quote "
        f"{eastern(quote, '%H:%M:%S' if same_day else '%Y-%m-%d %H:%M')} ET."
    )
