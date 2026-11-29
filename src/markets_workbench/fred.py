"""FRED client: series observations from the official API, cached on disk.

FRED (Federal Reserve Economic Data, Federal Reserve Bank of St. Louis) is read through the
official REST API (``api.stlouisfed.org``, free key, ``FRED_API_KEY`` environment variable
or ``.env``). The callers are the Treasury curve and rating-index spreads of
:mod:`markets_workbench.fixed_income.curve` (and through it the Options page) and the bond
inputs of :mod:`markets_workbench.fixed_income.data_inputs`.

:func:`get_fred_series` degrades to the empty typed frame when the network fails **or when
``FRED_API_KEY`` is unset**, so a flaky endpoint or a missing key never breaks a page.
JSON parsing is split into pure ``_fred_*`` helpers that are unit-testable with synthetic
input. Responses are memoized in-process and cached on disk under ``.data/fred/`` with a
24-hour TTL.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import polars as pl

from markets_workbench import datasource, utils

logger = logging.getLogger(__name__)

_FRED_API_URL = "https://api.stlouisfed.org/fred/series/observations"
#: ``.data/<folder>/`` of the disk cache.
_CACHE_DOMAIN = "fred"

_MIN_REQUEST_INTERVAL = 0.25  # seconds between requests
_FRED_TTL = timedelta(hours=24)

FRED_SERIES_SCHEMA: dict[str, pl.DataType] = {
    "date": pl.Date,
    "series": pl.Utf8,
    "value": pl.Float64,
}

_RECORDS_MEMO: dict[str, list | dict] = {}
_MISSING_KEY_LOGGED = False


# ------------------------------------------------- HTTP / cache (shared in datasource)


_throttle = datasource.Throttle(_MIN_REQUEST_INTERVAL)


def _get_json(url: str, *, params: dict | None = None, max_attempts: int = 4) -> dict:
    """Key-safe JSON GET (4xx/5xx re-raised without the query string, so ``api_key``
    can't leak into warning logs); see :func:`datasource.get_json`."""
    return datasource.get_json(
        url, params=params, max_attempts=max_attempts, throttle=_throttle, label="FRED request"
    )


def _api_key() -> str | None:
    """``FRED_API_KEY`` from the env / ``.env`` ("" counts as unset; absence logged once)."""
    global _MISSING_KEY_LOGGED
    key = utils.get_env("FRED_API_KEY")
    if not key:
        if not _MISSING_KEY_LOGGED:
            _MISSING_KEY_LOGGED = True
            logger.warning(
                "FRED_API_KEY is not set; the Treasury curve and spreads will be skipped "
                "(free key: https://fred.stlouisfed.org/docs/api/api_key.html)"
            )
        return None
    return key


def _fetch_observations(series_id: str) -> list[dict]:
    """All observations for one FRED series via ``series/observations``. Raises on failure
    (including a missing API key, so ``_cached`` degrades, serving a stale disk copy if
    one exists, without touching the network). No paging needed: the endpoint returns up
    to 100,000 observations per request and the longest series here (DGS10 daily) is ~16k.
    """
    key = _api_key()
    if key is None:
        raise RuntimeError("FRED_API_KEY is not set")
    payload = _get_json(
        _FRED_API_URL,
        params={"series_id": series_id, "api_key": key, "file_type": "json"},
    )
    return _fred_observations_to_records(payload)


def _cached(name: str, ttl: timedelta, fetch):
    """Fetch-through ``.data/fred/`` cache; see :func:`datasource.cached_fetch`."""
    return datasource.cached_fetch(_CACHE_DOMAIN, name, ttl, fetch, _RECORDS_MEMO)


# ------------------------------------------------------------------- parsing (pure)


_to_float = datasource.to_float
_to_date = datasource.to_date


def _fred_observations_to_records(payload: dict) -> list[dict]:
    """FRED ``series/observations`` JSON -> [{date, value}].

    Each observation is ``{"date": "YYYY-MM-DD", "value": "...", ...realtime fields}``;
    "." marks a missing value. Malformed dates are skipped.
    """
    records = []
    for obs in payload.get("observations") or []:
        record_date = _to_date(obs.get("date"))
        if record_date is None:
            continue
        records.append({"date": record_date.isoformat(), "value": _to_float(obs.get("value"))})
    return records


def _fred_records_to_frame(records: list[dict], series_id: str) -> pl.DataFrame:
    rows = [
        {"date": _to_date(r.get("date")), "series": series_id, "value": r.get("value")}
        for r in records
    ]
    rows = [r for r in rows if r["date"] is not None]
    if not rows:
        return pl.DataFrame(schema=FRED_SERIES_SCHEMA)
    return pl.DataFrame(rows, schema=FRED_SERIES_SCHEMA).sort("date")


# ---------------------------------------------------------------- public (network)


def forget_fred_series(series_ids: list[str]) -> None:
    """Drop only selected in-process observations so the next read rechecks disk TTL."""
    for series_id in series_ids:
        _RECORDS_MEMO.pop(f"fred_{series_id}", None)


def get_fred_series(series_ids: list[str]) -> pl.DataFrame:
    """Tidy long frame [date, series, value] for the given FRED series ids.

    Each series is fetched from the official FRED API (requires ``FRED_API_KEY``) and
    cached once per 24h. Any series that fails contributes no rows (the frame still
    returns the rest); an all-fail result, including a missing key with no disk cache,
    is the empty typed frame.
    """
    frames = []
    for series_id in series_ids:
        records = _cached(
            f"fred_{series_id}",
            _FRED_TTL,
            lambda sid=series_id: _fetch_observations(sid),
        )
        frames.append(_fred_records_to_frame(records or [], series_id))
    frames = [f for f in frames if not f.is_empty()]
    if not frames:
        return pl.DataFrame(schema=FRED_SERIES_SCHEMA)
    return pl.concat(frames).sort("series", "date")
