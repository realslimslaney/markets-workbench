"""Shared plumbing for the data modules.

Each domain module keeps its own throttle instance, in-process memo, and thin module-level
wrappers (``_get_json``, ``_cached``, ``_to_float``, ...) so tests can stub per-module;
the mechanics live here once.
"""

from __future__ import annotations

import json
import logging
import random
import time
from datetime import date, datetime, timedelta
from typing import Callable

import polars as pl

from markets_workbench import utils

logger = logging.getLogger(__name__)

RETRY_STATUSES = {429, 500, 502, 503, 504}


class Throttle:
    """Callable min-interval gate: calling the instance sleeps just enough to keep
    successive calls at least ``min_interval`` seconds apart."""

    def __init__(self, min_interval: float = 0.25) -> None:
        self.min_interval = min_interval
        self._last_request_at = 0.0

    def __call__(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            time.sleep(wait)
        self._last_request_at = time.monotonic()


def _get_with_retry(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    max_attempts: int = 4,
    throttle: Callable[[], None] | None = None,
    label: str = "Request",
):
    """GET with throttling and capped backoff; returns the successful response. Raises on
    failure.

    4xx/5xx errors are re-raised as RuntimeError built from the bare ``url`` (never the
    assembled query string), so an ``api_key`` param can't leak into warning logs.
    Connection errors are retried like retryable statuses (some providers drop
    connections intermittently); the last one is re-raised the same way, because a
    requests error's own text carries the full URL, query string included.
    """
    import requests

    last_status: int | None = None
    for attempt in range(max_attempts):
        if throttle is not None:
            throttle()
        try:
            response = requests.get(url, params=params, headers=headers, timeout=(5, 30))
        except requests.RequestException as exc:
            if attempt < max_attempts - 1:
                time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
                continue
            # ``from None``: the chained original would print the key-bearing URL too.
            raise RuntimeError(
                f"{label} failed after {max_attempts} attempts ({type(exc).__name__}): {url}"
            ) from None
        if response.status_code in RETRY_STATUSES:
            last_status = response.status_code
            if attempt < max_attempts - 1:
                time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
            continue
        if response.status_code >= 400:
            raise RuntimeError(f"{label} failed with HTTP {response.status_code}: {url}")
        return response
    detail = f" (last HTTP {last_status})" if last_status is not None else ""
    raise RuntimeError(f"{label} failed after {max_attempts} attempts{detail}: {url}")


def get_json(
    url: str,
    *,
    params: dict | None = None,
    max_attempts: int = 4,
    throttle: Callable[[], None] | None = None,
    label: str = "Request",
) -> dict:
    """GET a JSON document with throttling and capped backoff. Raises on failure (see
    :func:`_get_with_retry` for the retry and error-message rules)."""
    response = _get_with_retry(
        url, params=params, max_attempts=max_attempts, throttle=throttle, label=label
    )
    return response.json()


def get_bytes(
    url: str,
    *,
    headers: dict | None = None,
    max_attempts: int = 4,
    throttle: Callable[[], None] | None = None,
    label: str = "Download",
) -> bytes:
    """GET a binary document (an Excel workbook, a PDF) with the same throttling, backoff,
    and error rules as :func:`get_json`. Raises on failure."""
    response = _get_with_retry(
        url, headers=headers, max_attempts=max_attempts, throttle=throttle, label=label
    )
    return response.content


def cached_fetch(
    domain: str, name: str, ttl: timedelta, fetch: Callable[[], list | dict], memo: dict
):
    """Fetch-through cache: in-process ``memo``, then ``.data/<domain>/<name>.json`` disk
    cache honoring ``ttl``, then ``fetch()``. A stale disk copy is served as a last resort
    when the fetch fails. Returns None when nothing is obtainable (callers degrade)."""
    if name in memo:
        return memo[name]

    cache_path = utils.get_project_root() / ".data" / domain / f"{name}.json"
    stale = None
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if age < ttl:
                memo[name] = cached
                return cached
            stale = cached
    except Exception as exc:
        logger.warning(f"Could not read {domain} disk cache {name}: {exc}")

    try:
        fresh = fetch()
    except Exception as exc:
        logger.warning(f"{domain} fetch failed for {name}: {exc}")
        if stale is not None:
            logger.warning(f"Serving stale disk cache for {name}")
            memo[name] = stale
        return stale

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(fresh), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Could not write {domain} disk cache {name}: {exc}")
    memo[name] = fresh
    return fresh


def cached_download(
    domain: str,
    filename: str,
    ttl: timedelta | None,
    fetch: Callable[[], bytes],
    memo: dict,
) -> bytes | None:
    """Binary twin of :func:`cached_fetch` for files such as Excel workbooks: in-process
    ``memo``, then ``.data/<domain>/<filename>`` honoring ``ttl`` (``None`` never expires,
    for documents that do not change once published), then ``fetch()``. A stale disk copy
    is served as a last resort when the fetch fails. Returns None when nothing is
    obtainable (callers degrade)."""
    if filename in memo:
        return memo[filename]

    cache_path = utils.get_project_root() / ".data" / domain / filename
    stale = None
    try:
        if cache_path.exists():
            cached = cache_path.read_bytes()
            age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if cached and (ttl is None or age < ttl):
                memo[filename] = cached
                return cached
            stale = cached or None
    except Exception as exc:
        logger.warning(f"Could not read {domain} disk cache {filename}: {exc}")

    try:
        fresh = fetch()
    except Exception as exc:
        logger.warning(f"{domain} download failed for {filename}: {exc}")
        if stale is not None:
            logger.warning(f"Serving stale disk cache for {filename}")
            memo[filename] = stale
        return stale

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(fresh)
    except Exception as exc:
        logger.warning(f"Could not write {domain} disk cache {filename}: {exc}")
    memo[filename] = fresh
    return fresh


def to_float(value) -> float | None:
    """None for the null encodings seen across FiscalData/EIA/FRED/Census ("null", FRED's
    ".", EIA's withheld "W", "NA", "--", ...); strips thousands separators."""
    if value is None or value in (".", "", "null", "NA", "N/A", "--", "W"):
        return None
    try:
        return float(str(value).replace(",", ""))
    except (TypeError, ValueError):
        return None


def to_date(value) -> date | None:
    try:
        return date.fromisoformat(str(value).strip())
    except (TypeError, ValueError):
        return None


def load_vendored_csv(domain: str, filename: str, schema: dict[str, pl.DataType]) -> pl.DataFrame:
    """A committed CSV from ``data/<domain>/`` selected to ``schema``'s columns; empty
    typed frame (with a warning) when the file is missing or unreadable."""
    path = utils.get_project_root() / "data" / domain / filename
    if not path.exists():
        logger.warning(f"Vendored {domain} data missing: {path}")
        return pl.DataFrame(schema=schema)
    try:
        return pl.read_csv(path, schema_overrides=schema).select(schema.keys())
    except Exception as exc:
        logger.warning(f"Could not read vendored {domain} data {filename}: {exc}")
        return pl.DataFrame(schema=schema)
