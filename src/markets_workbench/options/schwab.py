"""Option chains from the Schwab Trader API through schwab-py (network).

Setup, once (see ``docs/how-to/get-api-keys.md``):

1. Register an app at https://developer.schwab.com with the "Market Data Production"
   product and a callback URL such as ``https://127.0.0.1:8182``. Approval takes days.
2. Put ``SCHWAB_APP_KEY``, ``SCHWAB_APP_SECRET`` and ``SCHWAB_CALLBACK_URL`` in ``.env``.
3. Run ``just schwab-login``: a browser sign-in writes the token to
   ``.data/schwab/token.json`` (gitignored).

schwab-py is the optional ``schwab`` extra (``just setup --extra schwab``; ``just
schwab-login`` includes it). Schwab's refresh token lasts seven
days, after which the login has to run again. :func:`client` never opens a browser: missing
credentials, a missing or expired token, or a missing package raise
:class:`SchwabAuthNeeded`, which the page reports with the fix.

Schwab returns its own volatility and greeks for each contract; :func:`parse_chain` keeps
them as the ``source_*`` columns for comparison with ours.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from markets_workbench import utils
from markets_workbench.options.snapshot import ChainSnapshot, ChainUnavailable, finish, finite

if TYPE_CHECKING:  # schwab-py is the optional `schwab` extra
    from schwab.client import Client

APP_KEY_ENV = "SCHWAB_APP_KEY"
APP_SECRET_ENV = "SCHWAB_APP_SECRET"  # pragma: allowlist secret
CALLBACK_ENV = "SCHWAB_CALLBACK_URL"
DEFAULT_CALLBACK = "https://127.0.0.1:8182"
#: Schwab expires the refresh token after seven days; refuse a little before that.
MAX_TOKEN_AGE_SECONDS = 6.5 * 24 * 3600
LOGIN_HINT = "Run `just schwab-login` to sign in to Schwab (the token lasts seven days)."
#: Schwab marks a missing number with -999.
_MISSING = -999.0
#: Flags that mark a contract with a deliverable other than 100 shares (adjusted after a
#: corporate action) or a mini contract. Schwab's field names are not documented
#: consistently, so both spellings are checked; the request itself asks for standard
#: contracts only (:func:`chain`).
_NOT_STANDARD = ("nonStandard", "isNonStandard", "mini", "isMini")


class SchwabAuthNeeded(RuntimeError):
    """No usable Schwab credentials, token or client package on this machine."""


def token_path() -> Path:
    """Where ``just schwab-login`` saves the token (gitignored ``.data/schwab/``)."""
    return utils.get_project_root() / ".data" / "schwab" / "token.json"


def _credentials() -> tuple[str, str]:
    key, secret = utils.get_env(APP_KEY_ENV), utils.get_env(APP_SECRET_ENV)
    if not key or not secret:
        raise SchwabAuthNeeded(
            f"{APP_KEY_ENV} and {APP_SECRET_ENV} are not set. Register an app at "
            "developer.schwab.com, add both to .env, then run `just schwab-login`."
        )
    return key, secret


def _auth():
    try:
        from schwab import auth
    except ImportError as exc:
        raise SchwabAuthNeeded(
            "schwab-py is not installed: run `just setup --extra schwab`, then restart the workbench."
        ) from exc
    return auth


def token_age_seconds(path: Path | None = None) -> float | None:
    """Seconds since the saved token was first created, or None when there is none.

    schwab-py stores ``{"creation_timestamp": ..., "token": {...}}``; the creation time
    does not move when the access token refreshes, so it dates the refresh token.
    """
    try:
        data = json.loads((path or token_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    created = data.get("creation_timestamp") if isinstance(data, dict) else None
    return time.time() - created if isinstance(created, (int, float)) else None


def client(path: Path | None = None) -> Client:
    """A schwab-py client from the saved token; it refreshes the access token as needed.

    Raises :class:`SchwabAuthNeeded` when the credentials, the token or schwab-py are
    missing, or the token is older than :data:`MAX_TOKEN_AGE_SECONDS`.
    """
    key, secret = _credentials()
    path = path or token_path()
    age = token_age_seconds(path)
    if age is None:
        raise SchwabAuthNeeded(f"No Schwab token at {path}. {LOGIN_HINT}")
    if age >= MAX_TOKEN_AGE_SECONDS:
        raise SchwabAuthNeeded(f"The Schwab token is {age / 86400:.1f} days old. {LOGIN_HINT}")
    _owner_only(path)  # also tightens a token saved before this check existed
    return _auth().client_from_token_file(str(path), key, secret)


def login(path: Path | None = None) -> Path:
    """Run schwab-py's browser login once and save the token (interactive)."""
    key, secret = _credentials()
    path = path or token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    callback = utils.get_env(CALLBACK_ENV) or DEFAULT_CALLBACK
    # Files the login creates are the owner's alone from the start (POSIX), with no moment
    # in which another user could read the new token.
    # schwab-py rewrites an existing token in place, which keeps its mode, so a token saved
    # before this check is restricted first; the finally covers a login that fails after
    # writing.
    previous = os.umask(0o077)
    try:
        if path.exists():
            _owner_only(path)
        _auth().client_from_login_flow(key, secret, callback, str(path))
    finally:
        os.umask(previous)
        if path.exists():
            _owner_only(path)
    return path


def _owner_only(path: Path) -> None:
    """Let only the owner read the token file, and its folder when it is the default one.

    schwab-py writes the token with the process's default permissions, which on a shared
    macOS or Linux machine can let other users read a seven-day refresh token. A refresh
    rewrites the file in place and keeps its mode, so restricting it here covers refreshes
    too. A token kept elsewhere leaves its folder alone, since that folder may be shared. On
    Windows chmod only sets the read-only flag, and the folder's own permissions apply.
    """
    if path.parent == token_path().parent:
        with contextlib.suppress(OSError):
            path.parent.chmod(0o700)
    with contextlib.suppress(OSError):
        path.chmod(0o600)


def _number(value) -> float | None:
    out = finite(value)
    return None if out is None or out <= _MISSING else out


def parse_chain(payload: dict, ticker: str) -> tuple[list[dict], float | None]:
    """Flatten a ``/marketdata/v1/chains`` response into chain rows and the underlying
    price (pure).

    Schwab quotes volatility in percent; it becomes a decimal here. Its greeks are already
    per day (theta) and per point (vega, rho), the units of
    :mod:`markets_workbench.options.pricing`. Mini and non-standard contracts are dropped,
    so each expiry, strike and side is one standard contract.
    """
    if payload.get("status") == "FAILED":
        return [], None
    rows: list[dict] = []
    for key, right in (("callExpDateMap", "call"), ("putExpDateMap", "put")):
        for exp_key, strikes in (payload.get(key) or {}).items():
            expiry = date.fromisoformat(exp_key.split(":")[0])
            for c in (contract for contracts in strikes.values() for contract in contracts):
                if any(c.get(flag) for flag in _NOT_STANDARD):
                    continue
                stamp = c.get("quoteTimeInLong") or c.get("tradeTimeInLong")
                vol = _number(c.get("volatility"))
                rows.append(
                    {
                        "ticker": ticker,
                        "expiry": expiry,
                        "strike": finite(c.get("strikePrice")),
                        "right": right,
                        "contract": c.get("symbol"),
                        "bid": finite(c.get("bid")),
                        "ask": finite(c.get("ask")),
                        "last": finite(c.get("last")),
                        "volume": finite(c.get("totalVolume")),
                        "open_interest": finite(c.get("openInterest")),
                        "source_iv": None if vol is None else vol / 100,
                        "source_delta": _number(c.get("delta")),
                        "source_gamma": _number(c.get("gamma")),
                        "source_theta": _number(c.get("theta")),
                        "source_vega": _number(c.get("vega")),
                        "source_rho": _number(c.get("rho")),
                        "quote_time": datetime.fromtimestamp(stamp / 1000, tz=UTC) if stamp else None,
                        "source": "schwab",
                    }
                )
    quote = payload.get("underlying") or {}
    underlying = (
        finite(quote.get("last"))
        or finite(quote.get("mark"))
        or finite(payload.get("underlyingPrice"))
    )
    return rows, underlying


def chain(ticker: str, *, schwab_client=None) -> ChainSnapshot:
    """The full chain of ``ticker``, every strike and expiry.

    ``schwab_client`` defaults to :func:`client`. Only standard contracts are requested
    (``optionType=S``). An HTTP 401 means the token was revoked or expired early and raises
    :class:`SchwabAuthNeeded`; other HTTP errors propagate.
    """
    ticker = ticker.strip().upper()
    started = time.perf_counter()
    schwab_client = schwab_client or client()
    response = schwab_client.get_option_chain(
        ticker,
        include_underlying_quote=True,
        option_type=schwab_client.Options.Type.STANDARD,
    )
    if response.status_code == 401:
        raise SchwabAuthNeeded(f"Schwab refused the token (HTTP 401). {LOGIN_HINT}")
    response.raise_for_status()
    rows, underlying = parse_chain(response.json(), ticker)
    if not rows:
        raise ChainUnavailable(f"No listed options for {ticker} at Schwab.")
    if underlying is None:
        raise RuntimeError(f"Schwab returned no underlying price for {ticker}.")
    return finish(ticker, rows, underlying, started, "schwab")
