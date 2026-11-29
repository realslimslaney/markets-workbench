"""``just doctor``: which keys are set, what each one unlocks, and whether they work.

Offline by default: it only reads the environment and ``.env``. ``--online`` also makes one
free call per service (the SEC ticker map, one FRED observation, Databento's list of
datasets, which is not billed). It never requests prices or chains and never prints a
secret.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from markets_workbench import databento_prices, settings, utils
from markets_workbench.options import schwab


@dataclass(frozen=True)
class Check:
    name: str
    status: str  # "ok", "missing", "warn" or "fail"
    detail: str
    unlocks: str


def _mask(value: str) -> str:
    """Never any character of a secret: only that it is set and how long it is."""
    return f"set ({len(value)} characters)"


def offline_checks(env: Callable[[str], str | None] = utils.get_env) -> list[Check]:
    """One row per key, from the environment and ``.env`` only."""
    checks = []
    agent = env("SEC_EDGAR_USER_AGENT") or ""
    if not agent:
        checks.append(Check("SEC_EDGAR_USER_AGENT", "missing",
                            "set it to a name and a contact email, as SEC asks",
                            "Start page and filings (SEC EDGAR)"))  # fmt: skip
    elif "@" not in agent:
        checks.append(Check("SEC_EDGAR_USER_AGENT", "warn", "no contact email in it",
                            "Start page and filings (SEC EDGAR)"))  # fmt: skip
    else:
        checks.append(
            Check("SEC_EDGAR_USER_AGENT", "ok", "set", "Start page and filings (SEC EDGAR)")
        )
    fred_key = env("FRED_API_KEY") or ""
    checks.append(Check(
        "FRED_API_KEY", "ok" if fred_key else "missing",
        _mask(fred_key) if fred_key else "free key; without it rates fall back to flat defaults",
        "risk-free rate, Treasury curve, credit spreads (FRED)",
    ))  # fmt: skip
    databento_key = env("DATABENTO_API_KEY") or ""
    try:  # the same reader the purchase guard uses, so .env counts here too
        budget_text = f"daily budget ${databento_prices.daily_budget():.2f}"
    except ValueError as exc:
        budget_text = str(exc)
    if databento_key:
        try:
            budget_text += f", spent today ${databento_prices._spent_today():.2f}"
        except Exception:
            pass
    checks.append(Check(
        "DATABENTO_API_KEY", "ok" if databento_key else "missing",
        f"{_mask(databento_key)}; {budget_text}" if databento_key
        else "optional; new accounts get free credit",
        "Databento prices and OPRA option chains (optional)",
    ))  # fmt: skip
    app_key, secret = env(schwab.APP_KEY_ENV) or "", env(schwab.APP_SECRET_ENV) or ""
    if not (app_key and secret):
        checks.append(Check("SCHWAB_APP_KEY / SECRET", "missing", "optional",
                            "Schwab option chains (optional)"))  # fmt: skip
    else:
        age = schwab.token_age_seconds()
        if age is None:
            detail, status = "keys set; run `just schwab-login` for a token", "warn"
        elif age >= schwab.MAX_TOKEN_AGE_SECONDS:
            detail, status = "token expired; run `just schwab-login` again", "warn"
        else:
            detail, status = f"token {age / 86400:.1f} days old", "ok"
        checks.append(Check("SCHWAB_APP_KEY / SECRET", status, detail,
                            "Schwab option chains (optional)"))  # fmt: skip
    checks.append(Check("yfinance", "ok", "no key needed", "prices, dividends, option chains"))
    return checks


def online_checks() -> list[Check]:
    """One free call per configured service; a failure is reported, never raised."""
    from markets_workbench import fred, sec_edgar

    results = []
    try:
        count = len(sec_edgar.get_cik_map())
    except Exception as exc:  # network, user agent refused
        results.append(Check("SEC EDGAR", "fail", str(exc)[:120], ""))
    else:
        detail = (
            f"{count:,} tickers mapped"
            if count
            else "no ticker map returned; check the network and SEC_EDGAR_USER_AGENT"
        )
        results.append(Check("SEC EDGAR", "ok" if count else "fail", detail, ""))
    if utils.get_env("FRED_API_KEY"):
        from markets_workbench.equity import start

        # The same reader the Start page uses: the last non-null value, never a raise.
        rate, observed = start.risk_free_rate(fred.get_fred_series)
        if observed is None:
            results.append(Check("FRED", "fail", "no observations returned; check the key", ""))
        else:
            results.append(Check("FRED", "ok", f"10-year Treasury {rate:.2%} on {observed}", ""))
    if utils.get_env("DATABENTO_API_KEY"):
        try:
            datasets = databento_prices._get_client().metadata.list_datasets()
            results.append(
                Check("Databento", "ok", f"{len(datasets)} datasets visible (free call)", "")
            )
        except Exception as exc:
            results.append(Check("Databento", "fail", str(exc)[:120], ""))
    return results


def report(*, online: bool = False) -> tuple[list[str], int]:
    """The printed lines and the exit code (1 when an online check fails)."""
    lines = [
        f"Project root: {utils.get_project_root()}",
        f"Workspace:    {settings.workspace_dir()}",
        f"Demo mode:    {'on' if settings.demo_enabled() else 'off'}",
        "",
    ]
    checks = offline_checks()
    remote = online_checks() if online else []
    width = max((len(c.name) for c in [*checks, *remote]), default=0) + 2
    for check in checks:
        lines.append(f"[{check.status:>7}] {check.name:<{width}} {check.detail}")
        lines.append(f"{'':10}{'':<{width}} unlocks: {check.unlocks}")
    if remote:
        lines.append("")
    for check in remote:
        lines.append(f"[{check.status:>7}] {check.name:<{width}} {check.detail}")
    code = int(any(check.status == "fail" for check in remote))
    lines += ["", "Key setup: docs/how-to/get-api-keys.md"]
    return lines, code
