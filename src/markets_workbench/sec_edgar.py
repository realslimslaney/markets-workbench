"""SEC EDGAR client and fundamentals normalization.

Free, public-domain replacement for Yahoo Finance fundamentals: company profiles and
recent filings from the submissions API, financial-statement items from the XBRL
Company Facts API. Prices, dividends, and analyst data are out of scope by design.

Network functions degrade to empty typed frames / empty dicts (the repo pattern), and
the XBRL/submissions parsing is split into pure ``_*_to_*`` helpers so the tricky
quarterly math is unit-testable with synthetic JSON fixtures. SEC fair-access rules:
declared User-Agent, ~2 requests/second self-throttle (their cap is 10/s), retries with
backoff on 429/5xx. Fetched only during the server-side Quarto build (data.sec.gov has
no CORS; never proxy it to browsers).
"""

from __future__ import annotations

import json
import logging
import random
import re
import time
from datetime import date, datetime, timedelta

import polars as pl

# Module (not attribute) import: statements imports this module at top level too, and
# binding modules while deferring attribute access to runtime keeps the cycle legal.
from markets_workbench import datasource, statements, utils

logger = logging.getLogger(__name__)

#: SEC fair-access policy expects "app name contact@email" identification. The value is
#: deliberately NOT committed: set SEC_EDGAR_USER_AGENT in .env locally (gitignored)
#: and as a GitHub Actions secret in CI.
_UA_ENV_VAR = "SEC_EDGAR_USER_AGENT"
_FALLBACK_USER_AGENT = "markets-workbench (contact not configured)"

_CIK_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
_COMPANY_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
_FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/{taxonomy}/{tag}/{unit}/{period}.json"

_MIN_REQUEST_INTERVAL = 0.5  # seconds; ~2 req/s, well under SEC's 10/s cap
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_CIK_CACHE_TTL = timedelta(days=1)

#: Disk-cache TTLs for the two big per-CIK documents (``.data/edgar/``). Company facts
#: only change on periodic filings, so one fetch a day is plenty; submissions hold the
#: recent-filings list, which does move intra-day, so it refreshes on the evening
#: run too.
_FACTS_CACHE_TTL = timedelta(hours=12)
_SUBMISSIONS_CACHE_TTL = timedelta(hours=4)

#: XBRL frames (one document per tag x unit x calendar period, every filer) are cached
#: under ``.data/edgar/frames/`` via ``datasource.cached_fetch``. Callers pick the TTL per
#: period: closed periods are effectively immutable, the latest one still fills in.
_FRAMES_CACHE_DOMAIN = "edgar/frames"
_FRAMES_DEFAULT_TTL = timedelta(days=1)

#: Only facts filed in periodic reports (and amendments) are trusted for statements.
_ACCEPTED_FORMS = {"10-K", "10-Q", "10-K/A", "10-Q/A"}

#: Duration windows in days: a discrete fiscal quarter vs a full fiscal year.
_QUARTER_DAYS = (70, 100)
_ANNUAL_DAYS = (340, 380)

#: Canonical statement item -> ordered us-gaap tag aliases (first usable tag wins).
#: ``kind``: duration (income/cash flow) vs instant (balance sheet).
#: ``derivable``: whether missing quarters may be derived by subtraction (YTD diffs,
#: FY minus interim quarters). Diluted EPS is NOT derivable: per-period weighted share
#: counts make subtraction wrong, so absent quarters stay null.
#: ``negate``: XBRL reports capex as a positive outflow; the RAW_SCHEMA contract
#: (matching yfinance) is capex negative so FCF = OCF + capex downstream.
#: ``anchor`` (default True): whether a duration item's period ends define the set of
#: reporting periods kept. The growth-quality items below are ``anchor: False`` so a
#: tag some issuer files at an odd date can never push a real fiscal period out.
XBRL_ITEMS: dict[str, dict] = {
    "revenue": {
        # RevenuesNetOfInterestExpense is the headline top line for card issuers/banks
        # (AXP); only financials tag it, so it leads without affecting anyone else.
        "tags": [
            "RevenuesNetOfInterestExpense",
            "RevenueFromContractWithCustomerExcludingAssessedTax",
            "Revenues",
            "SalesRevenueNet",
            # Regulated utilities and independent power producers.
            "RegulatedAndUnregulatedOperatingRevenue",
        ],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "gross_profit": {
        "tags": ["GrossProfit"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "operating_income": {
        "tags": ["OperatingIncomeLoss"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "net_income": {
        # ProfitLoss needs a noncontrolling-interest adjustment, not a plain alias.
        # See _net_income_by_end for issuers using that tag.
        "tags": ["NetIncomeLoss"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "eps_diluted": {
        "tags": ["EarningsPerShareDiluted"],
        "kind": "duration",
        "unit": "USD/shares",
        "derivable": False,
        "negate": False,
    },
    "operating_cash_flow": {
        "tags": [
            "NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
    },
    "capex": {
        # GE tags "additions to PP&E" as PaymentsToAcquireProductiveAssets.
        "tags": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": True,
    },
    "cash": {
        "tags": [
            "CashAndCashEquivalentsAtCarryingValue",
            "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        ],
        "kind": "instant",
        "unit": "USD",
        "derivable": False,
        "negate": False,
    },
    # Growth-quality items (growth screen). Never anchors: see the ``anchor`` note above.
    "share_based_compensation": {
        "tags": ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
        "anchor": False,
    },
    "research_and_development": {
        "tags": [
            "ResearchAndDevelopmentExpense",
            "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
        ],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
        "anchor": False,
    },
    "depreciation_amortization": {
        "tags": [
            "DepreciationDepletionAndAmortization",
            "DepreciationAndAmortization",
            "DepreciationAmortizationAndAccretionNet",
        ],
        "kind": "duration",
        "unit": "USD",
        "derivable": True,
        "negate": False,
        "anchor": False,
    },
    "diluted_shares": {
        # Weighted averages cannot be differenced (same reason as diluted EPS).
        "tags": ["WeightedAverageNumberOfDilutedSharesOutstanding"],
        "kind": "duration",
        "unit": "shares",
        "derivable": False,
        "negate": False,
        "anchor": False,
    },
    "stockholders_equity": {
        "tags": [
            "StockholdersEquity",
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        ],
        "kind": "instant",
        "unit": "USD",
        "derivable": False,
        "negate": False,
    },
    "total_assets": {
        "tags": ["Assets"],
        "kind": "instant",
        "unit": "USD",
        "derivable": False,
        "negate": False,
    },
    # total_debt is a composite of instant tags; see _total_debt_by_end.
}

#: Total-debt derivation: prefer a combined tag; otherwise require noncurrent AND
#: current portions. Short-term borrowings are added only when the current portion
#: came from a long-term-debt tag (DebtCurrent already includes them).
_DEBT_COMBINED_TAGS = ["DebtLongtermAndShorttermCombinedAmount", "LongTermDebt"]
_DEBT_NONCURRENT_TAGS = ["LongTermDebtNoncurrent", "LongTermDebtAndCapitalLeaseObligations"]
_DEBT_CURRENT_LT_TAGS = ["LongTermDebtCurrent", "LongTermDebtAndCapitalLeaseObligationsCurrent"]
_DEBT_CURRENT_ALL_TAGS = ["DebtCurrent"]
_DEBT_SHORT_TAGS = ["ShortTermBorrowings", "CommercialPaper"]

#: One XBRL fact per (filer, tag, period) as served by the frames API. ``start`` is null
#: for instants; ``frame`` is the calendar-period label requested (CY2025Q3, CY2025,
#: CY2025Q3I). Frames carry no form/filed fields: breadth, not filing provenance.
FRAME_SCHEMA: dict[str, pl.DataType] = {
    "cik": pl.Utf8,
    "entity_name": pl.Utf8,
    "taxonomy": pl.Utf8,
    "tag": pl.Utf8,
    "unit": pl.Utf8,
    "frame": pl.Utf8,
    "start": pl.Date,
    "end": pl.Date,
    "val": pl.Float64,
    "accn": pl.Utf8,
}

_FORM_LABELS = {
    "8-K": "Current report",
    "10-Q": "Quarterly report",
    "10-K": "Annual report",
    "4": "Insider transaction",
}

FILINGS_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "form": pl.Utf8,
    "filed": pl.Date,
    "accession": pl.Utf8,
    "url": pl.Utf8,
    "label": pl.Utf8,
}

_last_request_at = 0.0
_CIK_MAP_MEMO: dict[str, str] = {}
_SUBMISSIONS_MEMO: dict[str, dict] = {}
_FACTS_MEMO: dict[str, dict] = {}
_FRAMES_MEMO: dict[str, dict] = {}


# --------------------------------------------------------------------------- HTTP


def _user_agent() -> str:
    ua = utils.get_env(_UA_ENV_VAR)
    if not ua:
        logger.warning(
            f"{_UA_ENV_VAR} is not set (.env locally, repo secret in CI); using a generic "
            "User-Agent. SEC fair-access policy expects an app name and contact email, "
            "and anonymous agents risk being blocked."
        )
        return _FALLBACK_USER_AGENT
    return ua


def _headers() -> dict[str, str]:
    return {
        "User-Agent": _user_agent(),
        "Accept-Encoding": "gzip, deflate",
    }


def _throttle() -> None:
    global _last_request_at
    wait = _MIN_REQUEST_INTERVAL - (time.monotonic() - _last_request_at)
    if wait > 0:
        time.sleep(wait)
    _last_request_at = time.monotonic()


def _get_json(url: str, *, max_attempts: int = 4) -> dict:
    """GET a JSON document from EDGAR with throttling and capped backoff. Raises on failure."""
    import requests

    for attempt in range(max_attempts):
        _throttle()
        response = requests.get(url, headers=_headers(), timeout=(5, 30))
        if response.status_code in _RETRY_STATUSES:
            if attempt < max_attempts - 1:
                time.sleep(min(2**attempt, 8) + random.uniform(0, 0.5))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"EDGAR request failed after {max_attempts} attempts: {url}")


# ------------------------------------------------------------------ CIK resolution


def get_cik_map() -> dict[str, str]:
    """Ticker -> zero-padded 10-digit CIK, from company_tickers.json.

    Cached in-process and on disk (``.data/edgar/company_tickers.json``, 1-day TTL).
    Returns {} on total failure.
    """
    if _CIK_MAP_MEMO:
        return _CIK_MAP_MEMO

    cache_path = utils.get_project_root() / ".data" / "edgar" / "company_tickers.json"
    raw = None
    try:
        if cache_path.exists():
            age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if age < _CIK_CACHE_TTL:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(f"Could not read CIK disk cache: {exc}")

    if raw is None:
        try:
            raw = _get_json(_CIK_MAP_URL)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
        except Exception as exc:
            logger.warning(f"Could not fetch SEC ticker/CIK map: {exc}")
            return {}

    try:
        _CIK_MAP_MEMO.update(
            {entry["ticker"].upper(): f"{int(entry['cik_str']):010d}" for entry in raw.values()}
        )
    except Exception as exc:
        logger.warning(f"Malformed SEC ticker/CIK map: {exc}")
    return _CIK_MAP_MEMO


def resolve_cik(ticker: str) -> str | None:
    """Zero-padded CIK for a ticker, or None if unmapped (indexes, crypto, ETFs)."""
    return get_cik_map().get(ticker.upper())


def _fetch_cached_document(
    kind: str, cik: str, url_template: str, ttl: timedelta, memo: dict[str, dict]
) -> dict:
    """Memo -> ``.data/edgar/<kind>_CIK<cik>.json`` disk cache (honoring ``ttl``) -> network.

    Same fetch-through shape as ``datasource.cached_fetch``, but keyed by CIK and with
    EDGAR's failure semantics: a failed fetch serves a stale disk copy when one exists,
    otherwise memoizes {} so a downed endpoint is hit at most once per build. These
    documents run to tens of MB for megacaps, so the disk layer is what lets a repeated
    run, or CI with ``.data/edgar`` restored from a cache, skip re-downloading every
    company's JSON.
    """
    if cik in memo:
        return memo[cik]

    cache_path = utils.get_project_root() / ".data" / "edgar" / f"{kind}_CIK{cik}.json"
    stale = None
    try:
        if cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            age = datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime)
            if age < ttl:
                memo[cik] = cached
                return cached
            stale = cached
    except Exception as exc:
        logger.warning(f"Could not read EDGAR {kind} disk cache for CIK {cik}: {exc}")

    try:
        fresh = _get_json(url_template.format(cik=cik))
    except Exception as exc:
        logger.warning(f"Could not fetch EDGAR {kind} for CIK {cik}: {exc}")
        if stale is not None:
            logger.warning(f"Serving stale EDGAR {kind} disk cache for CIK {cik}")
        memo[cik] = stale if stale is not None else {}
        return memo[cik]

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(fresh), encoding="utf-8")
    except Exception as exc:
        logger.warning(f"Could not write EDGAR {kind} disk cache for CIK {cik}: {exc}")
    memo[cik] = fresh
    return memo[cik]


class EdgarUnavailable(RuntimeError):
    """SEC EDGAR returned nothing for a CIK that should have a document.

    The fetchers here never raise: a failed fetch comes back as ``{}`` and then as a
    typed empty frame, so a caller that must tell an outage from a company with no
    data checks the document itself and raises this.
    """


def forget_cik(cik: str) -> None:
    """Drop a CIK's company facts and submissions from the in-process memos.

    The memos have no expiry: they serve one batch run, where each document is wanted
    once. A process that stays up (the workbench) calls this before a fetch it
    wants fresh, so the next :func:`fetch_company_facts` or :func:`fetch_submissions`
    goes back through the disk cache and its TTL, and retries the network after a failed
    fetch that was memoized as ``{}``.
    """
    _FACTS_MEMO.pop(cik, None)
    _SUBMISSIONS_MEMO.pop(cik, None)


def fetch_submissions(cik: str) -> dict:
    """Submissions JSON (profile + recent filings) for a CIK; {} on failure.

    Memoized per build and disk-cached (``_SUBMISSIONS_CACHE_TTL``).
    """
    return _fetch_cached_document(
        "submissions", cik, _SUBMISSIONS_URL, _SUBMISSIONS_CACHE_TTL, _SUBMISSIONS_MEMO
    )


def fetch_company_facts(cik: str) -> dict:
    """XBRL Company Facts JSON for a CIK; {} on failure.

    Memoized per build and disk-cached (``_FACTS_CACHE_TTL``).
    """
    return _fetch_cached_document("facts", cik, _COMPANY_FACTS_URL, _FACTS_CACHE_TTL, _FACTS_MEMO)


# ------------------------------------------------------- profiles & filings (pure)


def _profile_from_submissions(ticker: str, cik: str, submissions: dict) -> dict:
    exchanges = submissions.get("exchanges") or []
    return {
        "ticker": ticker,
        "cik": cik,
        "registrant_name": submissions.get("name"),
        "sic": submissions.get("sic"),
        "sic_description": submissions.get("sicDescription"),
        "exchange": exchanges[0] if exchanges else None,
        "fiscal_year_end": submissions.get("fiscalYearEnd"),
        "state_of_incorporation": submissions.get("stateOfIncorporation"),
    }


def _filing_url(cik: str, accession: str, primary_doc: str | None) -> str:
    cik_int = int(cik)
    accession_nodash = accession.replace("-", "")
    if primary_doc:
        return f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{primary_doc}"
    return (
        f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_nodash}/{accession}-index.htm"
    )


def _filings_from_submissions(
    ticker: str, cik: str, submissions: dict, *, forms: tuple[str, ...], limit: int
) -> pl.DataFrame:
    recent = (submissions.get("filings") or {}).get("recent") or {}
    rows = []
    for form, filed, accession, primary_doc in zip(
        recent.get("form", []),
        recent.get("filingDate", []),
        recent.get("accessionNumber", []),
        recent.get("primaryDocument", []),
    ):
        base = form[:-2] if form.endswith("/A") else form
        if base not in forms:
            continue
        label = _FORM_LABELS.get(base, base)
        if form.endswith("/A"):
            label += " (amended)"
        rows.append(
            {
                "ticker": ticker,
                "form": form,
                "filed": date.fromisoformat(filed),
                "accession": accession,
                "url": _filing_url(cik, accession, primary_doc),
                "label": label,
            }
        )
    if not rows:
        return pl.DataFrame(schema=FILINGS_SCHEMA)
    return pl.DataFrame(rows, schema=FILINGS_SCHEMA).sort("filed", descending=True).head(limit)


def get_company_profile(ticker: str) -> dict:
    """EDGAR registrant profile for a ticker (network); {} when unresolvable."""
    cik = resolve_cik(ticker)
    if cik is None:
        logger.warning(f"No SEC CIK mapping for {ticker}")
        return {}
    submissions = fetch_submissions(cik)
    if not submissions:
        return {}
    return _profile_from_submissions(ticker, cik, submissions)


#: Shares-outstanding tags, in priority order: the dei cover-page tag is refreshed
#: with every 10-Q/10-K; the us-gaap balance-sheet tag is the fallback.
_SHARES_TAGS = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)


def get_shares_outstanding(ticker: str) -> float | None:
    """Latest common shares outstanding from EDGAR company facts (network).

    Multi-class issuers report one cover-page fact per share class with the same
    end date; those are summed, so the figure approximates total shares across
    classes (the same approximation a market-cap display needs). Restated values
    (same end, later filing) win. None when nothing is reported.
    """
    cik = resolve_cik(ticker)
    if cik is None:
        return None
    facts = fetch_company_facts(cik)
    for namespace, tag in _SHARES_TAGS:
        units = ((facts.get("facts") or {}).get(namespace) or {}).get(tag, {}).get("units") or {}
        raw = [
            f
            for f in units.get("shares") or []
            if f.get("end") and f.get("val") is not None and f.get("form") in _ACCEPTED_FORMS
        ]
        if not raw:
            continue
        latest_end = max(f["end"] for f in raw)
        at_end = [f for f in raw if f["end"] == latest_end]
        latest_filed = max(f.get("filed") or "" for f in at_end)
        values = [float(f["val"]) for f in at_end if (f.get("filed") or "") == latest_filed]
        if values:
            return sum(values)
    return None


def get_recent_filings(
    ticker: str,
    *,
    forms: tuple[str, ...] = ("8-K", "10-Q", "10-K", "4"),
    limit: int = 8,
    cik: str | None = None,
) -> pl.DataFrame:
    """Recent SEC filings for a ticker (network); empty typed frame when unavailable.

    Amendments (``/A``) of the accepted forms are included. Form 4 rows are labeled
    "Insider transaction". Each row links to the canonical document on sec.gov. ``cik``
    (10 digits) skips the ticker lookup, for a filer the SEC ticker map does not list
    under ``ticker`` (a preferred-only filer); the rows are still labeled ``ticker``.
    """
    cik = cik or resolve_cik(ticker)
    if cik is None:
        return pl.DataFrame(schema=FILINGS_SCHEMA)
    submissions = fetch_submissions(cik)
    if not submissions:
        return pl.DataFrame(schema=FILINGS_SCHEMA)
    return _filings_from_submissions(ticker, cik, submissions, forms=forms, limit=limit)


# ------------------------------------------------------------- filing documents

#: Filing documents (the primary HTML of a registration statement, an exhibit) never
#: change once accepted, so they are cached without expiry under ``.data/edgar_filings/``.
#: That is outside ``.data/edgar``, which a CI cache can save and restore between runs,
#: so a 15 MB prospectus never enters that cache.
_FILINGS_CACHE_DOMAIN = "edgar_filings"
_FILINGS_MEMO: dict[str, bytes] = {}
_ACCESSION_PATTERN = re.compile(r"\d{10}-\d{2}-\d{6}")
_DOCUMENT_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


#: The script tag sec.gov's content network adds before ``</body>`` of an HTML response
#: (about a hundred bytes). EDGAR does not accept scripts in a filed
#: document, so a tag of this form is never part of what was filed.
_INJECTED_SCRIPT = re.compile(rb'<script type="text/javascript"\s+src="/[^"<>\s]+"></script>')


def _as_filed(content: bytes, size: int) -> bytes | None:
    """The body as filed when it matches the index's ``size``, else None.

    A body of exactly ``size`` bytes is returned as it is. A body that is ``size`` bytes
    once one injected script tag (:data:`_INJECTED_SCRIPT`) is taken out is returned
    without that tag. Anything else is None.
    """
    if len(content) == size:
        return content
    for match in reversed(list(_INJECTED_SCRIPT.finditer(content))):
        if len(content) - (match.end() - match.start()) == size:
            return content[: match.start()] + content[match.end() :]
    return None


def _filing_index_sizes(cik: str, accession: str) -> dict[str, int]:
    """Byte size of each document a filing's ``index.json`` lists, by file name.

    Fetched through :func:`_get_json` (throttle, User-Agent, retries); raises when the
    index cannot be fetched. Entries with no numeric size (EDGAR leaves some blank)
    are left out.
    """
    index = _get_json(_filing_url(cik, accession, "index.json"))
    sizes = {}
    for item in (index.get("directory") or {}).get("item") or []:
        name, size = item.get("name"), item.get("size")
        try:
            sizes[str(name)] = int(str(size).strip())
        except (TypeError, ValueError):
            continue
    return sizes


def _download_checked(cik: str, accession: str, document: str) -> bytes:
    """The document as filed, after checking it against the size the filing index lists.

    The body passes when its byte count equals the listed size, or equals it once the
    script tag sec.gov adds to HTML responses is taken out (:func:`_as_filed`); the
    bytes returned are then exactly the listed size. Raises :class:`EdgarUnavailable`
    when the index does not list the document with a size, or when the body does not
    match it (an error page served with HTTP 200, a truncated transfer). The index is
    read first, so a document missing from it is never downloaded.
    """
    sizes = _filing_index_sizes(cik, accession)
    if document not in sizes:
        raise EdgarUnavailable(f"the index of filing {accession} lists no size for {document}")
    content = datasource.get_bytes(
        _filing_url(cik, accession, document),
        headers=_headers(),
        throttle=_throttle,
        label="EDGAR filing",
    )
    filed = _as_filed(content, sizes[document])
    if filed is None:
        raise EdgarUnavailable(
            f"{document} came back as {len(content):,} bytes where the index of filing "
            f"{accession} lists {sizes[document]:,}"
        )
    return filed


def fetch_filing_document(cik: str, accession: str, document: str) -> bytes:
    """One document of a filing as bytes (network on first use, then disk).

    ``accession`` is the dashed accession number (``0009999999-26-000001``) and
    ``document`` a file name from the filing index (``example-s1a.htm``). The
    bytes are cached at ``.data/edgar_filings/<accession>_<document>`` and never
    refetched. On a cache miss the filing's ``index.json`` is read first and the
    download is kept only when its byte count equals the size the index lists for the
    document, allowing for the one script tag sec.gov adds to an HTML response, which is
    taken out (:func:`_download_checked`). The check runs inside the fetch that
    ``datasource.cached_download`` calls, which writes nothing when the fetch raises, so
    a bad body is never cached. A cache hit reads the disk copy and touches neither the
    index nor the network.

    Raises ValueError for a malformed accession or a document name that is not a plain
    file name, and :class:`EdgarUnavailable` when the document cannot be fetched, is not
    listed in the index or does not match its listed size, and no cached copy exists.
    """
    if not _ACCESSION_PATTERN.fullmatch(accession):
        raise ValueError(f"accession must look like 0001234567-26-000123, got {accession!r}")
    if not _DOCUMENT_PATTERN.fullmatch(document):
        raise ValueError(f"document must be a plain file name, got {document!r}")
    failures: list[Exception] = []

    def download() -> bytes:
        try:
            return _download_checked(cik, accession, document)
        except Exception as exc:
            failures.append(exc)
            raise

    content = datasource.cached_download(
        _FILINGS_CACHE_DOMAIN, f"{accession}_{document}", None, download, _FILINGS_MEMO
    )
    if content is None:
        reason = f": {failures[-1]}" if failures else ""
        raise EdgarUnavailable(
            f"could not fetch {document} of filing {accession} (CIK {cik}){reason}"
        )
    return content


#: Columns of :func:`facts_for_accession`.
ACCESSION_FACTS_SCHEMA: dict[str, pl.DataType] = {
    "taxonomy": pl.Utf8,
    "tag": pl.Utf8,
    "unit": pl.Utf8,
    "start": pl.Date,
    "end": pl.Date,
    "value": pl.Float64,
    "form": pl.Utf8,
}


def facts_for_accession(facts: dict, accession: str) -> pl.DataFrame:
    """Every company fact reported in one filing, from a Company Facts document (pure).

    The statement readers above accept only 10-K and 10-Q facts. A registration
    statement's tagged figures (an S-1 that carries XBRL statements) are reached here
    instead, by accession number. Columns: taxonomy, tag, unit, start (null for an
    instant), end, value, form. Empty typed frame when the filing tagged nothing.
    """
    rows = []
    for taxonomy, tags in (facts.get("facts") or {}).items():
        for tag, body in tags.items():
            for unit, observations in (body.get("units") or {}).items():
                for fact in observations:
                    if fact.get("accn") != accession or fact.get("val") is None:
                        continue
                    if not fact.get("end"):
                        continue
                    rows.append(
                        {
                            "taxonomy": taxonomy,
                            "tag": tag,
                            "unit": unit,
                            "start": date.fromisoformat(fact["start"]) if fact.get("start") else None,
                            "end": date.fromisoformat(fact["end"]),
                            "value": float(fact["val"]),
                            "form": fact.get("form"),
                        }
                    )
    if not rows:
        return pl.DataFrame(schema=ACCESSION_FACTS_SCHEMA)
    return pl.DataFrame(rows, schema=ACCESSION_FACTS_SCHEMA).sort(["taxonomy", "tag", "end", "start"])


# ------------------------------------------------------------------ XBRL frames


def _frame_cache_name(taxonomy: str, tag: str, unit: str, period: str) -> str:
    return f"{taxonomy}_{tag}_{unit.replace('/', '-')}_{period}"


def _get_frame_json(url: str) -> dict:
    """Frames GET where HTTP 404 means "no filer reported this tag for this period", a
    legitimate empty document worth caching rather than a failure to retry."""
    import requests

    try:
        return _get_json(url)
    except requests.HTTPError as exc:
        response = getattr(exc, "response", None)
        if response is not None and response.status_code == 404:
            return {"data": []}
        raise


def fetch_frame(
    taxonomy: str, tag: str, unit: str, period: str, *, ttl: timedelta = _FRAMES_DEFAULT_TTL
) -> dict:
    """One XBRL frames document (network): every filer's fact for ``tag`` in ``period``.

    ``period`` is a calendar-period label: ``CY2025Q3`` (quarterly duration), ``CY2025``
    (annual duration), ``CY2025Q3I`` (instant). ``unit`` is ``USD``, ``shares``, or
    ``USD-per-shares``. Memoized in-process and disk-cached under ``.data/edgar/frames/``
    honoring ``ttl`` (a stale copy is served if the fetch fails). Returns {} on failure;
    a period nobody has filed yet comes back as ``{"data": []}``.
    """
    url = _FRAMES_URL.format(taxonomy=taxonomy, tag=tag, unit=unit, period=period)
    doc = datasource.cached_fetch(
        _FRAMES_CACHE_DOMAIN,
        _frame_cache_name(taxonomy, tag, unit, period),
        ttl,
        lambda: _get_frame_json(url),
        _FRAMES_MEMO,
    )
    return doc if isinstance(doc, dict) else {}


def frames_to_long(docs: list[dict]) -> pl.DataFrame:
    """Normalize frames documents into one :data:`FRAME_SCHEMA` frame (pure).

    Rows without an ``end`` or ``val`` are skipped; CIKs are zero-padded to 10 digits;
    the same (cik, taxonomy, tag, unit, start, end) fact appearing under two calendar
    frames (fiscal years straddling the calendar boundary) is kept once, from the later
    frame label. Sorted by tag, cik, end.
    """
    records = []
    for doc in docs:
        if not doc:
            continue
        taxonomy = doc.get("taxonomy")
        tag = doc.get("tag")
        unit = doc.get("uom")
        frame = doc.get("ccp")
        for fact in doc.get("data") or []:
            end = fact.get("end")
            val = fact.get("val")
            cik = fact.get("cik")
            if end is None or val is None or cik is None:
                continue
            try:
                records.append(
                    {
                        "cik": f"{int(cik):010d}",
                        "entity_name": fact.get("entityName"),
                        "taxonomy": taxonomy,
                        "tag": tag,
                        "unit": unit,
                        "frame": frame,
                        "start": date.fromisoformat(fact["start"]) if fact.get("start") else None,
                        "end": date.fromisoformat(end),
                        "val": float(val),
                        "accn": fact.get("accn"),
                    }
                )
            except (TypeError, ValueError):
                continue
    if not records:
        return pl.DataFrame(schema=FRAME_SCHEMA)
    return (
        pl.DataFrame(records, schema=FRAME_SCHEMA)
        .sort(["tag", "cik", "end", "frame"])
        .unique(subset=["cik", "taxonomy", "tag", "unit", "start", "end"], keep="last")
        .sort(["tag", "cik", "end"])
    )


def fetch_frames(
    requests: list[tuple[str, str, str, str]],
    *,
    ttl_for=None,
) -> tuple[pl.DataFrame, list[tuple[str, str, str, str]]]:
    """Fetch many frames (network) and stack them into one :data:`FRAME_SCHEMA` frame.

    ``requests`` holds ``(taxonomy, tag, unit, period)`` tuples; ``ttl_for(period)``
    returns the disk-cache TTL for a period (default: one day for everything). Returns
    the stacked frame and the list of requests that produced no document at all (an
    empty ``data`` list is not a failure). Throttled by :func:`_get_json`, so several
    hundred requests take a few minutes on a cold cache and seconds on a warm one.
    """
    docs: list[dict] = []
    failed: list[tuple[str, str, str, str]] = []
    for index, request in enumerate(requests, start=1):
        taxonomy, tag, unit, period = request
        ttl = ttl_for(period) if ttl_for is not None else _FRAMES_DEFAULT_TTL
        doc = fetch_frame(taxonomy, tag, unit, period, ttl=ttl)
        if not doc:
            failed.append(request)
            continue
        docs.append(doc)
        if index % 50 == 0 or index == len(requests):
            logger.info(f"Fetched {index}/{len(requests)} XBRL frames ({len(failed)} failed)")
    return frames_to_long(docs), failed


# ------------------------------------------------------------ statement facts (pure)


def _tag_observations(facts: dict, tag: str, unit: str) -> list[dict]:
    """Deduped observations for one tag: [{start, end, val, filed}].

    ``tag`` is a us-gaap concept name, or ``"<namespace>:<Concept>"`` for another
    taxonomy in the document (an issuer's own extension concepts). Only facts filed in
    10-K/10-Q (and amendments) are accepted; duplicate (start, end) contexts keep the
    latest-filed value so restatements win.
    """
    namespace, _, concept = tag.rpartition(":")
    namespace = namespace or "us-gaap"
    units = ((facts.get("facts") or {}).get(namespace) or {}).get(concept, {}).get("units") or {}
    raw = units.get(unit) or []
    best: dict[tuple, dict] = {}
    for fact in raw:
        if fact.get("form") not in _ACCEPTED_FORMS:
            continue
        end = fact.get("end")
        val = fact.get("val")
        filed = fact.get("filed")
        if end is None or val is None or filed is None:
            continue
        obs = {
            "start": date.fromisoformat(fact["start"]) if fact.get("start") else None,
            "end": date.fromisoformat(end),
            "val": float(val),
            "filed": date.fromisoformat(filed),
        }
        key = (obs["start"], obs["end"])
        if key not in best or obs["filed"] > best[key]["filed"]:
            best[key] = obs
    return list(best.values())


def _quarterly_values(observations: list[dict], *, derivable: bool) -> dict[date, float]:
    """Discrete fiscal-quarter values from mixed discrete/YTD/annual duration facts.

    Three sources, in priority order:
    1. Facts whose duration is a single quarter (~70-100 days) are used directly.
    2. When ``derivable``, YTD chains are differenced: facts sharing a ``start`` (the
       fiscal-year start) are sorted by ``end`` and consecutive gaps of one quarter
       yield that quarter's value. This is how Q2-Q4 cash-flow figures (filed only as
       YTD) and the never-filed discrete Q4 (FY minus 9-month YTD) are recovered.
    3. When ``derivable`` and no YTD chain exists, Q4 = FY minus the three discrete
       quarters inside that fiscal year, only when all three are present.
    """
    values: dict[date, float] = {}
    for obs in observations:
        if obs["start"] is None:
            continue
        days = (obs["end"] - obs["start"]).days
        if _QUARTER_DAYS[0] <= days <= _QUARTER_DAYS[1]:
            values[obs["end"]] = obs["val"]

    if not derivable:
        return values

    by_start: dict[date, list[dict]] = {}
    for obs in observations:
        if obs["start"] is not None:
            by_start.setdefault(obs["start"], []).append(obs)
    for chain in by_start.values():
        chain.sort(key=lambda o: o["end"])
        for prev, cur in zip(chain, chain[1:]):
            gap = (cur["end"] - prev["end"]).days
            if _QUARTER_DAYS[0] <= gap <= _QUARTER_DAYS[1] and cur["end"] not in values:
                values[cur["end"]] = cur["val"] - prev["val"]

    # FY minus three discrete quarters, for tags reported annually without a YTD chain.
    for obs in observations:
        if obs["start"] is None or obs["end"] in values:
            continue
        days = (obs["end"] - obs["start"]).days
        if not (_ANNUAL_DAYS[0] <= days <= _ANNUAL_DAYS[1]):
            continue
        interim = [v for end, v in values.items() if obs["start"] <= end < obs["end"]]
        if len(interim) == 3:
            values[obs["end"]] = obs["val"] - sum(interim)

    return values


def _annual_values(observations: list[dict]) -> dict[date, float]:
    values: dict[date, float] = {}
    for obs in observations:
        if obs["start"] is None:
            continue
        days = (obs["end"] - obs["start"]).days
        if _ANNUAL_DAYS[0] <= days <= _ANNUAL_DAYS[1]:
            values[obs["end"]] = obs["val"]
    return values


def _instant_values(observations: list[dict]) -> dict[date, float]:
    return {obs["end"]: obs["val"] for obs in observations if obs["start"] is None}


def _total_debt_by_end(facts: dict) -> dict[date, float]:
    """Best-effort total debt per balance date; ends that can't be derived are absent.

    Prefers a combined debt tag; otherwise requires BOTH a noncurrent and a current
    portion. Short-term borrowings/commercial paper are added only when the current
    portion is a long-term-debt tag (``DebtCurrent`` already includes them). A lone
    component is never presented as total debt (no fabrication). Note: contractual
    debt only; lease liabilities are excluded unless the issuer tags them into these
    concepts, which is why this can sit below vendors' lease-inclusive "total debt".
    """

    def _by_tag(tags: list[str]) -> dict[str, dict[date, float]]:
        return {tag: _instant_values(_tag_observations(facts, tag, "USD")) for tag in tags}

    combined = _by_tag(_DEBT_COMBINED_TAGS)
    noncurrent = _by_tag(_DEBT_NONCURRENT_TAGS)
    current_lt = _by_tag(_DEBT_CURRENT_LT_TAGS)
    current_all = _by_tag(_DEBT_CURRENT_ALL_TAGS)
    short = _by_tag(_DEBT_SHORT_TAGS)

    def _first(values_by_tag: dict[str, dict[date, float]], end: date) -> float | None:
        for values in values_by_tag.values():
            if end in values:
                return values[end]
        return None

    ends = set()
    for group in (combined, noncurrent, current_lt, current_all):
        for values in group.values():
            ends |= set(values)

    totals: dict[date, float] = {}
    for end in ends:
        combined_val = _first(combined, end)
        if combined_val is not None:
            totals[end] = combined_val
            continue
        noncurrent_val = _first(noncurrent, end)
        if noncurrent_val is None:
            continue
        current_val = _first(current_lt, end)
        if current_val is not None:
            shorts = sum(values.get(end, 0.0) for values in short.values())
            totals[end] = noncurrent_val + current_val + shorts
            continue
        current_val = _first(current_all, end)
        if current_val is not None:  # DebtCurrent already includes short-term borrowings
            totals[end] = noncurrent_val + current_val
    return totals


def _net_income_by_end(facts: dict, *, freq: str) -> dict[date, float]:
    """Prefer parent income; fill gaps only when consolidated income is comparable.

    ProfitLoss includes noncontrolling interests, whereas NetIncomeLoss excludes
    them. Subtract reported NCI; do not assume missing NCI means zero for every issuer.
    One verified issuer is an exception from FY2021: its partnership's noncontrolling
    interest was eliminated in FY2020 and its subsequent headline earnings use
    ProfitLoss. Any newly reported NCI still takes precedence over that exception.
    """

    def values(tag: str) -> dict[date, float]:
        observations = _tag_observations(facts, tag, "USD")
        return (
            _annual_values(observations)
            if freq == "annual"
            else _quarterly_values(observations, derivable=True)
        )

    parent = values("NetIncomeLoss")
    consolidated = values("ProfitLoss")
    nci = values("NetIncomeLossAttributableToNoncontrollingInterest")
    is_profit_loss_issuer = str(facts.get("cik", "")).lstrip("0") == "1730168"
    fallback = {
        end: amount - nci.get(end, 0.0)
        for end, amount in consolidated.items()
        if end in nci or (is_profit_loss_issuer and end >= date(2021, 1, 1))
    }
    return fallback | parent


def _item_values(facts: dict, spec: dict, *, freq: str) -> tuple[str | None, dict[date, float]]:
    """``(tags used, {period_end: value})`` for one item spec (see :data:`XBRL_ITEMS`).

    Issuers change tags over time (GE moved off the contract-revenue and PP&E tags in
    2025; a managed-care insurer moved net income to common from the available-to-common tag to
    ``NetIncomeLoss`` in its 2025 10-K), so observations are coalesced across the
    aliases period by period: the alias with the FRESHEST data has precedence where two
    report the same period (declaration order breaks ties), and periods it lacks are
    filled from the next alias. Quarters are then derived from the merged observations,
    so a year-to-date chain, or a Q4 taken as the fiscal year less nine months, can
    straddle a tag change. The tag string names every alias that contributed, freshest
    first, joined by ``+``. ``negate`` is applied.
    """
    ranked: list[tuple[tuple[date, int], str, list[dict]]] = []
    for index, tag in enumerate(spec["tags"]):
        observations = _tag_observations(facts, tag, spec["unit"])
        if not observations:
            continue
        ranked.append(((max(o["end"] for o in observations), -index), tag, observations))
    if not ranked:
        return None, {}
    merged: dict[tuple[date | None, date], dict] = {}
    contributors: list[str] = []
    for _, tag, observations in sorted(ranked, key=lambda r: r[0], reverse=True):
        added = False
        for obs in observations:
            key = (obs["start"], obs["end"])
            if key not in merged:
                merged[key] = obs
                added = True
        if added:
            contributors.append(tag)
    observations = list(merged.values())
    if spec["kind"] == "instant":
        values = _instant_values(observations)
    elif freq == "annual":
        values = _annual_values(observations)
    else:
        values = _quarterly_values(observations, derivable=spec["derivable"])
    if not values:
        return None, {}
    if spec["negate"]:
        values = {end: -val for end, val in values.items()}
    return "+".join(contributors), values


def _facts_to_long(
    ticker: str,
    facts: dict,
    *,
    freq: str,
    periods: int,
    items: dict[str, dict] | None = None,
    total_debt: bool = True,
) -> pl.DataFrame:
    """Normalize a Company Facts document into the statements RAW_SCHEMA long frame.

    ``items`` defaults to :data:`XBRL_ITEMS`; callers with other needs (insurers) pass
    their own specs in the same shape. ``total_debt`` adds the derived total-debt item.
    """
    if freq not in ("quarterly", "annual"):
        raise ValueError(f"freq must be 'quarterly' or 'annual', got {freq!r}")
    if not facts:
        return pl.DataFrame(schema=statements.RAW_SCHEMA)
    items = XBRL_ITEMS if items is None else items

    item_values: dict[str, dict[date, float]] = {}
    for item, spec in items.items():
        # Parent net income takes the noncontrolling-interest-aware path unless the
        # caller supplied its own tags for the item.
        if item == "net_income" and spec["tags"] == ["NetIncomeLoss"]:
            item_values[item] = _net_income_by_end(facts, freq=freq)
            continue
        item_values[item] = _item_values(facts, spec, freq=freq)[1]
    if total_debt:
        item_values["total_debt"] = _total_debt_by_end(facts)

    # Balance-sheet instants exist at every reporting date regardless of freq; anchor
    # the period set on income/cash-flow durations so annual frames stay annual.
    anchor_ends: set[date] = set()
    for item, spec in items.items():
        if spec["kind"] == "duration" and spec.get("anchor", True):
            anchor_ends |= set(item_values.get(item, {}))
    if not anchor_ends:
        return pl.DataFrame(schema=statements.RAW_SCHEMA)
    keep_ends = set(sorted(anchor_ends, reverse=True)[:periods])

    records = [
        {"ticker": ticker, "freq": freq, "period_end": end, "item": item, "value": val}
        for item, values in item_values.items()
        for end, val in values.items()
        if end in keep_ends
    ]
    if not records:
        return pl.DataFrame(schema=statements.RAW_SCHEMA)
    return pl.DataFrame(records, schema=statements.RAW_SCHEMA).sort(["ticker", "item", "period_end"])


def fetch_statement_items(
    ticker: str,
    *,
    freq: str = "quarterly",
    periods: int = 5,
    items: dict[str, dict] | None = None,
    total_debt: bool = True,
) -> pl.DataFrame:
    """EDGAR-sourced statement items in the statements RAW_SCHEMA contract (network).

    Drop-in source for :func:`markets_workbench.statements.derive_statement_metrics`;
    empty typed frame when the ticker has no CIK or the facts fetch fails. ``items``
    and ``total_debt`` pass through to :func:`_facts_to_long`.
    """
    cik = resolve_cik(ticker)
    if cik is None:
        logger.warning(f"No SEC CIK mapping for {ticker}; no EDGAR statements")
        return pl.DataFrame(schema=statements.RAW_SCHEMA)
    return fetch_statement_items_by_cik(
        ticker, cik, freq=freq, periods=periods, items=items, total_debt=total_debt
    )


def fetch_statement_items_by_cik(
    ticker: str,
    cik: str,
    *,
    freq: str = "quarterly",
    periods: int = 5,
    items: dict[str, dict] | None = None,
    total_debt: bool = True,
) -> pl.DataFrame:
    """:func:`fetch_statement_items` for a known 10-digit CIK, labeled ``ticker`` (network).

    For a filer the SEC ticker map does not list under ``ticker``, such as a holding company
    whose common stock does not trade and whose map entries are its preferred series.
    Empty typed frame when the facts fetch fails.
    """
    facts = fetch_company_facts(cik)
    return _facts_to_long(
        ticker, facts, freq=freq, periods=periods, items=items, total_debt=total_debt
    )


ITEM_COVERAGE_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.Utf8,
    "item": pl.Utf8,
    "tag": pl.Utf8,
    "latest_end": pl.Date,
    "n_periods": pl.Int64,
}


def item_tag_coverage(
    ticker: str, facts: dict, items: dict[str, dict], *, freq: str = "annual"
) -> pl.DataFrame:
    """Which alias supplied each item, and its latest period (pure).

    One row per item in :data:`ITEM_COVERAGE_SCHEMA`; ``tag`` is null when no alias has
    data. Used to review tag maps for filers that tag the same concept differently.
    """
    rows = []
    for item, spec in items.items():
        tag, values = _item_values(facts, spec, freq=freq)
        rows.append(
            {
                "ticker": ticker,
                "item": item,
                "tag": tag,
                "latest_end": max(values) if values else None,
                "n_periods": len(values),
            }
        )
    return pl.DataFrame(rows, schema=ITEM_COVERAGE_SCHEMA)
