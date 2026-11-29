"""Treasury par/spot curves and rating-index OAS context.

Standard term-structure bootstrap: bootstrap each
semiannual discount factor from par = coupons' PV + redemption PV, then
z_k = 2*(DF_k**(-1/k)-1). Discounting uses (1+(z+spread)/2)**(-2*t).
CMT inputs are Treasury's smoothed par curve; interpolation here is linear, with
flat endpoint extrapolation. Bills below six months are used as zero rates directly.
No liquidity or convexity adjustment is made; a fitted NSS/spline is an alternative.
Agency rating scales. Composite uses
the index convention of the worse of two or middle of three ratings.

Only fetch_treasury_curve and fetch_oas_history access the network, through the 24-hour
cache of markets_workbench.fred, imported lazily. ICE BofA history is fred_restricted, never
a published input. FRED publishes percent; the API returns annual decimals or bp.
"""

from __future__ import annotations

import logging
import math
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, timedelta

import polars as pl

from markets_workbench.fixed_income.daycount import _date

logger = logging.getLogger(__name__)
TREASURY_SERIES: dict[str, float] = {
    "DGS1MO": 1 / 12,
    "DGS3MO": 0.25,
    "DGS6MO": 0.5,
    "DGS1": 1.0,
    "DGS2": 2.0,
    "DGS3": 3.0,
    "DGS5": 5.0,
    "DGS7": 7.0,
    "DGS10": 10.0,
    "DGS20": 20.0,
    "DGS30": 30.0,
}
BUCKETS: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
OAS_SERIES: dict[str, str] = {
    "AAA": "BAMLC0A1CAAA",
    "AA": "BAMLC0A2CAA",
    "A": "BAMLC0A3CA",
    "BBB": "BAMLC0A4CBBB",
    "BB": "BAMLH0A1HYBB",
    "B": "BAMLH0A2HYB",
    "CCC": "BAMLH0A3HYC",
}
OAS_MASTER_SERIES: dict[str, str] = {"IG": "BAMLC0A0CM", "HY": "BAMLH0A0HYM2"}
SOURCE_TREASURY = "fred"
SOURCE_OAS = "fred_restricted"
MAX_TENOR = 30.0
NODE_STEP = 0.5
OAS_SCHEMA = {"date": pl.Date, "bucket": pl.String, "oas_bp": pl.Float64, "source": pl.String}


def _nodes(
    tenors: Sequence[float], values: Sequence[float]
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    tenors, values = tuple(float(t) for t in tenors), tuple(float(v) for v in values)
    if not tenors or len(tenors) != len(values):
        raise ValueError("curve tenors and rates must have the same non-zero length")
    if any(not math.isfinite(t) or t <= 0 for t in tenors):
        raise ValueError("curve tenors must be finite and positive")
    if any(b <= a for a, b in zip(tenors, tenors[1:])):
        raise ValueError("curve tenors must be strictly increasing")
    if any(not math.isfinite(v) or v <= -2 for v in values):
        raise ValueError("curve rates must be finite and greater than -2")
    return tenors, values


def _interpolate(tenors: tuple[float, ...], values: tuple[float, ...], t: float) -> float:
    if not math.isfinite(t) or t < 0:
        raise ValueError("tenor must be finite and non-negative")
    i = bisect_left(tenors, t)
    if i == 0:
        return values[0]
    if i == len(tenors):
        return values[-1]
    weight = (t - tenors[i - 1]) / (tenors[i] - tenors[i - 1])
    return values[i - 1] + weight * (values[i] - values[i - 1])


@dataclass(frozen=True)
class ParCurve:
    """Par yields as semiannual bond-equivalent annual decimals, with provenance."""

    as_of: date
    tenors: tuple[float, ...]
    yields: tuple[float, ...]
    source: str = SOURCE_TREASURY

    def __post_init__(self) -> None:
        _date(self.as_of)
        tenors, yields = _nodes(self.tenors, self.yields)
        if len(tenors) < 4 or max(tenors) < 10:
            raise ValueError("par curve needs at least four tenors including one >= 10 years")
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "yields", yields)

    def par_yield(self, t: float) -> float:
        """Interpolate a par yield at tenor t in years, with flat endpoint extrapolation."""
        return _interpolate(self.tenors, self.yields, t)

    def frame(self) -> pl.DataFrame:
        """Tenors in years, annual decimal par yields and source labels."""
        return pl.DataFrame(
            {
                "tenor_years": self.tenors,
                "par_yield": self.yields,
                "source": [self.source] * len(self.tenors),
            },
            schema={"tenor_years": pl.Float64, "par_yield": pl.Float64, "source": pl.String},
        )


@dataclass(frozen=True)
class SpotCurve:
    """Semiannual-compounding annual decimal spot rates and their provenance."""

    as_of: date
    tenors: tuple[float, ...]
    spots: tuple[float, ...]
    source: str

    def __post_init__(self) -> None:
        _date(self.as_of)
        tenors, spots = _nodes(self.tenors, self.spots)
        object.__setattr__(self, "tenors", tenors)
        object.__setattr__(self, "spots", spots)

    def spot(self, t: float) -> float:
        """Interpolate the annual spot rate at tenor t in years, flat beyond endpoints."""
        return _interpolate(self.tenors, self.spots, t)

    def discount_factor(self, t: float, spread: float = 0.0) -> float:
        """Discount at tenor t in years with an annual decimal spread added to the spot rate."""
        rate = self.spot(t) + spread
        if not math.isfinite(rate) or 1 + rate / 2 <= 0:
            raise ValueError("spot plus spread requires a positive compounding base")
        try:
            df = math.exp(-2 * t * math.log1p(rate / 2))
        except OverflowError as exc:
            raise ValueError("discount factor is not finite") from exc
        if not math.isfinite(df) or df <= 0:
            raise ValueError("discount factor is not finite and positive")
        return df

    def shifted(self, delta: float) -> SpotCurve:
        """Parallel spot-curve shift by annual decimal delta, preserving source and date."""
        if not math.isfinite(delta):
            raise ValueError("curve shift must be finite")
        return SpotCurve(self.as_of, self.tenors, tuple(z + delta for z in self.spots), self.source)

    def frame(self) -> pl.DataFrame:
        """Tenors in years, annual decimal spot rates and source labels."""
        return pl.DataFrame(
            {
                "tenor_years": self.tenors,
                "spot_rate": self.spots,
                "discount_factor": [self.discount_factor(t) for t in self.tenors],
                "source": [self.source] * len(self.tenors),
            },
            schema={
                "tenor_years": pl.Float64,
                "spot_rate": pl.Float64,
                "discount_factor": pl.Float64,
                "source": pl.String,
            },
        )


def _observations(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty() or not {"date", "series", "value"}.issubset(frame.columns):
        return pl.DataFrame(schema={"date": pl.Date, "series": pl.String, "value": pl.Float64})
    return frame.select(
        pl.col("date").cast(pl.Date, strict=False),
        pl.col("series").cast(pl.String),
        pl.col("value").cast(pl.Float64, strict=False),
    ).filter(pl.col("date").is_not_null() & pl.col("value").is_finite())


def par_curve_from_frame(frame: pl.DataFrame, as_of: date | None = None) -> ParCurve | None:
    """Latest available percent observations per tenor to a decimal curve, or None if sparse.

    Use observations on or before as_of when given; the curve date is the maximum
    date used, so individual nodes can be older. No freshness cutoff is imposed.
    """
    if as_of is not None:
        _date(as_of)
    usable = _observations(frame).filter(pl.col("series").is_in(list(TREASURY_SERIES)))
    if as_of is not None:
        usable = usable.filter(pl.col("date") <= as_of)
    latest = usable.sort("date").unique("series", keep="last", maintain_order=True)
    rows = sorted([(TREASURY_SERIES[s], float(v) / 100, d) for d, s, v in latest.iter_rows()])
    if len(rows) < 4 or rows[-1][0] < 10:
        return None
    return ParCurve(max(r[2] for r in rows), tuple(r[0] for r in rows), tuple(r[1] for r in rows))


def par_curve_from_dict(
    par_yields: Mapping[float | str, float], as_of: date, source: str = "user"
) -> ParCurve:
    """Validated par curve from year-tenor keys and annual decimal yields, preserving source."""
    rows = sorted((float(t), float(y)) for t, y in par_yields.items())
    return ParCurve(as_of, tuple(t for t, _ in rows), tuple(y for _, y in rows), source)


def bootstrap_spots(curve: ParCurve) -> SpotCurve:
    """Bootstrap semiannual spot nodes through 30 years, carrying short bill rates directly."""
    tenors = [1 / 12, 0.25]
    spots = [curve.par_yield(t) for t in tenors]
    discount_factors = []
    for k in range(1, round(MAX_TENOR / NODE_STEP) + 1):
        t = k * NODE_STEP
        coupon = 100 * curve.par_yield(t) / 2
        df = (100 - coupon * math.fsum(discount_factors)) / (100 + coupon)
        if not math.isfinite(df) or df <= 0:
            raise ValueError(f"par curve implies a non-positive discount factor at {t} years")
        discount_factors.append(df)
        tenors.append(t)
        spots.append(2 * (df ** (-1 / k) - 1))
    return SpotCurve(curve.as_of, tuple(tenors), tuple(spots), curve.source)


def fetch_treasury_curve(as_of: date | None = None) -> ParCurve | None:
    """Fetch cached FRED Treasury observations; return None on unavailable or unusable data."""
    if as_of is not None:
        _date(as_of)
    from markets_workbench import fred

    try:
        return par_curve_from_frame(fred.get_fred_series(list(TREASURY_SERIES)), as_of)
    except Exception as exc:
        logger.warning("Treasury curve unavailable: %s", type(exc).__name__)
        return None


def fetch_oas_history(bucket: str) -> pl.DataFrame:
    """Cached rating-index OAS in bp with restricted source; typed empty on fetch failure."""
    bucket = bucket.strip().upper()
    ids = {**OAS_SERIES, **OAS_MASTER_SERIES}
    if bucket not in ids:
        raise ValueError(f"unknown rating bucket {bucket!r}")
    from markets_workbench import fred

    try:
        frame = _observations(fred.get_fred_series([ids[bucket]]))
        frame = frame.filter(pl.col("series") == ids[bucket])
        return frame.select(
            "date",
            pl.lit(bucket).alias("bucket"),
            (pl.col("value") * 100).alias("oas_bp"),
            pl.lit(SOURCE_OAS).alias("source"),
        ).sort("date")
    except Exception as exc:
        logger.warning("Rating OAS history unavailable: %s", type(exc).__name__)
        return pl.DataFrame(schema=OAS_SCHEMA)


@dataclass(frozen=True)
class OasStats:
    """Latest and trailing-year OAS statistics in bp, with percentile on a 0-to-100 scale."""

    bucket: str | None
    as_of: date
    latest_bp: float | None
    high_12m_bp: float | None
    low_12m_bp: float | None
    median_12m_bp: float | None
    percentile_12m: float | None
    source: str = SOURCE_OAS

    def as_dict(self) -> dict:
        """Named OAS statistics and their date, bucket and restricted source."""
        return asdict(self)


def oas_statistics(
    history: pl.DataFrame, as_of: date, *, latest_override_bp: float | None = None
) -> OasStats:
    """Trailing-365-day OAS statistics; an override changes the latest quote only."""
    _date(as_of)
    if latest_override_bp is not None and (
        not math.isfinite(latest_override_bp) or latest_override_bp < 0
    ):
        raise ValueError("latest_override_bp must be finite and non-negative")
    if history.is_empty():
        return OasStats(None, as_of, latest_override_bp, None, None, None, None)
    needed = {"date", "bucket", "oas_bp"}
    if not needed.issubset(history.columns):
        raise ValueError("OAS history requires date, bucket and oas_bp")
    if history.get_column("bucket").drop_nulls().n_unique() > 1:
        raise ValueError("OAS statistics require a single rating bucket")
    rows = (
        history.with_columns(pl.col("oas_bp").cast(pl.Float64, strict=False))
        .filter((pl.col("date") <= as_of) & pl.col("oas_bp").is_finite())
        .sort("date")
    )
    if rows.is_empty():
        return OasStats(None, as_of, latest_override_bp, None, None, None, None)
    last = rows.row(-1, named=True)
    values = rows.filter(pl.col("date") > as_of - timedelta(days=365)).get_column("oas_bp")
    latest = last["oas_bp"] if latest_override_bp is None else latest_override_bp
    # The override changes the current quote only, not the historical percentile.
    percentile = 100 * (values < last["oas_bp"]).sum() / len(values) if len(values) else None
    return OasStats(
        last["bucket"], last["date"], latest, values.max(), values.min(), values.median(), percentile
    )


def rating_bucket(moodys: str = "", sp: str = "", fitch: str = "") -> str | None:
    """Worse of two or middle of three agency buckets; blanks are missing, unknown text raises."""

    def agency(text: str, moody: bool) -> str | None:
        value = text.strip().upper()
        if not value:
            return None
        if moody:
            for prefix, bucket in (
                ("CAA", "CCC"),
                ("BAA", "BBB"),
                ("AAA", "AAA"),
                ("AA", "AA"),
                ("BA", "BB"),
                ("A", "A"),
                ("B", "B"),
            ):
                if value == prefix or value in [prefix + str(n) for n in (1, 2, 3)]:
                    return bucket
            if value in ("CA", "C", "D"):
                return "CCC"
        else:
            value = value.rstrip("+-")
            if value in BUCKETS:
                return value
            if value in ("CC", "C", "D", "RD", "SD"):
                return "CCC"
        raise ValueError(f"unknown rating {text!r}")

    ratings = [agency(moodys, True), agency(sp, False), agency(fitch, False)]
    ranks = sorted(BUCKETS.index(r) for r in ratings if r is not None)
    return BUCKETS[ranks[len(ranks) // 2]] if ranks else None
