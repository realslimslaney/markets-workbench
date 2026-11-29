"""Tests for the provenance guard on frames that may be shared."""

import re

import polars as pl
import pytest

from markets_workbench.provenance import (
    PUBLISHABLE_SOURCES,
    RESTRICTED_SOURCES,
    ProvenanceError,
    assert_publishable,
    filter_publishable,
    publishable_mask,
)


def test_the_source_lists():
    assert PUBLISHABLE_SOURCES == {"edgar", "fred", "user", "demo"}
    assert set(RESTRICTED_SOURCES) == {"yfinance", "databento", "fred_restricted", "schwab", "opra"}
    assert not PUBLISHABLE_SOURCES & RESTRICTED_SOURCES.keys()


def test_public_sources_pass():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "source": ["edgar", "fred", "user", "demo"]})
    assert_publishable(df)


@pytest.mark.parametrize("source", [*sorted(RESTRICTED_SOURCES), "vendor_x", "mystery"])
def test_restricted_or_unknown_sources_fail(source):
    df = pl.DataFrame({"x": [1, 2], "source": ["edgar", source]})
    with pytest.raises(
        ProvenanceError, match=rf"peer table contains non-publishable sources: {source}"
    ):
        assert_publishable(df, what="peer table")


@pytest.mark.parametrize(("source", "reason"), sorted(RESTRICTED_SOURCES.items()))
def test_a_restricted_source_names_its_terms(source, reason):
    with pytest.raises(ProvenanceError, match=re.escape(f"{source} ({reason})")):
        assert_publishable(pl.DataFrame({"source": [source]}))


def test_an_unknown_source_has_no_reason_to_give():
    with pytest.raises(ProvenanceError) as error:
        assert_publishable(pl.DataFrame({"source": ["mystery"]}))
    assert str(error.value).endswith("non-publishable sources: mystery")


def test_every_bad_source_is_listed_once_in_order():
    df = pl.DataFrame({"source": ["yfinance", "edgar", "schwab", "yfinance", "mystery"]})
    with pytest.raises(ProvenanceError) as error:
        assert_publishable(df)
    listed = str(error.value).split("sources: ")[1]
    assert listed == (
        f"mystery, schwab ({RESTRICTED_SOURCES['schwab']}), "
        f"yfinance ({RESTRICTED_SOURCES['yfinance']})"
    )


def test_fred_series_with_third_party_copyright_are_restricted():
    assert_publishable(pl.DataFrame({"source": ["fred"]}))
    with pytest.raises(ProvenanceError, match="third-party copyright"):
        assert_publishable(pl.DataFrame({"source": ["fred", "fred_restricted"]}))


def test_null_or_missing_source_fails():
    with pytest.raises(ProvenanceError):
        assert_publishable(
            pl.DataFrame({"x": [1], "source": [None]}, schema={"x": pl.Int64, "source": pl.Utf8})
        )
    with pytest.raises(ProvenanceError, match="frame has no 'source' column"):
        assert_publishable(pl.DataFrame({"x": [1]}))


def test_another_column_can_carry_the_source():
    df = pl.DataFrame({"x": [1], "origin": ["edgar"]})
    assert_publishable(df, source="origin")
    with pytest.raises(ProvenanceError, match="chart data has no 'source' column"):
        assert_publishable(df, what="chart data")


def test_the_mask_is_false_for_null_and_restricted_rows():
    df = pl.DataFrame({"source": ["edgar", None, "opra", "demo"]})
    assert df.select(publishable_mask()).to_series().to_list() == [True, False, False, True]


def test_filter_publishable_drops_restricted_rows():
    df = pl.DataFrame({"x": [1, 2, 3, 4], "source": ["edgar", "yfinance", None, "user"]})
    assert filter_publishable(df).get_column("x").to_list() == [1, 4]
    assert_publishable(filter_publishable(df))
