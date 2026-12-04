"""Tests for ingestion.schema: structural checks (α)-(ε) and the
non-structural Pandera validation report."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ingestion.schema import (
    BRONZE_COLUMNS,
    LINEAGE_COLUMNS,
    OPTIONAL_COLUMNS,
    RAW_API_COLUMNS,
    REQUIRED_COLUMNS,
    check_accumulated_matches_source_count,
    check_dr_no_uniqueness,
    check_required_columns_present,
    check_row_count_in_expected_range,
    check_row_count_positive,
    normalize_optional_columns,
    run_structural_checks,
    validate_non_structural,
)

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"

EXPECTED_ROW_COUNT = {"min": 2, "max": 5}


def _full_df(**overrides) -> pd.DataFrame:
    """A minimal DataFrame with every BRONZE_COLUMNS column present and 2
    valid rows, with per-column overrides for individual test scenarios."""
    base = {col: ["value1", "value2"] for col in BRONZE_COLUMNS}
    base["dr_no"] = ["1", "2"]
    base["lat"] = ["34.05", "34.10"]  # LA latitude range (~33.7-34.3)
    base["lon"] = ["-118.25", "-118.30"]  # LA longitude range (~-118.1 to -118.6)
    base["date_rptd"] = ["2023-01-01T00:00:00.000", "2023-01-02T00:00:00.000"]
    base["date_occ"] = ["2023-01-01T00:00:00.000", "2023-01-02T00:00:00.000"]
    base["time_occ"] = ["1200", "0930"]
    base.update(overrides)
    return pd.DataFrame(base)


# --- column list sanity -------------------------------------------------------


def test_bronze_columns_is_raw_api_plus_lineage():
    assert BRONZE_COLUMNS == RAW_API_COLUMNS + LINEAGE_COLUMNS
    assert len(BRONZE_COLUMNS) == len(set(BRONZE_COLUMNS))  # no duplicates
    assert "dr_no" in RAW_API_COLUMNS
    assert "_ingested_at" in LINEAGE_COLUMNS
    assert "_ingestion_batch_id" in LINEAGE_COLUMNS


def test_raw_api_columns_matches_live_metadata_fixture():
    """Cross-check RAW_API_COLUMNS against a saved snapshot of Socrata's own
    column metadata (https://data.lacity.org/api/views/2nrs-mtv8.json,
    tests/fixtures/socrata_metadata_2nrs-mtv8.json), so the "verified live"
    claim in ingestion/schema.py's module docstring is backed by a test
    instead of living only in a dated comment. Mirrors the
    yaml-vs-ADR pattern in tests/test_crime_taxonomy.py."""
    fixture = json.loads((FIXTURES_DIR / "socrata_metadata_2nrs-mtv8.json").read_text())
    fixture_field_names = [c["fieldName"] for c in fixture["columns"]]

    assert RAW_API_COLUMNS == fixture_field_names, (
        "RAW_API_COLUMNS has drifted from the live Socrata metadata fixture "
        "(names and/or order) — re-verify against a fresh pull before updating either."
    )


def test_fixture_columns_are_all_scalar_types():
    """Backs the "no non-scalar field on this dataset" claim (Phase 1 plan
    §5's JSON-serialization rule currently has nothing to apply to) with a
    test, not just a comment — would fail loudly if a future re-pull of the
    fixture ever shows a point/location-typed column."""
    fixture = json.loads((FIXTURES_DIR / "socrata_metadata_2nrs-mtv8.json").read_text())
    non_scalar_types = {"point", "location"}
    offending = [
        c["fieldName"] for c in fixture["columns"] if c["dataTypeName"] in non_scalar_types
    ]
    assert not offending, f"non-scalar columns found in fixture: {offending}"


# --- (α) required columns present --------------------------------------------


def test_check_required_columns_present_passes_when_all_present():
    result = check_required_columns_present(_full_df())
    assert result.passed


def test_check_required_columns_present_fails_and_names_missing_columns():
    df = _full_df().drop(columns=["lat", "lon"])
    result = check_required_columns_present(df)
    assert not result.passed
    assert "lat" in result.detail
    assert "lon" in result.detail


def test_check_required_columns_present_ignores_missing_optional_columns():
    """The core REQUIRED/OPTIONAL split fix: a missing OPTIONAL column (e.g. mocodes, ~87% live
    incidence — easily absent from a small or unlucky batch) must not block
    (α), unlike a missing REQUIRED column."""
    assert "mocodes" in OPTIONAL_COLUMNS
    df = _full_df().drop(columns=["mocodes", "cross_street", "weapon_used_cd"])
    result = check_required_columns_present(df)
    assert result.passed


def test_required_and_optional_columns_partition_raw_api_columns():
    assert set(REQUIRED_COLUMNS) | set(OPTIONAL_COLUMNS) == set(RAW_API_COLUMNS)
    assert set(REQUIRED_COLUMNS).isdisjoint(OPTIONAL_COLUMNS)
    assert REQUIRED_COLUMNS == ["dr_no", "date_rptd", "date_occ", "crm_cd", "lat", "lon"]


# --- (β) row_count > 0 --------------------------------------------------------


def test_check_row_count_positive_fails_on_empty_dataframe():
    df = _full_df().iloc[0:0]
    result = check_row_count_positive(df)
    assert not result.passed


def test_check_row_count_positive_passes_when_rows_exist():
    result = check_row_count_positive(_full_df())
    assert result.passed


# --- (γ) row_count within conf-supplied expected range -----------------------


def test_check_row_count_in_expected_range_uses_the_passed_in_config_not_a_hardcoded_value():
    df = _full_df()  # 2 rows
    assert check_row_count_in_expected_range(df, {"min": 2, "max": 5}).passed
    assert not check_row_count_in_expected_range(df, {"min": 3, "max": 5}).passed
    assert not check_row_count_in_expected_range(df, {"min": 0, "max": 1}).passed


# --- (δ) accumulated == source $select=count(1) ------------------------------


def test_check_accumulated_matches_source_count():
    df = _full_df()  # 2 rows
    assert check_accumulated_matches_source_count(df, source_count=2).passed
    result = check_accumulated_matches_source_count(df, source_count=3)
    assert not result.passed
    assert "accumulated=2" in result.detail
    assert "source_count(1)=3" in result.detail


# --- (ε) COUNT(DISTINCT dr_no) == row_count -----------------------------------


def test_check_dr_no_uniqueness_passes_when_all_unique():
    assert check_dr_no_uniqueness(_full_df(dr_no=["1", "2"])).passed


def test_check_dr_no_uniqueness_fails_on_duplicate():
    result = check_dr_no_uniqueness(_full_df(dr_no=["1", "1"]))
    assert not result.passed


def test_check_dr_no_uniqueness_fails_on_single_null_dr_no():
    """Regression test for SQL COUNT(DISTINCT ...) semantics: NULL is
    excluded from the distinct count, so even one null dr_no among otherwise
    unique rows must fail — nunique(dropna=False) would wrongly pass this."""
    result = check_dr_no_uniqueness(_full_df(dr_no=[None, "2"]))
    assert not result.passed


def test_check_dr_no_uniqueness_fails_when_dr_no_column_missing():
    df = _full_df().drop(columns=["dr_no"])
    result = check_dr_no_uniqueness(df)
    assert not result.passed


# --- run_structural_checks: all five always run -------------------------------


def test_run_structural_checks_runs_all_five_even_after_earlier_failures():
    empty_df = _full_df().iloc[0:0]  # fails (β), (γ), (δ), (ε) all at once
    results = run_structural_checks(empty_df, EXPECTED_ROW_COUNT, source_count=2)

    assert len(results) == 5
    names = [r.name for r in results]
    assert names == [
        "required_columns_present",
        "row_count_positive",
        "row_count_in_expected_range",
        "accumulated_matches_source_count",
        "dr_no_uniqueness",
    ]
    assert results[0].passed  # columns are still present, only row_count is 0
    assert not results[1].passed
    assert not results[2].passed
    assert not results[3].passed
    # (ε) COUNT(DISTINCT dr_no) == row_count is vacuously true on an empty
    # frame (0 == 0) — asserted explicitly so this is a documented decision,
    # not a silently-skipped case.
    assert results[4].passed


def test_run_structural_checks_all_pass_on_a_clean_batch():
    results = run_structural_checks(_full_df(), EXPECTED_ROW_COUNT, source_count=2)
    assert all(r.passed for r in results)


# --- non-structural: no violations --------------------------------------------


def test_validate_non_structural_reports_no_violations_on_clean_data():
    report = validate_non_structural(_full_df())
    assert report == {"violation_count": 0, "violations": []}


def test_validate_non_structural_ignores_nulls():
    df = _full_df(lat=[None, "-118.25"], date_rptd=[None, "2023-01-02T00:00:00.000"])
    report = validate_non_structural(df)
    assert report == {"violation_count": 0, "violations": []}


# --- non-structural: violations reported, rows survive unchanged -------------


def test_validate_non_structural_flags_unparseable_lat_with_dr_no_example():
    df = _full_df(dr_no=["100", "200"], lat=["34.05", "not-a-float"])
    before = df.copy(deep=True)

    report = validate_non_structural(df)

    assert report["violation_count"] == 1
    assert len(report["violations"]) == 1
    violation = report["violations"][0]
    assert violation["column"] == "lat"
    assert violation["failure_count"] == 1
    assert violation["example_dr_no"] == ["200"]
    # the function must never drop or transform rows — df is untouched
    pd.testing.assert_frame_equal(df, before)


def test_validate_non_structural_flags_malformed_date_and_time_separately():
    df = _full_df(
        date_rptd=["2023-01-01T00:00:00.000", "not-a-date"],
        time_occ=["1200", "not-hhmm"],
    )

    report = validate_non_structural(df)

    columns_flagged = {v["column"] for v in report["violations"]}
    assert columns_flagged == {"date_rptd", "time_occ"}
    assert report["violation_count"] == 2


def test_validate_non_structural_does_not_raise_on_multiple_simultaneous_violations():
    df = _full_df(lat=["bad", "worse"], lon=["bad", "worse"])

    report = validate_non_structural(df)  # must not raise

    assert report["violation_count"] == 4  # 2 rows x 2 columns


# --- non-structural: non-string (int) values must violate, never raise -------
#
# The 5 checked columns previously used pandas' .str accessor per-value
# (element_wise checks), which raises AttributeError on a non-string value
# instead of failing gracefully. The vectorized rewrite must handle a
# non-str value in every one of the 5 checked columns without raising, and
# must treat it as a violation (raw fidelity requires the value to be a
# string, independent of whether it happens to be numeric-parseable).


def test_validate_non_structural_int_value_in_date_rptd_is_a_violation_not_an_exception():
    df = _full_df(date_rptd=[20230101, "2023-01-02T00:00:00.000"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["column"] == "date_rptd"


def test_validate_non_structural_int_value_in_date_occ_is_a_violation_not_an_exception():
    df = _full_df(date_occ=[20230101, "2023-01-02T00:00:00.000"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["column"] == "date_occ"


def test_validate_non_structural_int_value_in_time_occ_is_a_violation_not_an_exception():
    df = _full_df(time_occ=[1200, "0930"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["column"] == "time_occ"


def test_validate_non_structural_int_value_in_lat_is_a_violation_not_an_exception():
    """34 would be numeric-parseable as a float, but it's still a raw-fidelity
    violation: bronze values must be strings, not just numerically valid."""
    df = _full_df(lat=[34, "-118.25"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["column"] == "lat"


def test_validate_non_structural_int_value_in_lon_is_a_violation_not_an_exception():
    df = _full_df(lon=[-118, "-118.25"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["column"] == "lon"


def test_validate_non_structural_completely_missing_checked_column_is_reported_not_raised():
    """One of the 5 checked columns (date_rptd/date_occ/time_occ/lat/lon)
    could be entirely absent from a batch's DataFrame in principle — pandera
    reports this as its own "column_in_dataframe" check rather than raising,
    and nothing here should crash on it."""
    df = _full_df().drop(columns=["time_occ"])
    report = validate_non_structural(df)  # must not raise
    assert report["violation_count"] == 1
    assert report["violations"][0]["check"] == "column_in_dataframe"


# --- normalize_optional_columns: stable schema across batches ----------------


def test_normalize_optional_columns_is_a_noop_when_everything_is_present():
    df = _full_df()
    normalized, added = normalize_optional_columns(df)
    assert added == []
    pd.testing.assert_frame_equal(normalized, df)


def test_normalize_optional_columns_adds_missing_optional_columns_as_all_null():
    df = _full_df().drop(columns=["mocodes", "cross_street"])

    normalized, added = normalize_optional_columns(df)

    assert set(added) == {"mocodes", "cross_street"}
    assert set(BRONZE_COLUMNS) <= set(normalized.columns)
    assert normalized["mocodes"].isna().all()
    assert normalized["cross_street"].isna().all()
    assert len(normalized) == len(df)  # no rows added or removed


def test_normalize_optional_columns_does_not_fill_a_missing_required_column():
    """A missing REQUIRED column must stay missing — silently filling it with
    nulls would defeat (α)'s whole purpose (catching a genuinely broken
    pull)."""
    df = _full_df().drop(columns=["crm_cd"])

    normalized, added = normalize_optional_columns(df)

    assert "crm_cd" not in added
    assert "crm_cd" not in normalized.columns
