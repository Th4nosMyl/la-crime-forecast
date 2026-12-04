"""Tests for ingestion.sanity_check.

Per the module's own docstring: count_and_max_date, compute_deviation_pct,
build_sanity_report, load_crime_taxonomy are pure and get real unit test
coverage here. _load_reference_csv_counts / _load_bronze_batch_counts /
run_sanity_check get exactly one lightweight wiring test each, with tiny
tmp_path fixtures (a handful of rows) — never the real ~1M-row
reference/source/Crime-Data-LAPD.csv, never a real warehouse.duckdb. main()
is not tested at all here: it hardcodes REPO_ROOT-based real paths (by
design — this is the one file in the phase whose whole point is touching
the real source) and is exercised manually, once, per docs/01-plan.md
Phase 1 Acceptance §3.
"""

from __future__ import annotations

import json

import duckdb
import pytest
import yaml

from ingestion import sanity_check

# --- count_and_max_date ---------------------------------------------------------

_TAXONOMY = {110: "violent", 440: "property", 510: "vehicle", 900: "excluded"}


def test_count_and_max_date_buckets_by_category():
    result = sanity_check.count_and_max_date(
        crm_cd_values=[110, 110, 440, 510, 900],
        date_rptd_values=["2023-01-01T00:00:00.000"] * 5,
        taxonomy=_TAXONOMY,
    )
    assert result.total == 5
    assert result.by_category == {
        "violent": 2,
        "property": 1,
        "vehicle": 1,
        "excluded": 1,
        "unmapped": 0,
    }


def test_count_and_max_date_unmapped_for_unknown_code():
    result = sanity_check.count_and_max_date(
        crm_cd_values=[110, 999],
        date_rptd_values=["2023-01-01T00:00:00.000"] * 2,
        taxonomy=_TAXONOMY,
    )
    assert result.by_category["unmapped"] == 1


def test_count_and_max_date_unmapped_for_non_numeric_code_no_exception():
    result = sanity_check.count_and_max_date(
        crm_cd_values=["not-a-code", None], date_rptd_values=[None, None], taxonomy=_TAXONOMY
    )
    assert result.by_category["unmapped"] == 2
    assert result.total == 2


def test_count_and_max_date_empty_input():
    result = sanity_check.count_and_max_date([], [], _TAXONOMY)
    assert result.total == 0
    assert result.max_date_rptd is None
    assert all(v == 0 for v in result.by_category.values())


def test_count_and_max_date_mixed_int_and_str_same_values_give_identical_result():
    """The two sources disagree on dtype by construction (bronze
    all-string, a naive CSV read int64/float64) — normalization must make
    that invisible, not produce spurious unmapped rows on one side."""
    as_int = sanity_check.count_and_max_date([110, 440], ["2023-01-01"] * 2, _TAXONOMY)
    as_str = sanity_check.count_and_max_date(["110", "440"], ["2023-01-01"] * 2, _TAXONOMY)
    assert as_int.by_category == as_str.by_category
    assert as_int.by_category["unmapped"] == 0


# --- non-integer float/string crm_cd must not silently truncate ------------------


@pytest.mark.parametrize("value", ["624.7", 624.7])
def test_normalize_crm_cd_rejects_non_integer_float(value):
    """int(624.7) truncates silently to 624 — a genuinely malformed crm_cd
    must land in "unmapped", not masquerade as a valid code."""
    assert sanity_check._normalize_crm_cd(value) is None


@pytest.mark.parametrize("value", ["624.0", 624.0])
def test_normalize_crm_cd_accepts_integer_valued_float(value):
    assert sanity_check._normalize_crm_cd(value) == 624


def test_count_and_max_date_non_integer_float_crm_cd_is_unmapped():
    result = sanity_check.count_and_max_date(
        crm_cd_values=[110, "624.7", 624.7], date_rptd_values=[None, None, None], taxonomy=_TAXONOMY
    )
    assert result.by_category["unmapped"] == 2


def test_count_and_max_date_normalizes_iso_and_us_dates_to_same_max():
    """Micro item: bronze is ISO, CSV is MM/DD/YYYY — comparing raw strings
    lexicographically would be meaningless noise, not a real finding.
    Uses "03/25/2023" rather than an ambiguous date like "01/10/2023":
    day=25 is invalid as a month, so only an MM/DD parse succeeds — this
    proves the parser picked MM/DD, it doesn't just happen to agree with a
    DD/MM reading too."""
    result = sanity_check.count_and_max_date(
        crm_cd_values=[110, 110],
        date_rptd_values=["2023-01-05T00:00:00.000", "03/25/2023 12:00:00 AM"],
        taxonomy=_TAXONOMY,
    )
    assert result.max_date_rptd == "2023-03-25"  # the later of the two, unambiguously MM/DD


# --- garbage date input must never raise ------------------------------------------


@pytest.mark.parametrize("value", ["13/45/2023", "", "garbage", None])
def test_normalize_date_rptd_to_iso_returns_none_for_unparseable_input(value):
    assert sanity_check._normalize_date_rptd_to_iso(value) is None


def test_count_and_max_date_garbage_date_row_does_not_raise_and_is_excluded_from_max():
    result = sanity_check.count_and_max_date(
        crm_cd_values=[110, 110],
        date_rptd_values=["garbage", "2023-01-05T00:00:00.000"],
        taxonomy=_TAXONOMY,
    )
    assert result.total == 2  # the garbage-date row is still counted...
    assert result.max_date_rptd == "2023-01-05"  # ...it just doesn't contribute to max


# --- compute_deviation_pct -------------------------------------------------------


def test_compute_deviation_pct_normal_case():
    assert sanity_check.compute_deviation_pct(105, 100) == pytest.approx(5.0)


def test_compute_deviation_pct_both_zero_is_zero_deviation():
    assert sanity_check.compute_deviation_pct(0, 0) == 0.0


def test_compute_deviation_pct_csv_zero_api_positive_is_infinite():
    """This is the signature of the classification disagreeing between
    sources, not an edge case to paper over with an arbitrary number."""
    assert sanity_check.compute_deviation_pct(500, 0) == float("inf")


# --- build_sanity_report ---------------------------------------------------------


def _counts(total: int, **by_category: int) -> sanity_check.CategoryCounts:
    full = {"violent": 0, "property": 0, "vehicle": 0, "excluded": 0, "unmapped": 0}
    full.update(by_category)
    return sanity_check.CategoryCounts(total=total, by_category=full, max_date_rptd=None)


def test_build_sanity_report_all_within_threshold_passes():
    api = _counts(1000, violent=1000)
    csv = _counts(1000, violent=1000)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["gate_passed"] is True
    assert report["severity"] == "pass"


def test_build_sanity_report_minor_deviation_between_threshold_and_alarm():
    api = _counts(1030, violent=1030)  # 3% off csv — over 1.0 threshold, under 5.0 alarm
    csv = _counts(1000, violent=1000)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["gate_passed"] is False
    assert report["severity"] == "minor"


def test_build_sanity_report_severe_deviation_beyond_alarm():
    api = _counts(1100, violent=1100)  # 10% off — beyond the 5.0 alarm
    csv = _counts(1000, violent=1000)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["gate_passed"] is False
    assert report["severity"] == "severe"


def test_build_sanity_report_csv_zero_api_positive_category_is_severe():
    """Through build_sanity_report: inf deviation must drive severity to
    severe, not leave a broken field in the report."""
    api = _counts(1000, violent=500, property=500)
    csv = _counts(500, violent=500, property=0)  # property: csv=0, api=500
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["by_category"]["property"]["deviation_pct"] == "inf"
    assert report["severity"] == "severe"


def test_build_sanity_report_symmetric_unmapped_fails_gate_despite_zero_deviation():
    """The critical case: both sides misclassify the same 20% of rows
    as unmapped, so total/by_category deviation is ~0 — the gate must still
    fail, because the comparison itself isn't trustworthy."""
    api = _counts(1000, violent=800, unmapped=200)
    csv = _counts(1000, violent=800, unmapped=200)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["total"]["deviation_pct"] == 0.0
    assert report["gate_passed"] is False
    assert report["severity"] == "severe"
    assert report["unmapped"]["within_threshold"] is False


def test_build_sanity_report_asymmetric_unmapped_one_side_over_threshold_fails_gate():
    """Only the api side breaks classification (20% unmapped); csv side is
    clean. unmapped_ok is a conjunction of both sides — this exercises the
    branch the symmetric test above does not: one side alone over threshold
    must still fail the gate."""
    api = _counts(1000, violent=800, unmapped=200)
    csv = _counts(1000, violent=1000, unmapped=0)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["unmapped"]["within_threshold"] is False
    assert report["gate_passed"] is False
    assert report["severity"] == "severe"


def test_build_sanity_report_asymmetric_unmapped_csv_side_over_threshold_fails_gate():
    """Same as above, mirrored: csv side breaks, api side is clean."""
    api = _counts(1000, violent=1000, unmapped=0)
    csv = _counts(1000, violent=800, unmapped=200)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["unmapped"]["within_threshold"] is False
    assert report["gate_passed"] is False
    assert report["severity"] == "severe"


def test_build_sanity_report_unmapped_exactly_at_threshold_passes():
    """unmapped_ok uses `<=` — exactly 1.0% (the default threshold) must be
    within, not over. Uses 100 total for an exact 1% (1 row)."""
    api = _counts(100, violent=99, unmapped=1)
    csv = _counts(100, violent=99, unmapped=1)
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["unmapped"]["api_pct"] == pytest.approx(1.0)
    assert report["unmapped"]["within_threshold"] is True
    assert report["gate_passed"] is True


def test_build_sanity_report_max_date_rptd_does_not_affect_gate():
    api = sanity_check.CategoryCounts(
        total=100, by_category={**_counts(100, violent=100).by_category}, max_date_rptd="2024-06-01"
    )
    csv = sanity_check.CategoryCounts(
        total=100, by_category={**_counts(100, violent=100).by_category}, max_date_rptd="2023-01-01"
    )
    report = sanity_check.build_sanity_report(api, csv, "batch-1")
    assert report["gate_passed"] is True
    assert report["max_date_rptd"]["api"] == "2024-06-01"
    assert report["max_date_rptd"]["csv"] == "2023-01-01"
    assert "does not affect gate_passed/severity" in report["max_date_rptd"]["note"]


# --- load_crime_taxonomy ---------------------------------------------------------


def test_load_crime_taxonomy_parses_yaml(tmp_path):
    path = tmp_path / "taxonomy.yml"
    path.write_text(
        yaml.safe_dump(
            {
                "codes": [
                    {"code": 110, "category": "violent"},
                    {"code": 440, "category": "property"},
                ]
            }
        )
    )
    assert sanity_check.load_crime_taxonomy(path) == {110: "violent", 440: "property"}


# --- wiring: run_sanity_check, tiny fixtures only --------------------------------


# max(Date Rptd) of the fixture CSV below, in the same "YYYY-MM-DD" shape
# count_and_max_date normalizes to — matches the REFERENCE_CSV_VINTAGE check
# in run_sanity_check (see test_run_sanity_check_raises_on_csv_vintage_mismatch).
_FIXTURE_CSV_VINTAGE = "2023-01-04"


def _write_fixture_csv(path) -> None:
    path.write_text(
        "Crm Cd,Date Rptd\n"
        "110,01/01/2023 12:00:00 AM\n"
        "110,01/02/2023 12:00:00 AM\n"
        "440,01/03/2023 12:00:00 AM\n"
        "510,01/04/2023 12:00:00 AM\n"
    )


def _write_fixture_taxonomy(path) -> None:
    path.write_text(
        yaml.safe_dump(
            {
                "codes": [
                    {"code": 110, "category": "violent"},
                    {"code": 440, "category": "property"},
                    {"code": 510, "category": "vehicle"},
                ]
            }
        )
    )


def _create_fixture_bronze_incidents(
    warehouse_path, batch_id: str, partition_batch_id: str | None = None
) -> None:
    """Includes BOTH `_ingestion_batch_id` (the ADR-003 §B3
    authoritative row column) and `batch_id` (the hive partition key) —
    the real `bronze_incidents` view has both. `partition_batch_id`
    defaults to the same value as `batch_id` (the normal, bit-for-bit
    case); pass a different value to prove which column
    `_load_bronze_batch_counts` actually filters on."""
    partition_batch_id = batch_id if partition_batch_id is None else partition_batch_id
    with duckdb.connect(str(warehouse_path)) as con:
        con.execute(
            "CREATE TABLE bronze_incidents AS SELECT * FROM (VALUES "
            f"('110','2023-01-01T00:00:00.000','{batch_id}','{partition_batch_id}'), "
            f"('110','2023-01-02T00:00:00.000','{batch_id}','{partition_batch_id}'), "
            f"('440','2023-01-03T00:00:00.000','{batch_id}','{partition_batch_id}'), "
            f"('510','2023-01-04T00:00:00.000','{batch_id}','{partition_batch_id}') "
            ") AS t(crm_cd, date_rptd, _ingestion_batch_id, batch_id)"
        )


def test_load_bronze_batch_counts_filters_on_ingestion_batch_id_not_partition_key(tmp_path):
    """_ingestion_batch_id and batch_id now hold DIFFERENT values —
    proves the query filters on _ingestion_batch_id (ADR-003 §B3,
    authoritative), not on batch_id (the hive partition key)."""
    warehouse_path = tmp_path / "warehouse.duckdb"
    _create_fixture_bronze_incidents(
        warehouse_path, batch_id="real-batch", partition_batch_id="different-partition-value"
    )
    taxonomy_path = tmp_path / "taxonomy.yml"
    _write_fixture_taxonomy(taxonomy_path)
    taxonomy = sanity_check.load_crime_taxonomy(taxonomy_path)

    with duckdb.connect(str(warehouse_path)) as con:
        counts = sanity_check._load_bronze_batch_counts(con, "real-batch", taxonomy)
    assert counts.total == 4  # found via _ingestion_batch_id despite batch_id column differing

    with duckdb.connect(str(warehouse_path)) as con:
        with pytest.raises(sanity_check.SanityCheckError, match="not found"):
            # this is the batch_id (partition key) value — must NOT match
            sanity_check._load_bronze_batch_counts(con, "different-partition-value", taxonomy)


def test_run_sanity_check_wiring_end_to_end_with_tiny_fixtures(tmp_path):
    csv_path = tmp_path / "reference.csv"
    _write_fixture_csv(csv_path)
    taxonomy_path = tmp_path / "taxonomy.yml"
    _write_fixture_taxonomy(taxonomy_path)
    warehouse_path = tmp_path / "warehouse.duckdb"
    _create_fixture_bronze_incidents(warehouse_path, "batch-1")
    reports_dir = tmp_path / "reports"

    report = sanity_check.run_sanity_check(
        batch_id="batch-1",
        csv_path=csv_path,
        warehouse_path=warehouse_path,
        taxonomy_path=taxonomy_path,
        reports_dir=reports_dir,
        expected_csv_vintage=_FIXTURE_CSV_VINTAGE,
    )

    assert report["gate_passed"] is True
    assert report["total"] == {
        "api": 4,
        "csv": 4,
        "deviation_pct": 0.0,
        "within_threshold": True,
        "within_alarm": True,
    }
    written = json.loads((reports_dir / "batch-1_sanity_check.json").read_text())
    assert written == report
    # The field a human reads to decide "two minutes or the weekend" —
    # explicit, not just implied by the full-dict equality above.
    assert "severity" in written
    assert written["severity"] in ("pass", "minor", "severe")


def test_run_sanity_check_raises_on_missing_batch_id(tmp_path):
    csv_path = tmp_path / "reference.csv"
    _write_fixture_csv(csv_path)
    taxonomy_path = tmp_path / "taxonomy.yml"
    _write_fixture_taxonomy(taxonomy_path)
    warehouse_path = tmp_path / "warehouse.duckdb"
    _create_fixture_bronze_incidents(warehouse_path, "batch-1")
    reports_dir = tmp_path / "reports"

    with pytest.raises(sanity_check.SanityCheckError, match="not found"):
        sanity_check.run_sanity_check(
            batch_id="does-not-exist",
            csv_path=csv_path,
            warehouse_path=warehouse_path,
            taxonomy_path=taxonomy_path,
            reports_dir=reports_dir,
            expected_csv_vintage=_FIXTURE_CSV_VINTAGE,
        )

    # no report written for a batch that was never found
    assert not (reports_dir / "does-not-exist_sanity_check.json").exists()


def test_run_sanity_check_raises_on_csv_vintage_mismatch(tmp_path):
    """REFERENCE_CSV_VINTAGE (or here, an explicit expected_csv_vintage) is
    defined as max(Date Rptd) of the reference CSV — if it no longer
    matches what's actually in the file, that's a stale constant (setup
    error), not a data-quality finding, and must be caught before the batch
    comparison runs at all."""
    csv_path = tmp_path / "reference.csv"
    _write_fixture_csv(csv_path)
    taxonomy_path = tmp_path / "taxonomy.yml"
    _write_fixture_taxonomy(taxonomy_path)
    warehouse_path = tmp_path / "warehouse.duckdb"
    _create_fixture_bronze_incidents(warehouse_path, "batch-1")
    reports_dir = tmp_path / "reports"

    with pytest.raises(sanity_check.SanityCheckError, match="does not match"):
        sanity_check.run_sanity_check(
            batch_id="batch-1",
            csv_path=csv_path,
            warehouse_path=warehouse_path,
            taxonomy_path=taxonomy_path,
            reports_dir=reports_dir,
            expected_csv_vintage="1999-12-31",  # deliberately wrong
        )

    assert not (reports_dir / "batch-1_sanity_check.json").exists()
