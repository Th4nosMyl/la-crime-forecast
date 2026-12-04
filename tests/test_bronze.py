"""Tests for ingestion.bronze. No network — a fake SocrataClient stand-in is
injected. All file I/O happens under pytest's tmp_path, starting from
completely empty directories (nothing pre-created — a clean clone has none
of these paths yet), per docs/01-plan.md Phase 1 Acceptance §2.
"""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from ingestion import bronze, schema
from ingestion.socrata_client import SocrataError

# --- fixtures and helpers -----------------------------------------------------


class FakeSocrataClient:
    """Stand-in for SocrataClient — no network, fully scripted."""

    def __init__(
        self,
        records: list[dict],
        source_count: int | None = None,
        pages_fetched: int = 1,
        raise_on_fetch: Exception | None = None,
        raise_on_count: Exception | None = None,
    ) -> None:
        self._records = records
        self._source_count = source_count if source_count is not None else len(records)
        self.pages_fetched = pages_fetched
        self._raise_on_fetch = raise_on_fetch
        self._raise_on_count = raise_on_count
        self.calls: list[str] = []  # proves whether any request was made

    def get_total_count(self) -> int:
        self.calls.append("get_total_count")
        if self._raise_on_count:
            raise self._raise_on_count
        return self._source_count

    def fetch_all(self) -> list[dict]:
        self.calls.append("fetch_all")
        if self._raise_on_fetch:
            raise self._raise_on_fetch
        return self._records


def _valid_record(dr_no: str, **overrides) -> dict:
    """A minimal, schema-clean raw API record. Socrata omits null-valued
    keys entirely, so None-valued overrides are filtered out — passing
    e.g. crm_cd_4=None (the default) simulates real absence."""
    base = {
        "dr_no": dr_no,
        "date_rptd": "2023-01-01T00:00:00.000",
        "date_occ": "2023-01-01T00:00:00.000",
        "time_occ": "1200",
        "area": "01",
        "area_name": "Central",
        "rpt_dist_no": "0100",
        "part_1_2": "1",
        "crm_cd": "110",
        "crm_cd_desc": "CRIMINAL HOMICIDE",
        "mocodes": "0400",
        "vict_age": "25",
        "vict_sex": "M",
        "vict_descent": "H",
        "premis_cd": "101",
        "premis_desc": "STREET",
        "weapon_used_cd": "400",
        "weapon_desc": "STRONG-ARM",
        "status": "IC",
        "status_desc": "Invest Cont",
        "crm_cd_1": "110",
        "crm_cd_2": None,
        "crm_cd_3": None,
        "crm_cd_4": None,
        "location": "100 MAIN ST",
        "cross_street": None,
        "lat": "34.05",
        "lon": "-118.25",
    }
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not None}


@pytest.fixture
def ingestion_config() -> dict:
    return {
        "socrata": {
            "domain": "data.lacity.org",
            "dataset_id": "2nrs-mtv8",
            "page_size": 50000,
            "order_by": ":id",
            "connect_timeout_seconds": 10,
            "read_timeout_seconds": 60,
            "max_retries": 5,
            "backoff_base_seconds": 2,
            "backoff_max_seconds": 60,
        },
        "expected_row_count": {"min": 1, "max": 100},
        "max_accumulated_rows_multiplier": 2,
    }


@pytest.fixture
def config_path(tmp_path: Path, ingestion_config: dict) -> Path:
    path = tmp_path / "ingestion.yml"
    path.write_text(yaml.safe_dump(ingestion_config))
    return path


@pytest.fixture
def paths(tmp_path: Path) -> dict[str, Path]:
    """Nothing here pre-exists — a clean clone has none of these paths yet."""
    return {
        "bronze_root": tmp_path / "data" / "bronze" / "incidents",
        "warehouse_path": tmp_path / "data" / "warehouse.duckdb",
        "reports_dir": tmp_path / "reports" / "ingestion",
    }


def _run(ingestion_config, config_path, paths, client) -> dict:
    return bronze.run_ingestion_batch(
        ingestion_config,
        config_path,
        paths["bronze_root"],
        paths["warehouse_path"],
        paths["reports_dir"],
        socrata_client=client,
    )


def _batch_dir(paths: dict[str, Path], manifest: dict) -> Path:
    return (
        paths["bronze_root"]
        / f"ingest_date={manifest['ingest_date']}"
        / f"batch_id={manifest['batch_id']}"
    )


# --- happy path ----------------------------------------------------------------


def test_happy_path_creates_all_expected_files_in_empty_tmp_path(
    ingestion_config, config_path, paths
):
    client = FakeSocrataClient([_valid_record("1"), _valid_record("2")])

    manifest = _run(ingestion_config, config_path, paths, client)

    batch_dir = _batch_dir(paths, manifest)
    assert (batch_dir / "part-0000.parquet").exists()
    assert (batch_dir / "_manifest.json").exists()
    assert (paths["reports_dir"] / f"{manifest['batch_id']}_validation.json").exists()
    assert paths["warehouse_path"].exists()
    assert manifest["row_count"] == 2
    assert manifest["source_count"] == 2
    assert manifest["normalized_optional_columns"]  # crm_cd_2/3/4/cross_street were absent
    assert manifest["unexpected_columns"] == []
    assert all(r["passed"] for r in manifest["structural_checks"])


# --- all-string invariant, explicit parquet schema ----------------------------


def test_all_columns_written_as_string_type(ingestion_config, config_path, paths):
    client = FakeSocrataClient([_valid_record("1"), _valid_record("2")])
    manifest = _run(ingestion_config, config_path, paths, client)

    read_schema = pq.read_schema(_batch_dir(paths, manifest) / "part-0000.parquet")

    assert {f.name for f in read_schema} == set(schema.BRONZE_COLUMNS)
    for field in read_schema:
        assert field.type == pa.string(), f"{field.name} is {field.type}, not string"


def test_mixed_null_optional_column_across_batches_reads_as_string_in_view(
    ingestion_config, config_path, paths
):
    """Regression test: batch A has crm_cd_4 entirely absent
    (all-null after normalize_optional_columns), batch B has real values —
    the view must read both without error, with a consistent string type."""
    client_a = FakeSocrataClient([_valid_record("1"), _valid_record("2")])
    _run(ingestion_config, config_path, paths, client_a)

    client_b = FakeSocrataClient(
        [_valid_record("3", crm_cd_4="998"), _valid_record("4", crm_cd_4="999")]
    )
    _run(ingestion_config, config_path, paths, client_b)

    with duckdb.connect(str(paths["warehouse_path"])) as con:
        rows = con.execute("SELECT crm_cd_4 FROM bronze_incidents ORDER BY dr_no").fetchall()

    assert rows == [(None,), (None,), ("998",), ("999",)]


def test_write_parquet_raises_on_non_string_column_instead_of_silently_writing(tmp_path):
    """The last enforcement point for the all-string invariant: a column
    that reaches _write_parquet as a non-string dtype must raise, not be
    silently written with a mismatched type."""
    df = pd.DataFrame({c: ["x"] for c in schema.BRONZE_COLUMNS})
    df["lat"] = pd.Series([34], dtype="int64")

    with pytest.raises(pa.lib.ArrowTypeError):
        bronze._write_parquet(df, tmp_path / "out.parquet")


# --- config_hash ---------------------------------------------------------------


def test_config_hash_changes_when_config_file_content_changes(tmp_path, ingestion_config, paths):
    path_a = tmp_path / "a.yml"
    path_a.write_text("a: 1\n")
    path_b = tmp_path / "b.yml"
    path_b.write_text("a: 2\n")

    manifest_a = _run(ingestion_config, path_a, paths, FakeSocrataClient([_valid_record("1")]))
    manifest_b = _run(ingestion_config, path_b, paths, FakeSocrataClient([_valid_record("2")]))

    assert manifest_a["config_hash"] != manifest_b["config_hash"]
    assert manifest_a["config_hash"].startswith("sha256:")


# --- query_params ----------------------------------------------------------------


def test_manifest_query_params_reflect_client(ingestion_config, config_path, paths):
    client = FakeSocrataClient([_valid_record("1")], pages_fetched=7)

    manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["query_params"] == {
        "order_by": ingestion_config["socrata"]["order_by"],
        "page_size": ingestion_config["socrata"]["page_size"],
        "pages_fetched": 7,
    }


# --- ingest_date / pulled_at, single time source ----------------------------------


def test_ingest_date_is_derived_from_pulled_at(ingestion_config, config_path, paths):
    from datetime import datetime

    manifest = _run(ingestion_config, config_path, paths, FakeSocrataClient([_valid_record("1")]))

    pulled_at = datetime.fromisoformat(manifest["pulled_at_utc"])
    assert manifest["ingest_date"] == pulled_at.date().isoformat()


# --- pull failure -------------------------------------------------------------------


def test_pull_failure_writes_report_with_pages_fetched_and_raises(
    ingestion_config, config_path, paths
):
    client = FakeSocrataClient([], pages_fetched=3, raise_on_fetch=SocrataError("boom mid-pull"))

    with pytest.raises(bronze.BronzeIngestionError):
        _run(ingestion_config, config_path, paths, client)

    assert not paths["bronze_root"].exists()
    reports = list(paths["reports_dir"].glob("*_pull_failure.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["pages_fetched"] == 3
    assert report["error_type"] == "SocrataError"
    assert "boom mid-pull" in report["error_message"]


def test_get_total_count_failure_also_writes_pull_failure_report(
    ingestion_config, config_path, paths
):
    client = FakeSocrataClient([], raise_on_count=SocrataError("count failed"))

    with pytest.raises(bronze.BronzeIngestionError):
        _run(ingestion_config, config_path, paths, client)

    assert not paths["bronze_root"].exists()
    reports = list(paths["reports_dir"].glob("*_pull_failure.json"))
    assert len(reports) == 1


# --- structural failure + hint -------------------------------------------------------


def test_structural_failure_writes_report_without_normalized_optional_columns_key(
    ingestion_config, config_path, paths
):
    # deliberate mismatch between source_count and the actual pulled rows -> (δ) fails
    client = FakeSocrataClient([_valid_record("1"), _valid_record("2")], source_count=999)

    with pytest.raises(bronze.BronzeIngestionError):
        _run(ingestion_config, config_path, paths, client)

    assert not paths["bronze_root"].exists()
    reports = list(paths["reports_dir"].glob("*_structural_failure.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())

    assert "normalized_optional_columns" not in report
    checks_by_name = {c["name"]: c for c in report["structural_checks"]}
    assert checks_by_name["accumulated_matches_source_count"]["passed"] is False
    assert "hint" in checks_by_name["accumulated_matches_source_count"]
    assert "ADR-003 §B1" in checks_by_name["accumulated_matches_source_count"]["hint"]
    # (δ) is the only check that failed here — no other check gets a hint
    for name, check in checks_by_name.items():
        if name != "accumulated_matches_source_count":
            assert "hint" not in check


# --- git_dirty ------------------------------------------------------------------------


def test_git_dirty_is_recorded_but_does_not_block(
    monkeypatch, caplog, ingestion_config, config_path, paths
):
    monkeypatch.setattr(bronze, "_get_git_dirty", lambda: True)
    client = FakeSocrataClient([_valid_record("1")])

    with caplog.at_level("WARNING"):
        manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["git_dirty"] is True
    assert any("dirty" in record.message.lower() for record in caplog.records)


# --- two consecutive batches, view semantics -------------------------------------------


def test_two_batches_view_shows_both_no_overwrite(ingestion_config, config_path, paths):
    manifest_a = _run(
        ingestion_config,
        config_path,
        paths,
        FakeSocrataClient([_valid_record("1"), _valid_record("2")]),
    )
    manifest_b = _run(
        ingestion_config,
        config_path,
        paths,
        FakeSocrataClient([_valid_record("3"), _valid_record("4")]),
    )

    assert manifest_a["batch_id"] != manifest_b["batch_id"]
    assert _batch_dir(paths, manifest_a).exists()
    assert _batch_dir(paths, manifest_b).exists()

    with duckdb.connect(str(paths["warehouse_path"])) as con:
        count = con.execute("SELECT COUNT(*) FROM bronze_incidents").fetchone()[0]
    assert count == 4


# --- refresh_bronze_view absolute path ---------------------------------------------------


def test_refresh_bronze_view_resolves_relative_bronze_root_and_survives_cwd_change(
    tmp_path, monkeypatch, ingestion_config, config_path
):
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    relative_bronze_root = Path("data/bronze/incidents")  # relative to workdir
    warehouse_path = workdir / "data" / "warehouse.duckdb"
    reports_dir = workdir / "reports" / "ingestion"

    bronze.run_ingestion_batch(
        ingestion_config,
        config_path,
        relative_bronze_root,
        warehouse_path,
        reports_dir,
        socrata_client=FakeSocrataClient([_valid_record("1")]),
    )

    other_dir = tmp_path / "elsewhere"
    other_dir.mkdir()
    monkeypatch.chdir(other_dir)

    with duckdb.connect(str(warehouse_path)) as con:
        count = con.execute("SELECT COUNT(*) FROM bronze_incidents").fetchone()[0]
    assert count == 1


# --- bit-for-bit batch_id <-> _ingestion_batch_id -------------------------------------


def test_ingestion_batch_id_matches_partition_key_bit_for_bit(ingestion_config, config_path, paths):
    client = FakeSocrataClient([_valid_record("1"), _valid_record("2")])
    manifest = _run(ingestion_config, config_path, paths, client)

    with duckdb.connect(str(paths["warehouse_path"])) as con:
        rows = con.execute(
            "SELECT DISTINCT batch_id, _ingestion_batch_id FROM bronze_incidents"
        ).fetchall()

    assert rows == [(manifest["batch_id"], manifest["batch_id"])]


# --- data_written_at_utc ------------------------------------------------------------------


def test_data_written_at_utc_present_and_matches_on_disk_manifest(
    ingestion_config, config_path, paths
):
    client = FakeSocrataClient([_valid_record("1")])
    manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["data_written_at_utc"]
    on_disk = json.loads((_batch_dir(paths, manifest) / "_manifest.json").read_text())
    assert on_disk["data_written_at_utc"] == manifest["data_written_at_utc"]


# --- unexpected upstream columns ---------------------------------------------------------


def test_unexpected_column_is_dropped_recorded_and_does_not_block(
    caplog, ingestion_config, config_path, paths
):
    record = _valid_record("1")
    record["totally_new_field"] = "surprise"
    client = FakeSocrataClient([record])

    with caplog.at_level("WARNING"):
        manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["unexpected_columns"] == ["totally_new_field"]

    read_schema = pq.read_schema(_batch_dir(paths, manifest) / "part-0000.parquet")
    assert "totally_new_field" not in {f.name for f in read_schema}
    assert any("totally_new_field" in record.message for record in caplog.records)


# --- git commands run against REPO_ROOT, not the process cwd -----------------------------


def test_git_sha_is_real_repo_sha_even_after_chdir_to_non_git_tmp_path(
    tmp_path, monkeypatch, ingestion_config, config_path, paths
):
    import subprocess

    from src.common.config import REPO_ROOT

    expected_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    ).stdout.strip()

    monkeypatch.chdir(tmp_path)  # tmp_path itself is not a git repo
    client = FakeSocrataClient([_valid_record("1")])

    manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["git_sha"] == expected_sha
    assert manifest["git_sha"] != "unknown"


def test_git_dirty_is_computed_against_repo_root_even_after_chdir(
    tmp_path, monkeypatch, ingestion_config, config_path, paths
):
    import subprocess

    from src.common.config import REPO_ROOT

    expected_dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        ).stdout.strip()
    )

    monkeypatch.chdir(tmp_path)
    client = FakeSocrataClient([_valid_record("1")])

    manifest = _run(ingestion_config, config_path, paths, client)

    assert manifest["git_dirty"] == expected_dirty


# --- bad bronze_root fails before any client request -------------------------------------


def test_bad_bronze_root_fails_before_any_client_request(tmp_path, ingestion_config, config_path):
    bad_bronze_root = tmp_path / "weird'quote" / "bronze"
    warehouse_path = tmp_path / "warehouse.duckdb"
    reports_dir = tmp_path / "reports"
    client = FakeSocrataClient([_valid_record("1")])

    with pytest.raises(bronze.BronzeIngestionError):
        bronze.run_ingestion_batch(
            ingestion_config,
            config_path,
            bad_bronze_root,
            warehouse_path,
            reports_dir,
            socrata_client=client,
        )

    assert client.calls == []
    assert not reports_dir.exists()


def test_refresh_bronze_view_also_validates_bronze_root_independently(tmp_path):
    bad_bronze_root = tmp_path / "weird'quote" / "bronze"
    warehouse_path = tmp_path / "warehouse.duckdb"

    with pytest.raises(bronze.BronzeIngestionError):
        bronze.refresh_bronze_view(warehouse_path, bad_bronze_root)


# --- atomic batch write -------------------------------------------------------------------


def test_interrupted_manifest_write_leaves_no_final_batch_directory(
    monkeypatch, ingestion_config, config_path, paths
):
    """A crash between writing the parquet file and the manifest (or mid-write
    of either) must never leave a `batch_id=...` directory that *looks*
    complete but isn't — read_parquet(..., hive_partitioning=true) would
    silently pick it up on the next successful batch otherwise."""
    original_write_text = Path.write_text

    def flaky_write_text(self, *args, **kwargs):
        if self.name == "_manifest.json":
            raise OSError("simulated crash mid-write")
        return original_write_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", flaky_write_text)
    client = FakeSocrataClient([_valid_record("1")])

    with pytest.raises(OSError):
        _run(ingestion_config, config_path, paths, client)

    # no batch_id=... directory anywhere under bronze_root
    assert list(paths["bronze_root"].glob("*/*/*.parquet")) == []
    assert list(paths["bronze_root"].glob("*/batch_id=*")) == []
    # at most an orphaned .tmp- dir remains, and it is not on the glob
    # refresh_bronze_view uses (verified directly, not just by construction)
    view_glob = list(paths["bronze_root"].glob("*/*/*.parquet"))
    for tmp_dir in paths["bronze_root"].glob(".tmp-*"):
        assert list(tmp_dir.glob("*.parquet"))  # the orphan does have the file...
    assert view_glob == []  # ...but is invisible to the 2-level glob the view uses


# --- orphaned .tmp-* dirs are logged, never auto-deleted ---------------------------------


def test_preexisting_orphan_tmp_dir_is_logged_and_left_untouched(
    caplog, ingestion_config, config_path, paths
):
    orphan_dir = paths["bronze_root"] / ".tmp-some-old-crashed-batch"
    orphan_dir.mkdir(parents=True)
    (orphan_dir / "part-0000.parquet").write_bytes(b"not a real parquet file, just bytes")

    client = FakeSocrataClient([_valid_record("1")])
    with caplog.at_level("WARNING"):
        manifest = _run(ingestion_config, config_path, paths, client)

    # the batch completes normally, unaffected by the orphan
    assert _batch_dir(paths, manifest).exists()
    # the orphan is untouched — not deleted, not moved
    assert orphan_dir.exists()
    assert (orphan_dir / "part-0000.parquet").exists()
    # and its presence was logged
    assert any(
        "orphaned" in record.message and ".tmp-some-old-crashed-batch" in record.message
        for record in caplog.records
    )
