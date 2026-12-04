"""Bronze ingestion orchestration: Socrata pull -> validate -> write parquet
+ manifest -> refresh the `bronze_incidents` DuckDB view.

See `docs/01-plan.md`, Phase 1, for the acceptance criteria this module
implements, and `docs/decisions/ADR-003-reporting-delay-and-ingestion.md`
§B3 for what bronze keeps and why. `ingestion/schema.py` owns the column
list and the five structural checks (α)-(ε); this module owns
orchestration, lineage metadata, and I/O.

Design decisions specific to this module, preserved here because
`docs/phase1-bronze-plan.md` (the working document they were made in) is
deleted once Phase 1 closes:

- **Memory.** `fetch_all()` accumulates the full pull as `list[dict]`
  before building one `pd.DataFrame` and writing one parquet file — no
  page-by-page streaming write. Measured (2026-07-24, 100k-row live pull,
  `resource.ru_maxrss`): ~4.3-4.5GB peak extrapolated to the real dataset
  size (~1M rows), comfortably under an 8GB threshold, so streaming
  wasn't needed. `del records` right after building the DataFrame, inside
  `run_ingestion_batch()` below, trims a further ~180MB at full scale — modest,
  not the ~2.5GB a naive "records is huge, delete it" argument would
  suggest, because `resource.ru_maxrss` is a monotonic historical peak:
  it can't be lowered retroactively, only prevented from climbing higher
  in later stages.
- **Parquet schema.** `BRONZE_PARQUET_SCHEMA` below is passed explicitly
  to every parquet write. Without it, an all-null optional column (after
  `schema.normalize_optional_columns()`) is written by pyarrow as Arrow
  type `null`, not `string` — so the same column could get a different
  Arrow type in different batches (all-null in one, real values in
  another), which breaks or silently misreads across
  `read_parquet(..., hive_partitioning=true)`. The explicit schema also
  doubles as a type assertion: a column that reaches the write as
  int64/float64 raises `pyarrow.lib.ArrowTypeError` instead of writing a
  mismatched file.
- **Unexpected (upstream) columns.** If the Socrata API ever returns a
  column outside `schema.RAW_API_COLUMNS`, it is dropped, logged
  (`logger.warning`), and recorded in the manifest's `unexpected_columns`
  — never silently absorbed into the parquet schema (that would reopen
  the exact cross-batch schema drift the explicit parquet schema above
  closes) and never a hard failure (a benign upstream addition shouldn't
  block the whole pipeline). **The data for that column is not
  recoverable for that batch** — the only way to capture it is a new
  pull, after `ingestion/schema.py`'s `RAW_API_COLUMNS` /
  `REQUIRED_COLUMNS` / `OPTIONAL_COLUMNS` (and ADR-003 §B3) are updated
  to include it.
- **`pages_fetched`.** Read from `SocrataClient.pages_fetched` after a
  successful pull and recorded in the manifest's `query_params`. It
  counts pages that returned >=1 row; the terminal empty page (pagination
  stop signal) is not counted, and a page slot that needed a retry still
  counts once (see `ingestion/socrata_client.py::SocrataClient.fetch_all`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ingestion import schema
from ingestion.socrata_client import SocrataClient, SocrataError
from src.common.config import REPO_ROOT

logger = logging.getLogger(__name__)

# Every bronze parquet file is written with this schema: all BRONZE_COLUMNS
# as Arrow strings. Computed once at import time. See module docstring,
# "Parquet schema", for why this must be explicit rather than inferred.
BRONZE_PARQUET_SCHEMA = pa.schema([(c, pa.string()) for c in schema.BRONZE_COLUMNS])

# docs/01-plan.md, Phase 1, Acceptance §2(δ) failure hint. Kept as a
# constant (not embedded in ingestion/schema.py's StructuralCheckResult,
# which is frozen) — added only to the *serialized* structural_failure
# report, only for the accumulated_matches_source_count check, only when it
# failed. See _write_structural_failure_report().
_ACCUMULATED_MATCHES_HINT = (
    "mismatch between accumulated rows and source count(1) — could be broken "
    "pagination (retry mid-page dropped/duplicated rows) OR a genuine source "
    "change mid-pull: ADR-003 §B1 measured this dataset at +47 rows vs. the "
    "2025-01-17 CSV vintage on 2026-07-24, so it is not literally frozen; "
    "check pages_fetched and re-run before assuming pagination is at fault"
)


class BronzeIngestionError(RuntimeError):
    """Raised for four distinct failure modes — see `run_ingestion_batch`'s
    `Raises:` section for which is which and what state each one leaves
    behind. Not all of them mean "no data was written"."""


def _validate_bronze_root(bronze_root: Path) -> None:
    """Raises BronzeIngestionError if `bronze_root`'s resolved path would
    break the `read_parquet(...)` glob SQL string built in
    `refresh_bronze_view()`. Cheap and side-effect-free (no I/O beyond
    `.resolve()`), so it's called at the very start of
    `run_ingestion_batch()` — before any Socrata request — and again inside
    `refresh_bronze_view()` itself, since that's a public function that can
    be called independently of a batch run."""
    resolved = str(bronze_root.resolve())
    if "'" in resolved:
        raise BronzeIngestionError(f"bronze_root path contains a quote: {resolved!r}")


def _warn_about_orphaned_tmp_dirs(bronze_root: Path) -> None:
    """Logs (never deletes) any `bronze_root/.tmp-*` directory left behind
    by a crashed `run_ingestion_batch()` call (see that function's
    docstring, "Atomic batch write"). Automatic deletion is deliberately
    not done here: destructive, and unsafe if another ingestion process is
    concurrently mid-write into a `.tmp-` directory of its own. Manual
    cleanup only — this just makes sure it isn't silent."""
    if not bronze_root.exists():
        return
    orphans = sorted(bronze_root.glob(".tmp-*"))
    if not orphans:
        return
    total_bytes = sum(f.stat().st_size for d in orphans for f in d.rglob("*") if f.is_file())
    logger.warning(
        "Found %d orphaned .tmp-* director%s under %s (%.1f MB total) — leftover from a "
        "previous crashed/interrupted batch. NOT deleted automatically (manual cleanup "
        "only): %s",
        len(orphans),
        "y" if len(orphans) == 1 else "ies",
        bronze_root,
        total_bytes / (1024 * 1024),
        [d.name for d in orphans],
    )


def run_ingestion_batch(
    ingestion_config: dict[str, Any],
    config_path: Path,
    bronze_root: Path,
    warehouse_path: Path,
    reports_dir: Path,
    socrata_client: SocrataClient | None = None,
) -> dict[str, Any]:
    """Pull one full snapshot of the Socrata dataset and write it as a new
    bronze batch. See `docs/01-plan.md`, Phase 1, for the acceptance
    criteria this implements.

    Operational sequencing: `.gitignore` excludes `data/` but not
    `reports/` — `reports/ingestion/*_validation.json` is meant to be
    committed (Phase 1 Acceptance §2, sanity-check gate). `_get_git_dirty()`
    runs `git status --porcelain`, which counts untracked files too — so an
    uncommitted report from a *previous* batch makes the *next* batch look
    dirty for a reason that has nothing to do with it. The expected
    sequence is: commit -> run this -> commit the new report. Running this
    repeatedly without committing in between will self-poison `git_dirty`.

    Args:
        ingestion_config: parsed `conf/ingestion.yml`.
        config_path: path to that same file, read again here (raw bytes)
            to compute `config_hash` — a hash of the parsed dict would miss
            comment/whitespace-only changes.
        bronze_root: root of the bronze parquet tree, e.g.
            `REPO_ROOT / "data/bronze/incidents"`.
        warehouse_path: the DuckDB file, e.g.
            `REPO_ROOT / conf["base"]["warehouse_path"]`.
        reports_dir: e.g. `REPO_ROOT / "reports/ingestion"`.
        socrata_client: injectable for tests; a real `SocrataClient` is
            constructed from `ingestion_config["socrata"]` if omitted.

    Returns:
        The manifest dict on success (also written to `_manifest.json`).

    Raises:
        BronzeIngestionError: for four distinct failure modes, not equally
            severe:
            - **Bad `bronze_root`** (fails `_validate_bronze_root`): fails
              immediately, before any Socrata request or filesystem write.
            - **Socrata pull failure, or a failed structural check
              (α)-(ε):** a diagnostic report is written to `reports_dir`
              first; nothing is written under `bronze_root` — the data is
              safe, there's simply none of it yet for this batch.
            - **`os.replace()` failure** (permissions, a same-named
              destination already existing): the fully-written batch stays
              in `bronze_root / f".tmp-{batch_id}"` — complete but not yet
              in its queryable location. The validation report already
              exists in `reports_dir` at this point too (see "Atomic batch
              write" below for why that's written first) — harmless,
              identifiable by `batch_id`.
            - **`refresh_bronze_view()` failure** (a DuckDB-level error —
              `_validate_bronze_root` already rules out the quote case)
              *after* the batch's parquet+manifest have already been
              atomically written: the batch **is** on disk, at its final
              location, `bronze_incidents` is just not (re)pointed at it
              yet. Not a data-loss bug — an index-staleness bug. Re-run
              `refresh_bronze_view(warehouse_path, bronze_root)` by hand;
              do not re-run the whole batch (that would create a second,
              redundant batch_id for the same data).

    Atomic batch write: the parquet file and `_manifest.json` are
    written to a temporary directory (`bronze_root / f".tmp-{batch_id}"` —
    one level below `bronze_root`, NOT inside an `ingest_date=.../` level,
    so it can never accidentally match `refresh_bronze_view`'s two-level
    `*/*/*.parquet` glob — verified empirically, see
    `tests/test_bronze.py`), then moved into place with a single
    `os.replace()`, atomic on the same filesystem. A crash between writing
    the two files, or mid-write of either one, leaves at most an orphaned
    `.tmp-<batch_id>` directory that the view's glob does not see — never a
    half-written `batch_id=...` directory that looks complete but isn't.
    Such orphans are never deleted automatically (`_warn_about_orphaned_tmp_dirs`,
    called at the start of every run) — only logged, since automatic
    deletion would be destructive and unsafe against a concurrent writer.

    The `reports_dir/<batch_id>_validation.json` report is written BEFORE
    `os.replace()`, deliberately: the failure mode of "report exists,
    batch not yet queryable" is harmless and self-identifying by
    `batch_id`; the reverse ordering would risk a fully queryable batch
    with no validation report at all, which nothing about querying
    `bronze_incidents` would reveal.
    """
    pulled_at = datetime.now(UTC)
    ingest_date = pulled_at.date().isoformat()
    batch_id = str(uuid.uuid4())

    _validate_bronze_root(bronze_root)
    _warn_about_orphaned_tmp_dirs(bronze_root)

    git_sha = _get_git_sha()
    git_dirty = _get_git_dirty()
    config_hash = "sha256:" + hashlib.sha256(config_path.read_bytes()).hexdigest()

    logger.info(
        "Starting bronze batch %s (git_sha=%s, git_dirty=%s, config_hash=%s)",
        batch_id,
        git_sha,
        git_dirty,
        config_hash,
    )
    if git_dirty:
        # Policy: record + warn, do not block. An ad-hoc pull with
        # uncommitted changes is a legitimate scenario (e.g. testing before
        # a commit) — blocking it would be disproportionate. Recorded in
        # the manifest so it's clear later that this batch isn't
        # reproducible 1:1 from git_sha alone.
        logger.warning(
            "Working tree is dirty — batch %s is not reproducible 1:1 from git_sha=%s alone.",
            batch_id,
            git_sha,
        )

    reports_dir.mkdir(parents=True, exist_ok=True)
    warehouse_path.parent.mkdir(parents=True, exist_ok=True)

    client = socrata_client or SocrataClient(
        ingestion_config["socrata"],
        max_accumulated_rows=(
            ingestion_config["expected_row_count"]["max"]
            * ingestion_config["max_accumulated_rows_multiplier"]
        ),
    )

    try:
        source_count = client.get_total_count()
        records = client.fetch_all()
    except SocrataError as exc:
        _write_pull_failure_report(
            reports_dir,
            batch_id=batch_id,
            ingest_date=ingest_date,
            pulled_at=pulled_at,
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_hash=config_hash,
            pages_fetched=client.pages_fetched,
            exc=exc,
        )
        raise BronzeIngestionError(f"Socrata pull failed for batch {batch_id}") from exc

    # Raw values are already strings (Socrata JSON) — verified empirically
    # against a live 100k-row pull (2026-07-24): 28/28 columns came back as
    # pandas `str` dtype, zero int64/float64, including columns Socrata's
    # own metadata declares numeric (part_1_2, premis_cd, lat, lon). No
    # casting here.
    df = pd.DataFrame(records)
    del records  # see module docstring, "Memory"

    df["_ingested_at"] = pulled_at.isoformat()  # string, not a datetime object
    df["_ingestion_batch_id"] = batch_id

    results = schema.run_structural_checks(df, ingestion_config["expected_row_count"], source_count)
    if not all(r.passed for r in results):
        failing = [r.name for r in results if not r.passed]
        _write_structural_failure_report(
            reports_dir,
            batch_id=batch_id,
            ingest_date=ingest_date,
            pulled_at=pulled_at,
            git_sha=git_sha,
            git_dirty=git_dirty,
            config_hash=config_hash,
            source_count=source_count,
            results=results,
        )
        logger.error("Structural checks failed for batch %s: %s", batch_id, failing)
        raise BronzeIngestionError(f"Structural checks failed for batch {batch_id}: {failing}")

    # Atomic write staging: see run_ingestion_batch's docstring, "Atomic
    # batch write". tmp_dir sits directly under bronze_root (one level),
    # never under ingest_date=.../ (two levels) — that's what keeps it out
    # of refresh_bronze_view's */*/*.parquet glob if a crash leaves it
    # orphaned.
    final_batch_dir = bronze_root / f"ingest_date={ingest_date}" / f"batch_id={batch_id}"
    tmp_dir = bronze_root / f".tmp-{batch_id}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    final_batch_dir.parent.mkdir(parents=True, exist_ok=True)

    df, normalized_columns = schema.normalize_optional_columns(df)

    # Policy (β): an upstream column outside schema.BRONZE_COLUMNS is
    # dropped, logged, and recorded — never absorbed (would reopen
    # cross-batch schema drift) and never blocking (not corruption). See
    # module docstring, "Unexpected (upstream) columns".
    unexpected_columns = sorted(set(df.columns) - set(schema.BRONZE_COLUMNS))
    if unexpected_columns:
        logger.warning(
            "Batch %s: dropping %d column(s) not in ADR-003 §B3's known list: %s. "
            "This data is NOT recoverable for this batch — only a new pull, after "
            "ingestion/schema.py (and ADR-003 §B3) is updated to include them, "
            "will capture it again.",
            batch_id,
            len(unexpected_columns),
            unexpected_columns,
        )
        df = df.drop(columns=unexpected_columns)

    validation_report = schema.validate_non_structural(df)

    parquet_filename = "part-0000.parquet"
    _write_parquet(df, tmp_dir / parquet_filename)

    data_written_at = datetime.now(UTC)

    manifest = {
        "batch_id": batch_id,
        "ingest_date": ingest_date,
        "pulled_at_utc": pulled_at.isoformat(),
        "data_written_at_utc": data_written_at.isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_hash": config_hash,
        "source_url": _resource_url(ingestion_config["socrata"]),
        "query_params": {
            "order_by": ingestion_config["socrata"]["order_by"],
            "page_size": ingestion_config["socrata"]["page_size"],
            "pages_fetched": client.pages_fetched,
        },
        "source_count": source_count,
        "row_count": len(df),
        "structural_checks": [asdict(r) for r in results],
        "normalized_optional_columns": normalized_columns,
        "unexpected_columns": unexpected_columns,
        "parquet_files": [parquet_filename],
    }
    (tmp_dir / "_manifest.json").write_text(json.dumps(manifest, indent=2))

    # Deliberate ordering: the validation report is written BEFORE the
    # os.replace() below, not after. If a crash happens between them, the
    # result is a validation report in reports_dir for a batch_id that
    # isn't queryable yet — harmless and identifiable by batch_id. The
    # reverse ordering (replace first) would produce the opposite failure:
    # a fully queryable batch in bronze_incidents with NO validation
    # report at all, silently missing data quality information for a batch
    # that looks complete — worse, because nothing about querying
    # bronze_incidents would reveal it.
    validation_output = {
        **validation_report,
        "normalized_optional_columns": normalized_columns,
        "unexpected_columns": unexpected_columns,
        "batch_id": batch_id,
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "row_count": len(df),
        "timestamp": data_written_at.isoformat(),
    }
    (reports_dir / f"{batch_id}_validation.json").write_text(
        json.dumps(validation_output, indent=2)
    )

    # Atomic: single os.replace() from the staging dir into its final,
    # queryable location. Either this succeeds and the batch is complete
    # (parquet + manifest both present), or it doesn't run at all (an
    # earlier exception already propagated) and only .tmp-<batch_id>
    # remains, invisible to refresh_bronze_view's glob. os.replace() itself
    # can still fail (permissions, a same-named destination already
    # existing) — wrapped below so that's a BronzeIngestionError too, not
    # a bare OSError escaping undocumented.
    try:
        os.replace(tmp_dir, final_batch_dir)
    except OSError as exc:
        raise BronzeIngestionError(
            f"Failed to move batch {batch_id} into place ({tmp_dir} -> {final_batch_dir}): {exc}"
        ) from exc

    refresh_bronze_view(warehouse_path, bronze_root)

    return manifest


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Writes `df` restricted+reordered to `schema.BRONZE_COLUMNS`, under
    `BRONZE_PARQUET_SCHEMA`. See module docstring, "Parquet schema"."""
    table = pa.Table.from_pandas(
        df[schema.BRONZE_COLUMNS], schema=BRONZE_PARQUET_SCHEMA, preserve_index=False
    )
    pq.write_table(table, path)


def refresh_bronze_view(warehouse_path: Path, bronze_root: Path) -> None:
    """(Re)creates the `bronze_incidents` view over every parquet file
    under `bronze_root`. Idempotent — safe to call after every batch.

    Returns N x dataset rows after N batches, by design: each batch is an
    independent full snapshot, not an incremental delta (ADR-003 §B).
    Phase 2 dbt models must filter to one `batch_id` explicitly, never
    `SELECT *` on this view directly (`docs/01-plan.md`, Phase 2).
    """
    _validate_bronze_root(bronze_root)
    # resolve() the real directory first, THEN append the glob — resolve()
    # on a path with literal "*" components doesn't have guaranteed
    # symlink-resolution behavior on non-trivial filesystems.
    glob_path = f"{bronze_root.resolve()}/*/*/*.parquet"
    with duckdb.connect(str(warehouse_path)) as con:
        con.execute(
            "CREATE OR REPLACE VIEW bronze_incidents AS "
            f"SELECT * FROM read_parquet('{glob_path}', hive_partitioning=true)"
        )


def _resource_url(socrata_config: dict[str, Any]) -> str:
    return f"https://{socrata_config['domain']}/resource/{socrata_config['dataset_id']}.json"


def _get_git_sha() -> str:
    """Always runs against REPO_ROOT (src.common.config), never the
    process's current working directory. Without an explicit cwd, a caller
    running from elsewhere (or from inside an unrelated git repo — see
    test_refresh_bronze_view_..._survives_cwd_change, which already
    exercises a chdir) would get either a silent "unknown" or, worse, the
    SHA of a different repository entirely — exactly wrong for a field
    whose purpose is reproducibility."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        )
        return result.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def _get_git_dirty() -> bool:
    """Same cwd=REPO_ROOT reasoning as _get_git_sha(). False (not just
    "unknown") if git itself is unavailable — git_sha is already "unknown"
    in that case, so the dirty flag is moot.

    Reports/ingestion/ is tracked (only data/ is gitignored — see
    .gitignore) — see run_ingestion_batch()'s docstring for the operational
    sequencing this implies (commit before pulling, or an uncommitted
    report from a previous batch will make THIS batch look dirty for a
    reason that has nothing to do with it)."""
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            cwd=REPO_ROOT,
        )
        return bool(result.stdout.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _write_pull_failure_report(
    reports_dir: Path,
    *,
    batch_id: str,
    ingest_date: str,
    pulled_at: datetime,
    git_sha: str,
    git_dirty: bool,
    config_hash: str,
    pages_fetched: int,
    exc: Exception,
) -> None:
    report = {
        "batch_id": batch_id,
        "ingest_date": ingest_date,
        "pulled_at_utc": pulled_at.isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_hash": config_hash,
        "pages_fetched": pages_fetched,
        "error_type": type(exc).__name__,
        "error_message": str(exc),
    }
    (reports_dir / f"{batch_id}_pull_failure.json").write_text(json.dumps(report, indent=2))


def _write_structural_failure_report(
    reports_dir: Path,
    *,
    batch_id: str,
    ingest_date: str,
    pulled_at: datetime,
    git_sha: str,
    git_dirty: bool,
    config_hash: str,
    source_count: int,
    results: list[schema.StructuralCheckResult],
) -> None:
    check_dicts = [asdict(r) for r in results]
    for check_dict in check_dicts:
        if check_dict["name"] == "accumulated_matches_source_count" and not check_dict["passed"]:
            check_dict["hint"] = _ACCUMULATED_MATCHES_HINT
    report = {
        "batch_id": batch_id,
        "ingest_date": ingest_date,
        "pulled_at_utc": pulled_at.isoformat(),
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "config_hash": config_hash,
        "source_count": source_count,
        "structural_checks": check_dicts,
    }
    (reports_dir / f"{batch_id}_structural_failure.json").write_text(json.dumps(report, indent=2))
