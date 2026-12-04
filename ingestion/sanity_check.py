"""Sanity check: compares a bronze batch against the reference CSV.

docs/01-plan.md, Phase 1, Acceptance §3 (blocking gate) / §7 of the Phase 1
plan. Manual, one-time step — run once
against a real batch after the first real `run_ingest.py` pull, NOT part of
the automated test suite (tests/test_sanity_check.py exercises everything
except the actual CSV/DuckDB reads with small fixtures — see that file's
docstring).

Split deliberately: `count_and_max_date`,
`compute_deviation_pct`, `build_sanity_report`, `load_crime_taxonomy` are
pure functions, 100% unit-testable with fixtures. `_load_reference_csv_counts`,
`_load_bronze_batch_counts`, `run_sanity_check`, `main` are the "touches the
real source" layer — thin wiring around the pure functions, not
independently retested.

Two deliberate deviations from an earlier, pre-schema.py sketch of this
file, noted here since they don't match the original plan text:
- No `conf/field_mapping.yml`. Only two CSV column names are ever needed
  (`Crm Cd`, `Date Rptd`) with exactly one caller (this file) — a whole
  YAML file for two name pairs would be premature abstraction. They're
  module constants below instead.
- `main()` takes one required CLI argument, `batch_id`. This is the one
  file in the phase where that's a real need, not a YAGNI violation: unlike
  `run_ingest.py` (which always creates exactly one new batch and needs no
  parameters), this script inherently needs to know WHICH already-written
  batch to check, and — matching the project's standing rule against
  implicit "latest" (docs/01-plan.md, Phase 2 note) — it is never guessed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from src.common.config import CONF_DIR, REPO_ROOT, load_config
from src.common.logging import setup_logging

logger = logging.getLogger(__name__)

# Only used here — see module docstring for why this isn't conf/field_mapping.yml.
_CSV_CRM_CD_COLUMN = "Crm Cd"
_CSV_DATE_RPTD_COLUMN = "Date Rptd"

REFERENCE_CSV_RELATIVE_PATH = Path("reference/source/Crime-Data-LAPD.csv")
# Date Rptd max in that file, per ADR-003 §A ("Vintage του CSV"). A single
# named constant instead of a literal buried in build_sanity_report —
# update this if reference/source/Crime-Data-LAPD.csv is ever replaced.
REFERENCE_CSV_VINTAGE = "2025-01-17"

_CATEGORIES = ("violent", "property", "vehicle", "excluded")

# docs/01-plan.md, Phase 1 Acceptance §3 / blocking-gate section — this
# number is not an independent default, it IS that documented threshold.
DEFAULT_THRESHOLD_PCT = 1.0
# Beyond this, it's not "probably retro-edits", it's "stop and investigate".
# Not derived from an external source — implementer's choice, no empirical
# basis (unlike DEFAULT_THRESHOLD_PCT above, which is anchored to 01-plan.md).
DEFAULT_ALARM_PCT = 5.0
# Independent of deviation: high unmapped on either side means the
# comparison itself isn't trustworthy, regardless of what the per-category
# deviations say. Not derived from an external source — implementer's
# choice, no empirical basis.
DEFAULT_UNMAPPED_THRESHOLD_PCT = 1.0

_EXIT_CODE_BY_SEVERITY = {"pass": 0, "minor": 1, "severe": 3}


class SanityCheckError(RuntimeError):
    """Raised for operator/setup errors — batch_id not found, missing
    config, CSV/DB I/O failure. Caught in main() -> exit code 2, same
    spirit as run_ingest.py's ConfigError: "fix your invocation", not a
    data-quality finding (those go through gate_passed/severity instead,
    exit codes 0/1/3)."""


@dataclass(frozen=True)
class CategoryCounts:
    total: int
    by_category: dict[str, int]  # violent/property/vehicle/excluded/unmapped, always all 5 keys
    max_date_rptd: str | None  # "YYYY-MM-DD", or None if no rows had a parseable date


# --- pure, unit-tested with fixtures ------------------------------------------


def _normalize_crm_cd(value: Any) -> int | None:
    """Coerces int/float/str representations of a crm_cd to a canonical
    int, or None if unparseable. Needed because the two sources disagree
    on representation by construction: bronze is all-string
    (`"624"`), while a naively-read CSV column comes back as int64 or
    float64 (`624` or `624.0` if any row has a missing value). Without
    this, a pure dtype difference — not a real classification
    disagreement — would show up as spurious "unmapped" rows on one side
    only, exactly the kind of silent mismatch this whole phase keeps
    running into.

    A float (or a string that only parses as a float) is accepted ONLY
    when it has no fractional part (`624.0` -> `624`) — `624.7` -> `None`.
    `int(624.7)` truncates silently to `624`, which would make a
    genuinely malformed crm_cd value quietly masquerade as a valid code
    instead of landing in "unmapped" where it belongs.
    """
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value != value or not value.is_integer():  # NaN, or has a fractional part
            return None
        return int(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        as_float = float(text)
    except ValueError:
        return None
    if as_float != as_float or not as_float.is_integer():
        return None
    return int(as_float)


def _normalize_date_rptd_to_iso(value: Any) -> str | None:
    """max_date_rptd is informational only, but the two sources format
    dates differently — bronze/API is ISO ("2023-01-01T00:00:00.000"), the
    CSV is US-format ("03/01/2020 12:00:00 AM") — and comparing those two
    string shapes lexicographically would produce a meaningless "finding"
    (a US-format string can sort before or after an ISO one for reasons
    that have nothing to do with the actual dates). Normalizes both to
    "YYYY-MM-DD" before any comparison."""
    if value is None:
        return None
    if isinstance(value, float) and value != value:  # NaN
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) >= 10 and text[4] == "-" and text[7] == "-":
        return text[:10]  # already ISO-prefixed (bronze/API)
    try:
        return datetime.strptime(text.split(" ")[0], "%m/%d/%Y").date().isoformat()
    except ValueError:
        return None


def count_and_max_date(
    crm_cd_values: Iterable[Any], date_rptd_values: Iterable[Any], taxonomy: dict[int, str]
) -> CategoryCounts:
    """Source-agnostic: the same function counts CSV rows and bronze rows.
    A crm_cd that doesn't normalize to an int, or normalizes to a code
    absent from `taxonomy`, goes into the "unmapped" bucket rather than
    raising or being silently dropped — an unexpectedly large "unmapped"
    count is itself the finding (see build_sanity_report's own unmapped
    threshold, independent of deviation_pct)."""
    by_category: dict[str, int] = defaultdict(int)
    total = 0
    max_date: str | None = None
    for crm_cd_raw, date_rptd_raw in zip(crm_cd_values, date_rptd_values, strict=True):
        total += 1
        code = _normalize_crm_cd(crm_cd_raw)
        category = "unmapped" if code is None else taxonomy.get(code, "unmapped")
        by_category[category] += 1
        iso_date = _normalize_date_rptd_to_iso(date_rptd_raw)
        if iso_date is not None and (max_date is None or iso_date > max_date):
            max_date = iso_date
    for category in (*_CATEGORIES, "unmapped"):
        by_category.setdefault(category, 0)
    return CategoryCounts(total=total, by_category=dict(by_category), max_date_rptd=max_date)


def compute_deviation_pct(api_count: int, csv_count: int) -> float:
    """% deviation of api_count from csv_count (csv as the reference
    denominator).

    csv_count == 0 and api_count == 0: 0.0 — nothing to compare, no
    deviation.
    csv_count == 0 and api_count > 0: NOT an edge case to paper over
    with an arbitrary number — it's the exact signature of the
    classification disagreeing between sources for this category. Returns
    float("inf") so it fails the ">alarm_pct" severity check the same way
    any other large deviation would, with no separate code path needed.
    """
    if csv_count == 0:
        return 0.0 if api_count == 0 else float("inf")
    return abs(api_count - csv_count) / csv_count * 100


def load_crime_taxonomy(path: Path) -> dict[int, str]:
    """Parses conf/crime_taxonomy.yml into {code: category}. The file's own
    correctness against ADR-002 is tests/test_crime_taxonomy.py's job —
    this only tests the parsing here."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {entry["code"]: entry["category"] for entry in data["codes"]}


def _comparison(
    api_count: int, csv_count: int, threshold_pct: float, alarm_pct: float
) -> dict[str, Any]:
    deviation = compute_deviation_pct(api_count, csv_count)
    return {
        "api": api_count,
        "csv": csv_count,
        # Type boundary for consumers of this report (Phase 2): this field
        # is a JSON float, EXCEPT when csv_count == 0 and api_count > 0, in
        # which case it's the string "inf" (JSON has no literal infinity).
        "deviation_pct": deviation if math.isfinite(deviation) else "inf",
        "within_threshold": deviation <= threshold_pct,
        "within_alarm": deviation <= alarm_pct,
    }


def build_sanity_report(
    api_counts: CategoryCounts,
    csv_counts: CategoryCounts,
    batch_id: str,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    alarm_pct: float = DEFAULT_ALARM_PCT,
    unmapped_threshold_pct: float = DEFAULT_UNMAPPED_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Takes two already-computed CategoryCounts, builds the full report
    dict, decides gate_passed/severity. Never touches a file or a database
    connection — the one non-deterministic element is the `checked_at_utc`
    wall-clock timestamp below, nothing else."""
    total_cmp = _comparison(api_counts.total, csv_counts.total, threshold_pct, alarm_pct)
    by_category_cmp = {
        category: _comparison(
            api_counts.by_category.get(category, 0),
            csv_counts.by_category.get(category, 0),
            threshold_pct,
            alarm_pct,
        )
        for category in _CATEGORIES
    }

    # unmapped gets its own threshold, independent of deviation_pct — a
    # symmetric classification break on both sides would otherwise show up
    # as ~0 deviation and pass the gate while the comparison itself is
    # meaningless.
    api_unmapped_pct = (
        api_counts.by_category.get("unmapped", 0) / api_counts.total * 100
        if api_counts.total
        else 0.0
    )
    csv_unmapped_pct = (
        csv_counts.by_category.get("unmapped", 0) / csv_counts.total * 100
        if csv_counts.total
        else 0.0
    )
    unmapped_ok = (
        api_unmapped_pct <= unmapped_threshold_pct and csv_unmapped_pct <= unmapped_threshold_pct
    )

    all_within_threshold = total_cmp["within_threshold"] and all(
        c["within_threshold"] for c in by_category_cmp.values()
    )
    any_beyond_alarm = (not total_cmp["within_alarm"]) or any(
        not c["within_alarm"] for c in by_category_cmp.values()
    )

    gate_passed = all_within_threshold and unmapped_ok
    if gate_passed:
        severity = "pass"
    elif any_beyond_alarm or not unmapped_ok:
        severity = "severe"
    else:
        severity = "minor"

    return {
        "batch_id": batch_id,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "reference_csv": str(REFERENCE_CSV_RELATIVE_PATH),
        "reference_csv_vintage": REFERENCE_CSV_VINTAGE,
        "threshold_pct": threshold_pct,
        "alarm_pct": alarm_pct,
        "unmapped_threshold_pct": unmapped_threshold_pct,
        "total": total_cmp,
        "by_category": by_category_cmp,
        "unmapped": {
            "api_pct": api_unmapped_pct,
            "csv_pct": csv_unmapped_pct,
            "within_threshold": unmapped_ok,
        },
        "max_date_rptd": {
            "api": api_counts.max_date_rptd,
            "csv": csv_counts.max_date_rptd,
            "note": (
                "informational only — does not affect gate_passed/severity. "
                "A later API value than CSV would indicate LAPD is still "
                "logging late-reported incidents (ADR-003 §A1)."
            ),
        },
        "gate_passed": gate_passed,
        "severity": severity,
    }


# --- touches the real source — not retested beyond thin wiring ----------------


def _load_reference_csv_counts(csv_path: Path, taxonomy: dict[int, str]) -> CategoryCounts:
    try:
        df = pd.read_csv(
            csv_path,
            usecols=[_CSV_CRM_CD_COLUMN, _CSV_DATE_RPTD_COLUMN],
            dtype={_CSV_CRM_CD_COLUMN: str},  # force string, matching bronze's own dtype
        )
    except (OSError, ValueError) as exc:
        # OSError: file missing/unreadable. ValueError: the common base of
        # pandas' own parse failures (ParserError, EmptyDataError both
        # subclass it) and of a missing usecols column — all mean "broken/
        # wrong file", a setup error, not a data-quality finding. Deliberately
        # not broader (Exception): that would also swallow our own bugs
        # (KeyError/TypeError) and mislabel them as "broken CSV".
        raise SanityCheckError(f"Failed to read reference CSV {csv_path}: {exc}") from exc
    return count_and_max_date(df[_CSV_CRM_CD_COLUMN], df[_CSV_DATE_RPTD_COLUMN], taxonomy)


def _load_bronze_batch_counts(
    con: duckdb.DuckDBPyConnection, batch_id: str, taxonomy: dict[int, str]
) -> CategoryCounts:
    # Check existence explicitly and first — WHERE _ingestion_batch_id
    # matching zero rows would otherwise silently become "total=0", read as
    # a 100% deviation finding ("the dataset shrank") instead of what it
    # actually is: the wrong batch_id.
    (count,) = con.execute(
        "SELECT COUNT(*) FROM bronze_incidents WHERE _ingestion_batch_id = ?", [batch_id]
    ).fetchone()
    if count == 0:
        raise SanityCheckError(
            f"batch_id {batch_id!r} not found in bronze_incidents — check the value; "
            "this is an invocation error, not a data quality finding."
        )
    rows = con.execute(
        "SELECT crm_cd, date_rptd FROM bronze_incidents WHERE _ingestion_batch_id = ?", [batch_id]
    ).fetchall()
    return count_and_max_date((r[0] for r in rows), (r[1] for r in rows), taxonomy)


def run_sanity_check(
    batch_id: str,
    csv_path: Path,
    warehouse_path: Path,
    taxonomy_path: Path,
    reports_dir: Path,
    threshold_pct: float = DEFAULT_THRESHOLD_PCT,
    alarm_pct: float = DEFAULT_ALARM_PCT,
    unmapped_threshold_pct: float = DEFAULT_UNMAPPED_THRESHOLD_PCT,
    expected_csv_vintage: str = REFERENCE_CSV_VINTAGE,
) -> dict[str, Any]:
    taxonomy = load_crime_taxonomy(taxonomy_path)
    csv_counts = _load_reference_csv_counts(csv_path, taxonomy)
    # expected_csv_vintage (module docstring above REFERENCE_CSV_VINTAGE) is
    # defined as max(Date Rptd) of this exact CSV — the correct value is
    # already in hand as csv_counts.max_date_rptd. If
    # reference/source/Crime-Data-LAPD.csv is ever replaced and the constant
    # forgotten, the report would silently state a stale vintage; catch it
    # here instead, as a setup error (exit 2), not a data-quality finding —
    # the CSV itself isn't wrong, our constant is. Parameterized (defaulting
    # to the real REFERENCE_CSV_VINTAGE) so tests can pass their own fixture
    # CSV's vintage instead of the real one.
    if csv_counts.max_date_rptd != expected_csv_vintage:
        raise SanityCheckError(
            f"expected reference CSV vintage ({expected_csv_vintage!r}) does not match "
            f"the reference CSV's actual max(Date Rptd) ({csv_counts.max_date_rptd!r}) "
            f"— update REFERENCE_CSV_VINTAGE in sanity_check.py if {csv_path} was replaced."
        )
    try:
        with duckdb.connect(str(warehouse_path)) as con:
            api_counts = _load_bronze_batch_counts(con, batch_id, taxonomy)
    except duckdb.Error as exc:
        raise SanityCheckError(f"Failed to query {warehouse_path}: {exc}") from exc

    report = build_sanity_report(
        api_counts, csv_counts, batch_id, threshold_pct, alarm_pct, unmapped_threshold_pct
    )

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{batch_id}_sanity_check.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sanity-check a bronze batch against the reference CSV."
    )
    parser.add_argument(
        "batch_id",
        help="_ingestion_batch_id of the bronze batch to check. No implicit 'latest'.",
    )
    args = parser.parse_args()

    base_config = load_config("base")
    setup_logging(base_config.get("log_level", "INFO"))

    warehouse_path_rel = base_config.get("warehouse_path")
    if not isinstance(warehouse_path_rel, str):
        # Deliberately not reusing run_ingest._require here — one key, one
        # caller; if this duplication grows past this, that's the ">=2
        # real callers" bar to extract it.
        logger.error("Missing or invalid 'warehouse_path' in conf/base.yml")
        return 2

    try:
        report = run_sanity_check(
            batch_id=args.batch_id,
            csv_path=REPO_ROOT / REFERENCE_CSV_RELATIVE_PATH,
            warehouse_path=REPO_ROOT / warehouse_path_rel,
            taxonomy_path=CONF_DIR / "crime_taxonomy.yml",
            reports_dir=REPO_ROOT / "reports" / "ingestion",
        )
    except SanityCheckError as exc:
        logger.error(str(exc))
        return 2

    logger.info("Sanity check for batch %s: severity=%s", args.batch_id, report["severity"])
    return _EXIT_CODE_BY_SEVERITY[report["severity"]]


if __name__ == "__main__":
    sys.exit(main())
