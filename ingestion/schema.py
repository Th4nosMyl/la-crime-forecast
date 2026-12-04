"""Bronze schema and validation for the LAPD crime dataset (`2nrs-mtv8`).

Column list and raw-fidelity policy: ADR-003 §B3 (`docs/decisions/
ADR-003-reporting-delay-and-ingestion.md`), quoted here (abridged —
parenthetical asides trimmed for length, not a verbatim quote) as the
source of truth this module implements against:

    B3. Τι κρατάει το bronze (immutable, 1:1 με το API response):
    - dr_no (immutable incident id — idempotency/dedup key)
    - date_rptd, date_occ, time_occ (raw, ως ήρθαν — κρίσιμο: το date_rptd
      είναι το μόνο πράγμα που κάνει το A1/A2 δυνατό αργότερα)
    - crm_cd (+ crm_cd_1..4 ως ήρθαν — χρειάζεται για το int_crime_taxonomy,
      ΔΕΝ χρησιμοποιείται ποτέ ως feature)
    - area, rpt_dist_no, area_name (raw, ως ήρθαν — απαγορεύονται ως spatial
      feature ανά §4: το area_name είναι 1:1 textual label πάνω στον ίδιο
      διοικητικό κωδικό area, ίδιο πρόβλημα μεταφερσιμότητας. Το bronze
      κρατάει ό,τι ήρθε, χωρίς φιλτράρισμα)
    - location, cross_street (raw, ως ήρθαν — αποκλείονται από το feature
      set για διαφορετικό λόγο: όχι admin-id/§4, αλλά engineering judgment
      (redundant έναντι lat/lon, χαμηλή γενικευσιμότητα, και για το
      cross_street χαμηλό coverage) — βλ. πλήρες σκεπτικό στο ADR. Το
      bronze κρατάει ό,τι ήρθε, χωρίς φιλτράρισμα)
    - lat, lon
    - όλες οι υπόλοιπες πρωτότυπες στήλες, ως έχουν (weapon, premises,
      victim-*, mocodes, status) — bronze = raw fidelity
    - Δικά μας μεταδεδομένα lineage: _ingested_at, _ingestion_batch_id,
      partitioned by ingest_date

Η ταξινόμηση των τριών πεδίων area_name/location/cross_street είναι πλέον
αποφασισμένη στο ίδιο το §B3 παραπάνω — δεν χρειάζεται ξεχωριστή απόφαση εδώ. Και τα τρία παραμένουν
raw στο bronze όπως πάντα (bronze = raw fidelity, ανεξάρτητα ταξινόμησης)·
η ταξινόμηση επηρεάζει μόνο ποια πεδία περνούν ως feature downstream
(Φάση 2, `int_incidents_cleaned`), όχι τι κρατάει το bronze.

Empirically verified against the live Socrata metadata and a sample pull
(2026-07-24, see `tests/fixtures/socrata_metadata_2nrs-mtv8.json` and
`tests/test_schema.py::test_raw_api_columns_matches_live_metadata_fixture`):
all 28 columns are scalar (`text`, `number`, or `calendar_date` in
Socrata's own column typing) — no `point`/`location` geo-type column
exists on this dataset, so the "non-scalar value -> JSON-serialized
string" rule from the Phase 1 plan (§5) currently has nothing to apply to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pandera.pandas as pa

# --- ADR-003 §B3 column list -------------------------------------------------

# The dataset's own raw API field names, exactly as Socrata returns them.
# Order and names verified against the live metadata endpoint (see fixture +
# test above) — not just asserted in a comment.
RAW_API_COLUMNS: list[str] = [
    "dr_no",
    "date_rptd",
    "date_occ",
    "time_occ",
    "area",
    "area_name",
    "rpt_dist_no",
    "part_1_2",
    "crm_cd",
    "crm_cd_desc",
    "mocodes",
    "vict_age",
    "vict_sex",
    "vict_descent",
    "premis_cd",
    "premis_desc",
    "weapon_used_cd",
    "weapon_desc",
    "status",
    "status_desc",
    "crm_cd_1",
    "crm_cd_2",
    "crm_cd_3",
    "crm_cd_4",
    "location",
    "cross_street",
    "lat",
    "lon",
]

# Our own lineage metadata (do not exist in the API response) — ADR-003
# §B3, last bullet.
#
# `_ingestion_batch_id` (this row-level column) is the name ADR-003 §B3
# mandates and is the authoritative source of truth for a row's batch.
# `batch_id` is a *different* name for the same value, used only as the
# hive partition key in the parquet path (`.../batch_id=<uuid>/...`,
# `docs/01-plan.md` Phase 1) — it exists purely so DuckDB can prune
# partitions without scanning row content; it is not a second independent
# piece of information, and `ingestion/bronze.py` is responsible for
# guaranteeing the two always agree bit-for-bit for every row it writes.
# Phase 2 should filter on `batch_id` (the partition key — cheap, prunes
# files) and may use `_ingestion_batch_id` for row-level verification.
LINEAGE_COLUMNS: list[str] = ["_ingested_at", "_ingestion_batch_id"]

BRONZE_COLUMNS: list[str] = RAW_API_COLUMNS + LINEAGE_COLUMNS


# --- required vs optional raw API columns ------------------------------------
#
# Resolved 2026-07-24 via four live samples of 5,000 rows each, at offsets
# 0 / 250,000 / 500,000 / 750,000 (spanning the dataset's :id order).
# Presence-rate summary (present in N/5000, as a percentage, two decimals,
# per offset — no column had 0 presence in any sample):
#
#   column           off=0    off=250k  off=500k  off=750k
#   mocodes          86.88%   86.00%    86.98%    86.18%
#   vict_sex         87.32%   86.56%    87.88%    87.06%
#   vict_descent     87.32%   86.56%    87.88%    87.06%
#   premis_cd       100.00%  100.00%     99.98%  100.00%
#   premis_desc      99.90%   99.98%     99.94%   99.82%
#   weapon_used_cd   38.18%   35.06%     33.78%   33.58%
#   weapon_desc      38.18%   35.06%     33.78%   33.58%
#   crm_cd_2          8.64%    7.88%      6.48%    7.14%
#   crm_cd_3          0.24%    0.34%      0.24%    0.26%
#   crm_cd_4          0.02%    0.02%      0.00%    0.00%
#   cross_street     18.94%   16.88%     14.98%   13.86%
#   (all other columns: 100.00% in every one of the four samples)
#
# Two findings: (1) rates are stable enough across the :id range that no
# column flips between "always present" and "sometimes absent" depending on
# where in the dataset you sample; (2) weapon_used_cd/weapon_desc,
# cross_street, and crm_cd_2 drift mildly downward across the range (e.g.
# weapon_*: 38.18% -> 33.58%) — a real, if modest, signal about recording
# practice changing over the dataset's 2020-2024 span, not sampling noise.
# Even "almost always present" columns are not perfectly guaranteed
# (premis_cd dipped to 99.98% at offset 500k; premis_desc ranged
# 99.82-99.98%) — reinforcing that only a deliberately small, essential-only
# REQUIRED_COLUMNS set should ever be allowed to block a batch.
#
# REQUIRED_COLUMNS: absence makes bronze unusable for the core pipeline —
# dr_no (idempotency/dedup key — (ε) can't run without it), date_rptd /
# date_occ (ADR-003 A1/A2/A3: as-of reconstruction and the target's time
# anchor), crm_cd (int_crime_taxonomy has nothing to classify without it),
# lat / lon (no H3 grid without them, ADR-001).
#
# time_occ is deliberately NOT required, despite ADR-003 §B3 grouping it
# with date_rptd/date_occ under one "raw, ως ήρθαν — κρίσιμο" bullet: that
# qualifier's own sentence singles out date_rptd specifically ("κρίσιμο: το
# date_rptd είναι το μόνο πράγμα που κάνει το A1/A2 δυνατό"), not the whole
# trio, and the panel's grain is (h3_cell, date) at daily resolution
# (ADR-001) — time-of-day is not load-bearing for daily aggregation the way
# date_occ is. It was 100.00% present in every sample taken here, so this
# classification carries low practical risk either way; it is OPTIONAL
# because the pipeline does not depend on it to function, not because it is
# rare.
#
# Everything else in RAW_API_COLUMNS is OPTIONAL: its absence from a batch
# is recorded (see normalize_optional_columns() below), never blocking.
REQUIRED_COLUMNS: list[str] = ["dr_no", "date_rptd", "date_occ", "crm_cd", "lat", "lon"]

OPTIONAL_COLUMNS: list[str] = [c for c in RAW_API_COLUMNS if c not in REQUIRED_COLUMNS]


# --- structural checks (docs/01-plan.md, Phase 1, Acceptance §2(α)-(ε)) -----
#
# Fail-fast, all-or-nothing: if any of these fails, the batch is not written
# to bronze. Unlike the non-structural Pandera schema below, these are plain
# functions (not Pandera checks) because (δ) needs an externally-fetched
# value (the API's own $select=count(1)) that isn't derivable from the
# DataFrame alone, and keeping all five checks in one uniform shape (a
# function returning a pass/fail result) is simpler than splitting the logic
# across two different validation mechanisms for no benefit.


@dataclass(frozen=True)
class StructuralCheckResult:
    name: str
    passed: bool
    detail: str


def check_required_columns_present(df: pd.DataFrame) -> StructuralCheckResult:
    """(α) Every REQUIRED_COLUMNS + LINEAGE_COLUMNS entry is present — NOT all
    28 raw API columns (see the REQUIRED_COLUMNS / OPTIONAL_COLUMNS split
    above). Requiring all 28 would fail a perfectly ordinary batch on sampling
    variance alone: several raw columns have single-digit-percent or lower
    live incidence (e.g. crm_cd_4 at ~0.00-0.02%).

    LINEAGE_COLUMNS' presence is a self-check on `ingestion/bronze.py` (did
    it attach `_ingested_at`/`_ingestion_batch_id` before calling this?), not
    a fact about the Socrata source."""
    required = REQUIRED_COLUMNS + LINEAGE_COLUMNS
    missing = sorted(set(required) - set(df.columns))
    passed = not missing
    detail = "all required columns present" if passed else f"missing columns: {missing}"
    return StructuralCheckResult("required_columns_present", passed, detail)


def normalize_optional_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Ensures every OPTIONAL_COLUMNS entry exists in `df`, adding any that
    are missing as an all-null column.

    Socrata omits a key from a row's JSON entirely when its value is null,
    and pandas only creates a DataFrame column if at least one row's dict
    contains that key — so a column with very low incidence (e.g. crm_cd_4
    at ~0.00-0.02% live) could legitimately be absent from an entire batch
    by chance. Without this normalization, two bronze batches could end up
    with different parquet schemas, which breaks (or silently changes the
    semantics of) `read_parquet(..., hive_partitioning=true)` in the
    `bronze_incidents` DuckDB view.

    Only touches OPTIONAL_COLUMNS — a missing REQUIRED_COLUMNS entry is a
    hard failure ((α) above) that must never be silently papered over by
    filling it with nulls.

    Returns the (possibly modified) DataFrame and the list of column names
    that were added. The caller (`ingestion/bronze.py`) folds this list into
    the batch's validation report."""
    added = [c for c in OPTIONAL_COLUMNS if c not in df.columns]
    if added:
        df = df.copy()
        for column in added:
            df[column] = pd.NA
    return df, added


def check_row_count_positive(df: pd.DataFrame) -> StructuralCheckResult:
    """(β) row_count > 0."""
    n = len(df)
    return StructuralCheckResult("row_count_positive", n > 0, f"row_count={n}")


def check_row_count_in_expected_range(
    df: pd.DataFrame, expected_row_count: dict[str, int]
) -> StructuralCheckResult:
    """(γ) row_count within `conf/ingestion.yml`'s `expected_row_count` — the
    only structural check with an external anchor (ADR-003's 1,004,847), so
    the range must always be read from config, never hardcoded here."""
    lo, hi = expected_row_count["min"], expected_row_count["max"]
    n = len(df)
    passed = lo <= n <= hi
    return StructuralCheckResult(
        "row_count_in_expected_range", passed, f"row_count={n}, expected=[{lo}, {hi}]"
    )


def check_accumulated_matches_source_count(
    df: pd.DataFrame, source_count: int
) -> StructuralCheckResult:
    """(δ) accumulated row count == the API's own `$select=count(1)`, fetched
    before pagination started (`SocrataClient.get_total_count()`). Note: this
    resource's `count(1)` response key is `count_1`, not `count` (verified
    live, 2026-07-24) — already handled defensively in
    `SocrataClient.get_total_count()`, which reads the single value of the
    single-key response row rather than assuming a key name."""
    n = len(df)
    passed = n == source_count
    return StructuralCheckResult(
        "accumulated_matches_source_count",
        passed,
        f"accumulated={n}, source_count(1)={source_count}",
    )


def check_dr_no_uniqueness(df: pd.DataFrame) -> StructuralCheckResult:
    """(ε) COUNT(DISTINCT dr_no) == row_count — catches pagination that
    returns a duplicate row and skips another with the total still matching
    (δ) (e.g. a retry mid-page). `nunique()` defaults to `dropna=True`,
    matching SQL's `COUNT(DISTINCT ...)` semantics exactly: a NULL dr_no is
    excluded from the distinct count, so it also makes this check fail
    (n_distinct < row_count) rather than being silently counted as "one
    unique value" the way `dropna=False` would."""
    if "dr_no" not in df.columns:
        return StructuralCheckResult("dr_no_uniqueness", False, "dr_no column missing")
    n = len(df)
    n_distinct = df["dr_no"].nunique()
    passed = n_distinct == n
    return StructuralCheckResult(
        "dr_no_uniqueness", passed, f"distinct_dr_no={n_distinct}, row_count={n}"
    )


def run_structural_checks(
    df: pd.DataFrame, expected_row_count: dict[str, int], source_count: int
) -> list[StructuralCheckResult]:
    """Runs all five checks (α)-(ε), always all of them — even once one has
    failed — so a broken batch reports every problem at once, not just the
    first. The caller (`ingestion/bronze.py`) aborts the write if any result
    has `passed=False`."""
    return [
        check_required_columns_present(df),
        check_row_count_positive(df),
        check_row_count_in_expected_range(df, expected_row_count),
        check_accumulated_matches_source_count(df, source_count),
        check_dr_no_uniqueness(df),
    ]


# --- non-structural validation (Pandera, lazy) -------------------------------
#
# Raw fidelity (ADR-003 §B3 / Phase 1 plan §5): every column is a string,
# exactly as the API returned it — no casting, no coercion (`coerce=False`).
# `strict=False` because the lineage columns are added by the caller before
# validation and are not part of this schema's own concern. Checks below are
# vectorized (one call per column, operating on the whole Series at once via
# `element_wise=False`) — an earlier element-wise version constructed a new
# one-element pandas Series *per cell* to reuse `.str.match`, which measured
# at 32.6s for 200k rows x 2 columns; the vectorized version measured 0.12s
# for the same input and produces identical violation counts (~265x).
# `validate_non_structural()` never raises on its own and always returns the
# *original* DataFrame unchanged, regardless of outcome — it only exists to
# produce the violations report.

_ISO_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}")
_HHMM_RE = re.compile(r"^\d{4}$")


def _regex_match_mask(series: pd.Series, pattern: re.Pattern[str]) -> pd.Series:
    """True where null (ignored) or a str matching `pattern`; False for a
    non-matching str AND for any non-str, non-null value — a value that
    isn't even a string is a raw-fidelity violation in its own right, not
    just a pattern mismatch, and must not raise (e.g. via `.str` accessor
    on a non-string column)."""
    is_null = series.isna()
    is_str = series.map(lambda v: isinstance(v, str))
    result = pd.Series(False, index=series.index)
    result[is_null] = True
    str_only = series[is_str]
    if not str_only.empty:
        result[is_str] = str_only.str.match(pattern)
    return result


def _float_parseable_mask(series: pd.Series) -> pd.Series:
    """True where null (ignored) or a str parseable as float; False for an
    unparseable str AND for any non-str, non-null value (e.g. an int that
    happens to be numeric-valid is still a raw-fidelity violation — bronze
    values must arrive as strings).

    Uses `pd.to_numeric(..., errors="coerce")`, not Python's `float()` — the
    two are NOT equivalent for special string literals: `float("nan")`
    succeeds (returns NaN, no exception), but here the resulting NaN then
    fails `.notna()`, so the literal string "nan" is flagged as a
    violation. Harmless for real lat/lon values (never legitimately "nan"),
    but do not assume this behaves identically to `float()` elsewhere."""
    is_null = series.isna()
    is_str = series.map(lambda v: isinstance(v, str))
    result = pd.Series(False, index=series.index)
    result[is_null] = True
    str_only = series[is_str]
    if not str_only.empty:
        parsed = pd.to_numeric(str_only, errors="coerce")
        result[is_str] = parsed.notna()
    return result


NON_STRUCTURAL_SCHEMA = pa.DataFrameSchema(
    {
        # No `dtype` argument: pandera's own dtype check would otherwise
        # raise a *second*, redundant violation for the same non-string
        # cell that our own isinstance() check inside the mask functions
        # below already catches (verified empirically — declaring `str`
        # here produced two failure_cases rows per bad value, one tagged
        # "dtype('string[pyarrow]')" and one from our check). String-ness
        # is already enforced by the mask functions themselves.
        "date_rptd": pa.Column(
            nullable=True,
            checks=pa.Check(
                lambda s: _regex_match_mask(s, _ISO_DATE_PREFIX_RE), element_wise=False
            ),
        ),
        "date_occ": pa.Column(
            nullable=True,
            checks=pa.Check(
                lambda s: _regex_match_mask(s, _ISO_DATE_PREFIX_RE), element_wise=False
            ),
        ),
        "time_occ": pa.Column(
            nullable=True,
            checks=pa.Check(lambda s: _regex_match_mask(s, _HHMM_RE), element_wise=False),
        ),
        "lat": pa.Column(
            nullable=True,
            checks=pa.Check(_float_parseable_mask, element_wise=False),
        ),
        "lon": pa.Column(
            nullable=True,
            checks=pa.Check(_float_parseable_mask, element_wise=False),
        ),
    },
    strict=False,
    coerce=False,
)

_MAX_EXAMPLES_PER_VIOLATION = 20


def validate_non_structural(df: pd.DataFrame) -> dict[str, Any]:
    """Runs `NON_STRUCTURAL_SCHEMA` in lazy mode: every violation is
    collected, none is fatal, and no row is ever dropped or transformed —
    the caller always keeps using its own `df`, never a value returned from
    here.

    Returns only the violation content (`violation_count`, `violations`) —
    this function has no batch identity to attach. Batch-level lineage
    metadata (`batch_id`, timestamp, `row_count`, git sha)
    belongs in `reports/ingestion/<batch_id>_validation.json`, but is added
    by `ingestion/bronze.py` when it writes that file (it already has to
    track this metadata for the parquet manifest), not here: this module
    operates on a bare DataFrame with no batch context of its own.
    """
    try:
        NON_STRUCTURAL_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        return _build_violation_report(df, exc.failure_cases)
    return {"violation_count": 0, "violations": []}


def _build_violation_report(df: pd.DataFrame, failure_cases: pd.DataFrame) -> dict[str, Any]:
    violations = []
    for (column, check), group in failure_cases.groupby(["column", "check"], dropna=False):
        # slice to the example cap BEFORE .loc — with a large batch and a
        # widespread violation (e.g. hundreds of thousands of failing rows),
        # materializing the full label-based selection just to .head() it
        # afterward would be wasted work.
        row_indices = group["index"].dropna().tolist()[:_MAX_EXAMPLES_PER_VIOLATION]
        example_dr_no = (
            df.loc[row_indices, "dr_no"].astype(str).tolist()
            if row_indices and "dr_no" in df.columns
            else []
        )
        violations.append(
            {
                "column": None if pd.isna(column) else str(column),
                "check": str(check),
                "failure_count": int(len(group)),
                "example_dr_no": example_dr_no,
            }
        )
    return {"violation_count": int(len(failure_cases)), "violations": violations}
