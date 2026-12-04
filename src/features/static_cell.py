"""Static cell features (docs/00-problem-statement.md §4: "Στατικά
χαρακτηριστικά κελιού (υπολογισμένα μόνο σε train window): distance_to_downtown,
long-run base rate, entropy κατανομής κατηγοριών"). `dist_to_downtown_km` is
not recomputed here — it already exists on dim_h3_cell (ADR-005, an
exogenous constant, not train-window-bound; see that model's own comment
for why it sits outside this train-window-only group despite being listed
next to it in §4).

base_rate_total only, not per-category — a deliberate scope decision (Phase
3 planning review round 16, finding #5), not an oversight parallel to the
ADR-003 §A1 revision's "all four targets get equal treatment" principle.
The per-category *temporal* signal already exists via lags.py/rolling.py's
`category` parameter (each of violent/property/vehicle gets its own full
lag/rolling feature set); a second, *static* per-category base rate would
be redundant with that existing signal without adding new information —
YAGNI. `category_entropy` stays as the one cross-category static feature:
it measures how incident volume is *distributed across* categories within
a cell (a genuinely different quantity from any single category's rate),
which per-category base rates would not capture on their own.

Train window strictness mirrors dim_h3_cell.sql's grid membership CTE
exactly: both date_occ AND date_rptd constrained to the train window (not
just date_occ) — an incident that occurred within the window but was only
reported after it ended was not actually knowable by the end of the
window, matching ADR-003 §A1's as-of discipline. See conf/features.yml's
static_train_window_start/end comment for the cross-reference to that dbt
model (two independent encodings of the same ADR-003 §A5 boundary).
"""

from __future__ import annotations

import duckdb
import pandas as pd

from src.common.config import load_config
from src.features.asof import asof_predicate


def build_static_cell_features(
    conn: duckdb.DuckDBPyConnection,
    train_window_start: str | None = None,
    train_window_end: str | None = None,
) -> pd.DataFrame:
    """Long-run base rate and category-distribution entropy per cell, both
    computed strictly within the train window.

    Args:
        conn: an already-open DuckDB connection — never opened here.
        train_window_start / train_window_end: "YYYY-MM-DD" strings.
            Default to conf/features.yml's static_train_window_start/end.

    Returns columns: h3_cell, base_rate_total, category_entropy.
    """
    config = load_config("features")
    if train_window_start is None:
        train_window_start = config["static_train_window_start"]
    if train_window_end is None:
        train_window_end = config["static_train_window_end"]

    query = f"""
        WITH windowed AS (
            SELECT h3_cell, category, n
            FROM int_reporting_triangle
            WHERE date_occ BETWEEN ? AND ?
              AND {asof_predicate("?")}
        ),
        per_cell_total AS (
            SELECT h3_cell, SUM(n) AS total_n
            FROM windowed
            GROUP BY h3_cell
        ),
        per_cell_category AS (
            SELECT h3_cell, category, SUM(n) AS category_n
            FROM windowed
            GROUP BY h3_cell, category
        ),
        shares AS (
            SELECT
                c.h3_cell,
                c.category_n * 1.0 / t.total_n AS share
            FROM per_cell_category c
            JOIN per_cell_total t USING (h3_cell)
        ),
        entropy AS (
            -- GREATEST(..., 0): entropy is mathematically >= 0; this only
            -- normalizes the -0.0 IEEE-754 floating point artifact that
            -- appears when a cell has a single category (share=1, term=0,
            -- negated=-0.0) — cosmetic, not a correctness fix.
            SELECT h3_cell, GREATEST(-SUM(share * LN(share) / LN(2)), 0) AS category_entropy
            FROM shares
            GROUP BY h3_cell
        ),
        n_days AS (
            SELECT DATE_DIFF('day', ?::DATE, ?::DATE) + 1 AS n
        )
        SELECT
            t.h3_cell,
            t.total_n / n_days.n AS base_rate_total,
            e.category_entropy
        FROM per_cell_total t
        JOIN entropy e USING (h3_cell)
        CROSS JOIN n_days
    """
    params = [
        train_window_start,
        train_window_end,
        train_window_end,
        train_window_start,
        train_window_end,
    ]
    return conn.execute(query, params).fetchdf()
