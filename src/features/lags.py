"""Lag features (docs/00-problem-statement.md §4: "Lags του target ανά
κελί: y[t], y[t-1], y[t-6], y[t-7], y[t-13], y[t-14], y[t-28], y[t-364]" —
`y[t]` is the target itself, not a feature, confirmed in Phase 3 planning
review round 16; the smallest feature column is lag_1).

One bounded equi-join per call, not a per-offset loop of separate queries:
`tr.date_occ = dd.date - INTERVAL {d} DAY` is an exact-match join condition
per offset, embedded inside a single CASE-per-offset SELECT so the whole
lag set for one (t, h3_cell) is produced by one GROUP BY pass.

Known-at-t (docs/00-problem-statement.md §4 golden rule):
lag_<d> at (h3_cell, t) sums only incidents with date_occ = t - d AND
date_rptd <= t (src/features/asof.py's asof_predicate) — by construction,
nothing with date_rptd > t (not yet reported as of t) or a different
date_occ ever contributes to that column.

Cold start (round 16 code review, non-blocking, owner: Phase 4/5):
for `t` near the start of the usable range (2020-01-01),
`dd.date - INTERVAL {d} DAY` for the larger offsets (28, 364) lands before
any data exists. No triangle row can match, so the CASE WHEN falls through
to 0 the same way a genuine zero-incident day would — this module cannot
distinguish "known zero" from "no history yet" and does not attempt to;
whether Phase 4/5 masks/drops these early rows from training is a dataset-
assembly decision out of this module's scope.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from src.common.config import load_config
from src.features.asof import asof_predicate


def build_lag_features(
    conn: duckdb.DuckDBPyConnection,
    category: str | None = None,
    offsets_days: list[int] | None = None,
) -> pd.DataFrame:
    """Lags of the target for one category (or None for y_total, no
    category filter — ADR-003 §A1 revision: one mechanism, four targets via
    this same category parameter).

    Args:
        conn: an already-open DuckDB connection (src/common/io.py) — this
            function never opens its own.
        category: "violent"/"property"/"vehicle", or None for y_total.
        offsets_days: lag offsets, in days. Defaults to
            conf/features.yml's lag_offsets_days.

    Returns columns: t, h3_cell, lag_<d> for each d in offsets_days.
    """
    if offsets_days is None:
        offsets_days = load_config("features")["lag_offsets_days"]

    category_filter = "AND tr.category = ?" if category is not None else ""
    params: list[object] = [category] if category is not None else []

    lag_selects = ",\n            ".join(
        f"SUM(CASE WHEN tr.date_occ = dd.date - INTERVAL {d} DAY THEN tr.n ELSE 0 END) AS lag_{d}"
        for d in offsets_days
    )
    min_offset = min(offsets_days)
    max_offset = max(offsets_days)

    query = f"""
        SELECT
            dd.date AS t,
            tr.h3_cell,
            {lag_selects}
        FROM dim_date dd
        JOIN int_reporting_triangle tr
            ON tr.date_occ BETWEEN dd.date - INTERVAL {max_offset} DAY
                                AND dd.date - INTERVAL {min_offset} DAY
           AND {asof_predicate("dd.date")}
           {category_filter}
        GROUP BY dd.date, tr.h3_cell
    """
    return conn.execute(query, params).fetchdf()
