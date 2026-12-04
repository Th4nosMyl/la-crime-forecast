"""B3 — rolling 28-day mean per cell (docs/00-problem-statement.md §6): "το
baseline προς νίκη" (§9's success criterion is measured against this one,
not B0-B2/B4). Thin wrapper around the already as-of-correct
src/features/rolling.py output — reads `roll_mean_28_<category>` straight
from `features_cell_day`, no parallel computation.

No `effective_train_start()` call (round 18: B3 is exempt
from ADR-006's dataset-assembly cut) — `roll_mean_28_*` is already
as-of-correct *per row* by construction of rolling.py's as-of join (each
row only ever looks 28 days into its own past); it needs no
train-window-level cold-start exclusion the way B0/B1/B2/B4 do, because it
has no separate "training window" concept at all — every eval-window row
is its own self-contained 28-day lookback.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

_CATEGORY_SUFFIX = {
    None: "total",
    "violent": "violent",
    "property": "property",
    "vehicle": "vehicle",
}


def predict_b3(
    conn: duckdb.DuckDBPyConnection,
    eval_start: date,
    eval_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """Returns columns: h3_cell, date, pred — `roll_mean_28_<category>`
    for every (h3_cell, date) row in `[eval_start, eval_end]`, straight
    from `features_cell_day`.
    """
    suffix = _CATEGORY_SUFFIX[category]
    col = f"roll_mean_28_{suffix}"
    return conn.execute(
        f"""
        SELECT h3_cell, date, {col} AS pred
        FROM features_cell_day
        WHERE date BETWEEN ? AND ?
        """,
        [eval_start, eval_end],
    ).fetchdf()
