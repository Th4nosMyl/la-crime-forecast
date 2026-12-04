"""Rolling statistics (docs/00-problem-statement.md §4: "mean/std/max over
7, 28, 91 days · counts of non-zero days over 28"), shifted by 1 /
closed='left' — the as-of join restricts date_occ to [t - window, t - 1],
never including t itself.

Closed-form via sum and sum-of-squares, not zero-filled day-by-day rows.
`int_reporting_triangle` has no zero rows — a day with no as-of-known
incidents simply has no matching row, not a row with n=0. Materializing a
dense (cell x day-in-window) grid to fill those implicit zeros before
aggregating would be a ~cells x days x window-length cross join (order
10^8 rows for the 91-day window across the full panel) for no numerical
benefit: because implicit zero days contribute 0 to both sum(x) and
sum(x^2), the standard sample-variance identity

    mean = sum(x) / n
    var  = (sum(x^2) - sum(x)^2 / n) / (n - 1)

is exact when `n` is the *fixed* window length (not the count of non-zero
rows) — summing over the present-only rows already gives the correct
sum(x) and sum(x^2) for the full window, zero days included. `n` is
therefore hardcoded to the window length in the query, never
`COUNT(daily_totals)`. max() only needs the present rows too (a window
with at least one non-zero day has that value as its max by definition; a
window with zero non-zero days produces no row at all here, and is
COALESCE'd to 0 downstream in build.py — panel_cell_day's own zero-fill
convention, docs/01-plan.md Phase 2).

Known-at-t: see lags.py's docstring — same as-of predicate
(src/features/asof.py), same guarantee.

Cold start (round 16 code review, non-blocking, owner: Phase 4/5):
same fixed-denominator caveat as lags.py — for `t` near
the start of the usable range, the 28/91-day windows partly precede any
data, and the fixed `n = window` in the variance identity above still
divides by the full window length. This module cannot distinguish "known
zero" from "no history yet"; whether Phase 4/5 masks/drops these early
rows from training is a dataset-assembly decision out of this module's
scope.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from src.common.config import load_config
from src.features.asof import asof_predicate


def build_rolling_features(
    conn: duckdb.DuckDBPyConnection,
    category: str | None = None,
    windows_days: list[int] | None = None,
    nonzero_window_days: int | None = None,
) -> pd.DataFrame:
    """Rolling mean/std/max per window, plus one non-zero-day count column.

    Args:
        conn: an already-open DuckDB connection — never opened here.
        category: "violent"/"property"/"vehicle", or None for y_total.
        windows_days: rolling window lengths, in days. Defaults to
            conf/features.yml's rolling_windows_days.
        nonzero_window_days: window for the non-zero-day count. Defaults to
            conf/features.yml's rolling_nonzero_window_days.

    Returns columns: t, h3_cell, roll_mean_<w>/roll_std_<w>/roll_max_<w>
    for each w in windows_days, plus roll_nonzero_<nonzero_window_days>.
    """
    config = load_config("features")
    if windows_days is None:
        windows_days = config["rolling_windows_days"]
    if nonzero_window_days is None:
        nonzero_window_days = config["rolling_nonzero_window_days"]

    category_filter = "AND tr.category = ?" if category is not None else ""
    base_params: list[object] = [category] if category is not None else []

    all_windows = sorted(set(windows_days) | {nonzero_window_days})
    per_window_ctes = []
    params: list[object] = []
    for w in all_windows:
        per_window_ctes.append(
            f"""
            daily_totals_{w} AS (
                SELECT dd.date AS t, tr.h3_cell, tr.date_occ, SUM(tr.n) AS n
                FROM dim_date dd
                JOIN int_reporting_triangle tr
                    ON tr.date_occ BETWEEN dd.date - INTERVAL {w} DAY
                                        AND dd.date - INTERVAL 1 DAY
                   AND {asof_predicate("dd.date")}
                   {category_filter}
                GROUP BY dd.date, tr.h3_cell, tr.date_occ
            ),
            agg_{w} AS (
                SELECT
                    t,
                    h3_cell,
                    SUM(n) / {w}.0 AS roll_mean_{w},
                    SQRT(GREATEST(
                        (SUM(n * n) - POWER(SUM(n), 2) / {w}.0) / ({w} - 1),
                        0
                    )) AS roll_std_{w},
                    MAX(n) AS roll_max_{w},
                    COUNT(*) AS roll_nonzero_{w}
                FROM daily_totals_{w}
                GROUP BY t, h3_cell
            )
            """
        )
        params.extend(base_params)

    select_cols = ["COALESCE(" + ", ".join(f"agg_{w}.t" for w in all_windows) + ") AS t"]
    select_cols.append(
        "COALESCE(" + ", ".join(f"agg_{w}.h3_cell" for w in all_windows) + ") AS h3_cell"
    )
    for w in windows_days:
        select_cols.append(f"agg_{w}.roll_mean_{w}")
        select_cols.append(f"agg_{w}.roll_std_{w}")
        select_cols.append(f"agg_{w}.roll_max_{w}")
    select_cols.append(f"agg_{nonzero_window_days}.roll_nonzero_{nonzero_window_days}")

    join_clauses = []
    prev = f"agg_{all_windows[0]}"
    for w in all_windows[1:]:
        join_clauses.append(
            f"FULL OUTER JOIN agg_{w} ON {prev}.t = agg_{w}.t AND {prev}.h3_cell = agg_{w}.h3_cell"
        )
        prev = f"agg_{w}"

    query = f"""
        WITH {",".join(per_window_ctes)}
        SELECT {", ".join(select_cols)}
        FROM agg_{all_windows[0]}
        {" ".join(join_clauses)}
    """
    return conn.execute(query, params).fetchdf()
