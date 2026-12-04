"""B2 — historical mean count per (cell, day_of_week)
(docs/00-problem-statement.md §6). Same as-of/cold-start mechanism as
B0/B1 (see b0_global_mean.py's docstring), but with a *dow-specific*
denominator — round 18 review went further than the original plan asked
here: a training window does not contain the same number
of Mondays as Tuesdays in general, so `n_days` must be counted separately
per `day_of_week` from `dim_date`, joined in before the division — a
single shared `n_days` (B0/B1's scalar) would be wrong for B2 specifically
because the grouping key itself is calendar-structured.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from src.features.asof import asof_predicate
from src.models.evaluate.backtest import effective_train_start


def fit_b2(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """Per-(cell, day_of_week) mean daily count over
    `[effective_train_start(train_start), train_end]`, as-of `train_end`.

    Two-stage: (1) `daily_totals` sums as-of-known incidents per
    (h3_cell, date_occ) — one bounded pass over the triangle, same shape
    as rolling.py's own daily_totals CTE; (2) join to `dim_date` for
    `day_of_week` and aggregate, dividing by the dow-specific `n_days`
    from a window-COUNT over `dim_date` (never `COUNT(daily_totals)`,
    for the same reason B0/B1 do not use `COUNT(triangle rows)`).

    Returns columns: h3_cell, day_of_week, pred.
    """
    eff_start = effective_train_start(train_start)

    category_filter = "AND tr.category = ?" if category is not None else ""
    params: list[object] = [eff_start, train_end, train_end]
    if category is not None:
        params.append(category)
    params.extend([eff_start, train_end])

    df = conn.execute(
        f"""
        WITH daily_totals AS (
            SELECT tr.h3_cell, tr.date_occ AS date, SUM(tr.n) AS n
            FROM int_reporting_triangle tr
            WHERE tr.date_occ BETWEEN ? AND ?
              AND {asof_predicate("?")}
              {category_filter}
            GROUP BY tr.h3_cell, tr.date_occ
        ),
        dow_totals AS (
            SELECT dt.h3_cell, dd.day_of_week, SUM(dt.n) AS n_sum
            FROM daily_totals dt
            JOIN dim_date dd ON dd.date = dt.date
            GROUP BY dt.h3_cell, dd.day_of_week
        ),
        n_days_dow AS (
            SELECT day_of_week, COUNT(*) AS n_days
            FROM dim_date
            WHERE date BETWEEN ? AND ?
            GROUP BY day_of_week
        )
        SELECT
            g.h3_index AS h3_cell,
            ndw.day_of_week AS day_of_week,
            COALESCE(dt2.n_sum, 0) / ndw.n_days AS pred
        FROM dim_h3_cell g
        CROSS JOIN n_days_dow ndw
        LEFT JOIN dow_totals dt2
            ON dt2.h3_cell = g.h3_index AND dt2.day_of_week = ndw.day_of_week
        """,
        params,
    ).fetchdf()
    if df.empty:
        raise ValueError(f"empty effective train window: {eff_start} .. {train_end}")
    return df


def predict_b2(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    eval_start: date,
    eval_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """`fit_b2`'s per-(cell, day_of_week) values, broadcast onto every
    date in `[eval_start, eval_end]` by joining on that date's
    `day_of_week` — the shape src/models/evaluate/backtest.py's
    `evaluate_predictions` expects.

    Returns columns: h3_cell, date, pred.
    """
    per_cell_dow = fit_b2(conn, train_start, train_end, category)
    dates = conn.execute(
        "SELECT date, day_of_week FROM dim_date WHERE date BETWEEN ? AND ?",
        [eval_start, eval_end],
    ).fetchdf()
    # many-to-many by construction: many eval dates share a day_of_week,
    # and many cells share a day_of_week too — no pandas `validate` mode
    # fits, the fan-out is the intended broadcast.
    merged = dates.merge(per_cell_dow, on="day_of_week", how="left")
    return merged[["h3_cell", "date", "pred"]]
