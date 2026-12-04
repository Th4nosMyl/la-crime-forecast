"""B1 — historical mean count per cell (docs/00-problem-statement.md §6).
Same fixed-denominator / cold-start mechanism as B0 (see that module's
docstring) — grouped by `h3_cell` instead of pooled across the whole grid.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from src.features.asof import asof_predicate
from src.models.evaluate.backtest import effective_train_start


def fit_b1(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """Per-cell mean daily count over
    `[effective_train_start(train_start), train_end]`, as-of `train_end`.

    `LEFT JOIN` from `dim_h3_cell` (not an inner join / GROUP BY on the
    triangle alone): a cell with zero as-of-known incidents in the whole
    window must still appear with `pred=0`, not be silently absent —
    src/models/evaluate/backtest.py's merge against the full grid would
    otherwise raise on the missing rows.

    Returns columns: h3_cell, pred.
    """
    eff_start = effective_train_start(train_start)

    n_days = conn.execute(
        "SELECT COUNT(*) FROM dim_date WHERE date BETWEEN ? AND ?",
        [eff_start, train_end],
    ).fetchone()[0]
    if n_days == 0:
        raise ValueError(f"empty effective train window: {eff_start} .. {train_end}")

    category_filter = "AND tr.category = ?" if category is not None else ""
    params: list[object] = [eff_start, train_end, train_end]
    if category is not None:
        params.append(category)

    return conn.execute(
        f"""
        SELECT
            g.h3_index AS h3_cell,
            COALESCE(SUM(tr.n), 0) / {n_days}.0 AS pred
        FROM dim_h3_cell g
        LEFT JOIN int_reporting_triangle tr
            ON tr.h3_cell = g.h3_index
           AND tr.date_occ BETWEEN ? AND ?
           AND {asof_predicate("?")}
           {category_filter}
        GROUP BY g.h3_index
        """,
        params,
    ).fetchdf()


def predict_b1(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    eval_start: date,
    eval_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """`fit_b1`'s per-cell values, broadcast over every date in
    `[eval_start, eval_end]` — the shape
    src/models/evaluate/backtest.py's `evaluate_predictions` expects.

    Returns columns: h3_cell, date, pred.
    """
    per_cell = fit_b1(conn, train_start, train_end, category)
    dates = conn.execute(
        "SELECT date FROM dim_date WHERE date BETWEEN ? AND ?",
        [eval_start, eval_end],
    ).fetchdf()
    return per_cell.merge(dates, how="cross")
