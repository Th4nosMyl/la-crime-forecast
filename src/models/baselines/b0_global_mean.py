"""B0 — global mean count (docs/00-problem-statement.md §6): predicts the
same scalar — the overall per-(cell, day) base rate, pooled across every
cell and every day of the train window — for every (h3_cell, date) row in
the eval window. The weakest possible baseline (no per-cell or temporal
signal at all): every other baseline (B1-B4) must beat it, or the panel
itself carries no signal.

Per-(cell, day), not per-day-citywide: the scalar is `SUM(n) / (n_days *
n_cells)`, not `SUM(n) / n_days` — the latter would be the *citywide*
daily total (order 100s for `y_total`), which is off by a factor of
`n_cells` (~1,488) from what `panel_cell_day`'s per-cell target is
actually measuring and would make B0 uninformative-by-construction rather
than merely weak.

As-of / cold-start: reads `int_reporting_triangle` directly (not
`features_cell_day`), so ADR-006's exclusion is applied explicitly here
via `effective_train_start()` (src/models/evaluate/backtest.py) — this
baseline has no other mechanism that would apply it.

Fixed-denominator (round 18, same mechanism as
src/features/rolling.py's docstring): `int_reporting_triangle` has no
rows for zero-incident days, so the mean is `SUM(n) / n_days` with
`n_days` counted independently from `dim_date` — never `AVG(n)` or
`COUNT(triangle rows)`, either of which would silently condition on "at
least one incident that day" and bias the mean upward.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from src.features.asof import asof_predicate
from src.models.evaluate.backtest import effective_train_start


def fit_b0(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    category: str | None = None,
) -> float:
    """Global per-(cell, day) mean count over
    `[effective_train_start(train_start), train_end]`, as-of `train_end`,
    pooled across every cell. Returns a single scalar.
    """
    eff_start = effective_train_start(train_start)

    n_days = conn.execute(
        "SELECT COUNT(*) FROM dim_date WHERE date BETWEEN ? AND ?",
        [eff_start, train_end],
    ).fetchone()[0]
    if n_days == 0:
        raise ValueError(f"empty effective train window: {eff_start} .. {train_end}")

    n_cells = conn.execute("SELECT COUNT(*) FROM dim_h3_cell").fetchone()[0]

    category_filter = "AND category = ?" if category is not None else ""
    params: list[object] = [eff_start, train_end, train_end]
    if category is not None:
        params.append(category)

    total = conn.execute(
        f"""
        SELECT COALESCE(SUM(n), 0)
        FROM int_reporting_triangle
        WHERE date_occ BETWEEN ? AND ?
          AND {asof_predicate("?")}
          {category_filter}
        """,
        params,
    ).fetchone()[0]

    return float(total) / (n_days * n_cells)


def predict_b0(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    eval_start: date,
    eval_end: date,
    category: str | None = None,
) -> pd.DataFrame:
    """`fit_b0`'s scalar, broadcast over every (h3_cell, date) pair in
    `[eval_start, eval_end]` — the shape src/models/evaluate/backtest.py's
    `evaluate_predictions` expects from every baseline.

    Returns columns: h3_cell, date, pred.
    """
    scalar = fit_b0(conn, train_start, train_end, category)
    grid = conn.execute(
        """
        SELECT g.h3_index AS h3_cell, dd.date AS date
        FROM dim_h3_cell g
        CROSS JOIN dim_date dd
        WHERE dd.date BETWEEN ? AND ?
        """,
        [eval_start, eval_end],
    ).fetchdf()
    grid["pred"] = scalar
    return grid
