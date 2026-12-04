"""The as-of mechanism (ADR-003 §A1) — the single source of every as-of
filter used by lags.py/rolling.py/kring.py. No other module in
src/features/ writes `date_rptd <=` inline; they all call
`asof_predicate()` below to build that fragment, so the filter text can
never drift between features (docs/01-plan.md, Phase 3: "χωρίς λίστα ποια
features κάνουν as-of ... ένας μηχανισμός, μία όψη").

Every function here reads from `int_reporting_triangle` (already
excluded-category-free by construction, ADR-003 §A1 revision) and takes an
already-open `conn` — it never opens its own connection (src/common/io.py's
docstring: read_only=False/True connections to the same DuckDB file cannot
coexist in one process, so build.py is the only opener).
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd


def asof_predicate(t_expr: str, rptd_col: str = "date_rptd") -> str:
    """SQL fragment for ADR-003 §A1's as-of filter: `<rptd_col> <= <t_expr>`.

    `t_expr` is a raw SQL expression (a column reference like `dd.date`, or
    a parameter placeholder), not a Python value bound at this layer — the
    caller builds a valid SQL expression and supplies its own bind
    parameters. No user input reaches this function anywhere in this
    codebase; every caller is an internal query builder in src/features/.
    """
    return f"{rptd_col} <= {t_expr}"


def known_as_of(
    conn: duckdb.DuckDBPyConnection, t: date, category: str | None = None
) -> pd.DataFrame:
    """Direct executable form of ADR-003 §A1's own SQL example — the as-of
    view for a single cutoff date `t`.

    Deliberately not vectorized across many `t` values (one query per
    call): this is the slow, obviously-correct reference implementation
    used by the property tests (tests/test_features_asof_leakage.py,
    tests/test_features_asof_naive.py) to check the vectorized builders in
    lags.py/rolling.py against — build.py's own pipeline never calls this.

    Returns columns: h3_cell, date_occ, n_known_as_of_t. `category=None`
    means no category filter (y_total); pass "violent"/"property"/"vehicle"
    for a secondary target — same table, same mechanism (ADR-003 §A1
    revision).
    """
    category_filter = "AND category = ?" if category is not None else ""
    params: list[object] = [t]
    if category is not None:
        params.append(category)
    query = f"""
        SELECT h3_cell, date_occ, SUM(n) AS n_known_as_of_t
        FROM int_reporting_triangle
        WHERE {asof_predicate("?")}
        {category_filter}
        GROUP BY h3_cell, date_occ
    """
    return conn.execute(query, params).fetchdf()
