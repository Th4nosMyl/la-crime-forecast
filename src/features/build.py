"""Orchestrator (docs/01-plan.md, Phase 3): assembles every feature family
into one `features_cell_day` table, at the panel_cell_day grain
(h3_cell, date).

Connection lifecycle (src/common/io.py, Phase 3 planning review round 16):
this module is the *only* caller of `open_warehouse_connection(read_only=False)`
in src/features/ — one connection, opened once, passed as `conn` into every
sub-function (asof/lags/rolling/kring/static_cell). No sub-function opens
its own connection; doing so while this write connection is open would
raise DuckDB's read-only-mismatch ConnectionException.

Category loop: the same lag/rolling/kring pipeline runs once per target
(None -> y_total, then violent/property/vehicle) — ADR-003 §A1 revision's
"one mechanism, four targets", not four separate code paths. Per-category
output columns get a `_<category>` suffix (e.g. `lag_1_violent`); the
`None` category (y_total, no category filter) suffixes with `_total`.

Write-through (round 17): `_build_category_features` writes
each category's result to a TEMP table (`feat_<suffix>`) and returns
nothing — it used to return a pandas DataFrame that this module kept in a
`category_frames` list across all four categories simultaneously. Round 17
diagnostics reproduced the real OOM crashes this way: peak RSS climbed
monotonically across the loop (3.3GB -> 4.9GB -> 6.1GB...) because nothing
was ever released before the next category started, on top of kring.py's
own pandas-side cost (see that module's docstring). Writing through to
DuckDB and letting the Python DataFrame go out of scope before the next
category begins bounds peak memory to one category's footprint instead of
an accumulating sum of four. TEMP tables live only for this connection's
session — dropped automatically when `conn` closes (`main()`'s `finally`),
no manual cleanup step needed, no risk of stale tables confusing a later
run.

Zero-fill: LEFT JOIN onto the full (dim_h3_cell x dim_date) grid, then
COALESCE every lag/rolling/kring column to 0 — same convention
panel_cell_day.sql already uses for its target columns (docs/01-plan.md
Phase 2). Static cell features (base_rate_total, category_entropy) and
Fourier terms are not coalesced: every grid cell has train-window activity
by construction (dim_h3_cell's own >=5-incident threshold), and Fourier
terms are dense over every date already. This final assembly is a single
SQL JOIN executed inside DuckDB (spillable, same memory_limit pragma as
everything else — src/common/io.py), not a chain of pandas outer merges —
the pandas merges were never the dominant OOM driver (round 17 diagnostics
isolated it to kring.py and the category-loop accumulation above), but
doing this step in DuckDB too keeps the whole pipeline on one consistent,
memory-bounded engine rather than mixing engines for no reason.
"""

from __future__ import annotations

import functools

import duckdb

from src.common.config import load_config
from src.common.io import open_warehouse_connection
from src.features.fourier import build_fourier_features
from src.features.kring import build_kring_features
from src.features.lags import build_lag_features
from src.features.rolling import build_rolling_features
from src.features.static_cell import build_static_cell_features

_CATEGORY_SUFFIX = {
    None: "total",
    "violent": "violent",
    "property": "property",
    "vehicle": "vehicle",
}


def _build_category_features(
    conn: duckdb.DuckDBPyConnection, category: str | None, grid_cells: list[str]
) -> None:
    """lag + rolling + k-ring features for one category, column names
    suffixed with `_<category_suffix>`. Writes TEMP table `feat_<suffix>`
    (module docstring, write-through) instead of returning a DataFrame —
    the caller must not hold this category's result and the next one in
    Python memory at the same time."""
    config = load_config("features")
    suffix = _CATEGORY_SUFFIX[category]

    lag_df = build_lag_features(conn, category=category)
    rolling_df = build_rolling_features(conn, category=category)
    base_df = lag_df.merge(rolling_df, on=["t", "h3_cell"], how="outer")
    del lag_df, rolling_df

    kring_frames = [base_df]
    for k in config["kring_k_values"]:
        kring_frames.append(build_kring_features(conn, base_df, grid_cells, k))

    combined = functools.reduce(
        lambda left, right: left.merge(right, on=["t", "h3_cell"], how="outer"), kring_frames
    )
    feature_cols = [c for c in combined.columns if c not in ("t", "h3_cell")]
    combined = combined.rename(columns={c: f"{c}_{suffix}" for c in feature_cols})
    combined = combined.rename(columns={"t": "date"})

    conn.register("category_features_v", combined)
    conn.execute(f"CREATE OR REPLACE TEMP TABLE feat_{suffix} AS SELECT * FROM category_features_v")
    conn.unregister("category_features_v")


def build_feature_table(conn: duckdb.DuckDBPyConnection) -> None:
    """Builds and writes the `features_cell_day` table. `conn` must be a
    read_only=False connection (src/common/io.py) — the sole writer."""
    grid_cells = conn.execute("SELECT h3_index FROM dim_h3_cell").fetchdf()["h3_index"].tolist()

    for category in _CATEGORY_SUFFIX:
        _build_category_features(conn, category, grid_cells)

    dates = conn.execute("SELECT date FROM dim_date").fetchdf()["date"]
    fourier_df = build_fourier_features(dates)
    static_df = build_static_cell_features(conn)

    conn.register("fourier_features_v", fourier_df)
    conn.execute(
        "CREATE OR REPLACE TEMP TABLE fourier_features AS SELECT * FROM fourier_features_v"
    )
    conn.unregister("fourier_features_v")
    del fourier_df

    conn.register("static_features_v", static_df)
    conn.execute("CREATE OR REPLACE TEMP TABLE static_features AS SELECT * FROM static_features_v")
    conn.unregister("static_features_v")
    del static_df

    zero_fill_cols = [
        row[0]
        for row in conn.execute(
            "SELECT DISTINCT column_name FROM information_schema.columns "
            "WHERE table_name IN ('feat_total', 'feat_violent', 'feat_property', 'feat_vehicle') "
            "AND column_name NOT IN ('date', 'h3_cell')"
        ).fetchall()
    ]
    coalesce_selects = ",\n        ".join(f"COALESCE({c}, 0.0) AS {c}" for c in zero_fill_cols)

    query = f"""
        CREATE OR REPLACE TABLE features_cell_day AS
        SELECT
            g.h3_cell,
            g.date,
            {coalesce_selects},
            f.* EXCLUDE (date),
            s.base_rate_total,
            s.category_entropy
        FROM (SELECT h3_index AS h3_cell, date FROM dim_h3_cell CROSS JOIN dim_date) g
        LEFT JOIN feat_total ft ON g.h3_cell = ft.h3_cell AND g.date = ft.date
        LEFT JOIN feat_violent fv ON g.h3_cell = fv.h3_cell AND g.date = fv.date
        LEFT JOIN feat_property fp ON g.h3_cell = fp.h3_cell AND g.date = fp.date
        LEFT JOIN feat_vehicle fe ON g.h3_cell = fe.h3_cell AND g.date = fe.date
        LEFT JOIN fourier_features f ON g.date = f.date
        LEFT JOIN static_features s ON g.h3_cell = s.h3_cell
    """
    conn.execute(query)


def main() -> None:
    conn = open_warehouse_connection(read_only=False)
    try:
        build_feature_table(conn)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
