"""Shared synthetic in-memory DuckDB fixture builder for
tests/test_models_b{0..4}.py and tests/test_models_dataset*.py (Phase 5)
— not itself collected by pytest (no `test_` prefix). Same tests/
convention as Phase 3: no real data, no network (see
tests/test_features_asof_leakage.py).
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

CELLS = ["cell_0", "cell_1"]


def make_conn(
    start: date,
    end: date,
    triangle_rows: list[tuple[str, date, date, str, int]],
    incident_rows: list[tuple[str, date, date, float, float, str, str]] | None = None,
    feature_rows: pd.DataFrame | None = None,
    panel_rows: pd.DataFrame | None = None,
) -> duckdb.DuckDBPyConnection:
    """A minimal in-memory warehouse: dim_date/dim_h3_cell (fixed 2-cell
    grid) + int_reporting_triangle/fct_incident from the given rows, plus
    an optional features_cell_day for B3 and an optional panel_cell_day
    for Phase 5's dataset.py (target column source — same table every
    baseline/backtest already reads from, tests/test_models_backtest.py's
    own local panel_cell_day fixture predates this shared one and is left
    as-is, not migrated here).
    """
    conn = duckdb.connect(":memory:")

    conn.execute(
        f"""
        CREATE TABLE dim_date AS
        SELECT
            d AS date,
            isodow(d) AS day_of_week,
            month(d) AS month,
            isodow(d) IN (6, 7) AS is_weekend,
            -- Fixture-only stand-in: no holiday calendar here (real
            -- dim_date.sql's hardcoded VALUES list is Phase 2, out of
            -- scope for this synthetic fixture) — always false, not used
            -- by any assertion that depends on a specific holiday date.
            false AS is_us_holiday
        FROM (SELECT unnest(generate_series(DATE '{start}', DATE '{end}', INTERVAL 1 DAY)) AS d)
        """
    )

    grid = pd.DataFrame(
        {
            "h3_index": CELLS,
            "centroid_lat": [34.05, 34.10],
            "centroid_lon": [-118.25, -118.30],
            "dist_to_downtown_km": [0.0, 6.0],
        }
    )
    conn.register("grid_v", grid)
    conn.execute("CREATE TABLE dim_h3_cell AS SELECT * FROM grid_v")
    conn.unregister("grid_v")

    triangle = pd.DataFrame(
        triangle_rows, columns=["h3_cell", "date_occ", "date_rptd", "category", "n"]
    )
    conn.register("triangle_v", triangle)
    conn.execute(
        "CREATE TABLE int_reporting_triangle AS SELECT "
        "h3_cell::VARCHAR AS h3_cell, date_occ::DATE AS date_occ, "
        "date_rptd::DATE AS date_rptd, category::VARCHAR AS category, n::BIGINT AS n "
        "FROM triangle_v"
    )
    conn.unregister("triangle_v")

    incidents = pd.DataFrame(
        incident_rows or [],
        columns=["dr_no", "date_occ", "date_rptd", "lat", "lon", "h3_cell", "category"],
    )
    conn.register("incidents_v", incidents)
    conn.execute(
        "CREATE TABLE fct_incident AS SELECT "
        "dr_no::VARCHAR AS dr_no, date_occ::DATE AS date_occ, date_rptd::DATE AS date_rptd, "
        "lat::DOUBLE AS lat, lon::DOUBLE AS lon, h3_cell::VARCHAR AS h3_cell, "
        "category::VARCHAR AS category FROM incidents_v"
    )
    conn.unregister("incidents_v")

    if feature_rows is not None:
        conn.register("features_v", feature_rows)
        conn.execute("CREATE TABLE features_cell_day AS SELECT * FROM features_v")
        conn.unregister("features_v")

    if panel_rows is not None:
        conn.register("panel_v", panel_rows)
        conn.execute(
            "CREATE TABLE panel_cell_day AS SELECT "
            "h3_cell::VARCHAR AS h3_cell, date::DATE AS date, "
            "y_violent::BIGINT AS y_violent, y_property::BIGINT AS y_property, "
            "y_vehicle::BIGINT AS y_vehicle, y_total::BIGINT AS y_total FROM panel_v"
        )
        conn.unregister("panel_v")

    return conn
