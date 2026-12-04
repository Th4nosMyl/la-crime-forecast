"""dbt-duckdb connection plugin: registers two SQL scalar UDFs backed by the
Python `h3` package (pyproject.toml `geo` group) — not the DuckDB h3
community extension. See ADR-003
(docs/decisions/ADR-003-reporting-delay-and-ingestion.md) §A1 revision
2026-07-26 for why: this keeps geo tooling entirely inside the Python stack
already pinned for Phase 3, so the h3_cell computed here and the
one Phase 3's k-ring code computes with the same `h3` package can never
diverge — one library, not two.

`h3_cell_from_latlng(lat, lon) -> VARCHAR` — lat/lon to cell, used by
int_reporting_triangle and dim_h3_cell.

`h3_cell_to_latlng(cell) -> STRUCT(lat DOUBLE, lon DOUBLE)` — the inverse,
added for dim_h3_cell's centroid columns (docs/01-plan.md Phase 2 marts).
Single STRUCT-returning function rather than two separate lat/lon
functions: one `h3.cell_to_latlng` call per cell, so the two coordinates
can never come from different calls / desync.

Resolution 8 is hardcoded, not configurable: docs/00-problem-statement.md
§2 fixes H3 resolution 8 as the unit of spatial analysis for the whole
project, same status as the ADR-004 bbox constants (a spec decision, not a
runtime knob). Only `h3_cell_from_latlng` needs it — `h3_cell_to_latlng`
reads the resolution out of the cell index itself, same as any other H3
cell operation.

Loaded via warehouse/profiles.yml's `plugins:` config
(module: warehouse.dbt_plugins.h3_udf); `module_paths` in that same file
puts REPO_ROOT on sys.path so this dotted import resolves when `dbt` runs
as its own subprocess (warehouse/run_dbt.py sets DBT_MODULE_PATH for
exactly this).
"""

from __future__ import annotations

import h3
from dbt.adapters.duckdb.plugins import BasePlugin
from duckdb import DuckDBPyConnection, struct_type
from duckdb.sqltypes import DOUBLE, VARCHAR

_H3_RESOLUTION = 8


def _h3_cell_from_latlng(lat: float, lon: float) -> str:
    return h3.latlng_to_cell(lat, lon, _H3_RESOLUTION)


def _h3_cell_to_latlng(cell: str) -> dict[str, float]:
    lat, lon = h3.cell_to_latlng(cell)
    return {"lat": lat, "lon": lon}


class Plugin(BasePlugin):
    def configure_connection(self, conn: DuckDBPyConnection) -> None:
        conn.create_function(
            "h3_cell_from_latlng",
            _h3_cell_from_latlng,
            [DOUBLE, DOUBLE],
            VARCHAR,
        )
        conn.create_function(
            "h3_cell_to_latlng",
            _h3_cell_to_latlng,
            [VARCHAR],
            struct_type({"lat": DOUBLE, "lon": DOUBLE}, connection=conn),
        )
