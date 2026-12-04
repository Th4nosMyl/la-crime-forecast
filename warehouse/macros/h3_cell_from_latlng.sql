{#
    Single definition of lat/lon -> h3_cell, resolution 8
    (docs/00-problem-statement.md §2, hardcoded — a fixed spec constant,
    not a runtime var, same status as ADR-004's bbox numbers).

    Calls the `h3_cell_from_latlng` SQL UDF registered by
    warehouse/dbt_plugins/h3_udf.py (a dbt-duckdb connection plugin backed
    by the Python `h3` package) — NOT the DuckDB h3 community extension.
    See ADR-003 §A1 revision 2026-07-26 for why.

    Two real callers in this phase (docs/01-plan.md Phase 2 model list):
    int_reporting_triangle (now) and dim_h3_cell (next model in the same
    list) — factored out so both can never compute h3_cell differently.
#}
{% macro h3_cell_from_latlng(lat_col, lon_col) %}
    h3_cell_from_latlng({{ lat_col }}, {{ lon_col }})
{% endmacro %}
