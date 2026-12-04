{#
    Inverse of h3_cell_from_latlng.sql — h3_cell -> (lat, lon) centroid.
    Calls the `h3_cell_to_latlng` SQL UDF registered by
    warehouse/dbt_plugins/h3_udf.py, which returns a single STRUCT(lat, lon)
    so both coordinates come from one `h3.cell_to_latlng` call — no risk of
    lat/lon desync from two independent calls.

    One caller today: dim_h3_cell's centroid_lat/centroid_lon columns
    (docs/01-plan.md Phase 2 marts). Also used (via h3_cell_from_latlng, not
    this macro) by dim_h3_cell_centroid_roundtrips_to_h3_index.sql to prove
    the two UDFs agree with each other.
#}
{% macro h3_cell_to_latlng(cell_col) %}
    h3_cell_to_latlng({{ cell_col }})
{% endmacro %}
