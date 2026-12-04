-- Singular test, the core correctness check: feeding a cell's own centroid
-- back through h3_cell_from_latlng (the macro int_reporting_triangle
-- already uses to go lat/lon -> cell) must return that same h3_index. Ties
-- the two UDFs (h3_cell_to_latlng, h3_cell_from_latlng) together — catches
-- swapped lat/lon arguments, a wrong resolution in either UDF, or a
-- mismatched STRUCT field, none of which a plain not_null test would see.
select h3_index, centroid_lat, centroid_lon
from {{ ref('dim_h3_cell') }}
where {{ h3_cell_from_latlng('centroid_lat', 'centroid_lon') }} != h3_index
