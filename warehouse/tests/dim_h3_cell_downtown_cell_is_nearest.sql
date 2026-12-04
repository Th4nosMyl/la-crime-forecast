-- Singular test: the cell that actually CONTAINS the ADR-005 downtown
-- anchor (34.0522, -118.2437) must be the row with the minimum
-- dist_to_downtown_km, and that minimum must be well under one h3
-- resolution-8 edge length (~0.531 km — h3.average_hexagon_edge_length(8)).
-- Verified independently in Python before this test was written: downtown
-- falls in cell 8829a1d757fffff, which IS in the strict as-of grid, at
-- measured distance 0.2473 km. Catches a sign error on longitude or
-- swapped Haversine arguments — those produce a "plausible looking"
-- distance column that nonetheless puts the nearest cell far from where
-- downtown actually is.
with downtown_cell as (
    select {{ h3_cell_from_latlng('34.0522', '-118.2437') }} as h3_index
),
nearest as (
    select h3_index, dist_to_downtown_km
    from {{ ref('dim_h3_cell') }}
    order by dist_to_downtown_km asc
    limit 1
)
select nearest.h3_index, nearest.dist_to_downtown_km, downtown_cell.h3_index as expected_h3_index
from nearest, downtown_cell
where nearest.h3_index != downtown_cell.h3_index
   or nearest.dist_to_downtown_km >= 0.531
