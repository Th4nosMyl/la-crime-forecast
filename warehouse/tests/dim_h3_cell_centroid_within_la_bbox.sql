-- Singular test: every cell centroid must fall within the ADR-004 LA bbox
-- (lat in [33.60, 34.40], lon in [-118.75, -118.05]) — the same bound
-- int_incidents_cleaned already enforces on raw incident coordinates.
-- Covers docs/01-plan.md's Phase 2 acceptance line "καμία συντεταγμένη
-- εκτός LA bbox" at the grid level, not just the incident level. A
-- centroid outside the bbox would mean either a grid-membership bug (a
-- cell entering the grid from incidents with invalid coordinates, which
-- int_incidents_cleaned's own bbox filter should already prevent
-- upstream) or a centroid UDF bug (wrong resolution, wrong cell).
select h3_index, centroid_lat, centroid_lon
from {{ ref('dim_h3_cell') }}
where centroid_lat not between 33.60 and 34.40
   or centroid_lon not between -118.75 and -118.05
