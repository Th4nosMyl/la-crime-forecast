-- Singular test, the acceptance criterion itself (docs/01-plan.md:164,
-- "SUM(panel.count) == COUNT(fct_incident) ± φιλτραρισμένα κελιά"): exact
-- equality, not a loose tolerance, because the gap is already pinned to a
-- precise number by two independent measurements —
-- dim_h3_cell_grid_excludes_expected_incident_count.sql (from the
-- dim_h3_cell side) and fct_incident.sql's own comment. SUM(y_total) +
-- 253 must equal COUNT(fct_incident) exactly; 253 is the count of
-- fct_incident rows whose h3_cell falls outside dim_h3_cell's train-window
-- grid, which panel_cell_day structurally cannot represent (its grid IS
-- dim_h3_cell).
with panel_total as (
    select sum(y_total) as n from {{ ref('panel_cell_day') }}
),
incident_total as (
    select count(*) as n from {{ ref('fct_incident') }}
)
select panel_total.n as panel_sum, incident_total.n as incident_count
from panel_total, incident_total
where panel_total.n + 253 != incident_total.n
