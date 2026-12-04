-- Singular test, external anchor for docs/01-plan.md's Phase 2 acceptance
-- line "SUM(panel.count) == COUNT(fct_incident) ± φιλτραρισμένα κελιά": the
-- "± filtered cells" gap is not hand-waving, it is exactly 253 in-scope
-- incidents (0.034% of 750,998) in the usable range (2020-01-01..
-- 2023-12-31) that fall in cells the grid's train-window rule excludes.
-- Measured once against the committed batch; if this count drifts, either
-- the grid rule changed (expected, needs a new measurement + comment
-- update here) or something regressed upstream (int_incidents_cleaned,
-- int_crime_taxonomy, or the grid's own WHERE clause) — this test cannot
-- tell those apart, it only pins the number so a silent change is caught.
select sum(t.n) as excluded_incident_count
from {{ ref('int_reporting_triangle') }} t
left join {{ ref('dim_h3_cell') }} g on t.h3_cell = g.h3_index
where t.date_occ between '2020-01-01' and '2023-12-31'
  and g.h3_index is null
having sum(t.n) != 253
