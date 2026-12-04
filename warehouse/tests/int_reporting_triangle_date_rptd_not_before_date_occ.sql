-- Singular test: date_rptd < date_occ is logically impossible (an incident
-- can't be reported before it happened). Already gated upstream
-- (int_incidents_cleaned_date_occ_not_after_date_rptd.sql), but re-checked
-- here at this derived grain — cheap, and it fails the build immediately
-- if a future upstream regression ever slips one impossible row into every
-- as-of feature downstream, instead of surfacing only as a silent leakage
-- bug in Phase 3.
select h3_cell, date_occ, date_rptd, category, n
from {{ ref('int_reporting_triangle') }}
where date_rptd < date_occ
