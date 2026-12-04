-- Singular test: date_occ > date_rptd is logically impossible (an incident
-- can't be reported before it happened). Measured 0 rows today on the
-- committed batch. This is a data-integrity gate, not a transform —
-- int_incidents_cleaned.sql deliberately does not filter/correct this case
-- itself (see that model's closing comment); if it ever fires, the build
-- must fail loudly rather than silently feed an impossible row into
-- int_reporting_triangle.
select dr_no, date_occ, date_rptd
from {{ ref('int_incidents_cleaned') }}
where date_occ > date_rptd
