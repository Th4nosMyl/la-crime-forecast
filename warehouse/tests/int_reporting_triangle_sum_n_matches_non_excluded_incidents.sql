-- Singular test, reconciliation: SUM(n) across the whole triangle must
-- equal the count of int_incidents_cleaned rows joined to a non-excluded
-- int_crime_taxonomy category — the same incident-level join
-- int_reporting_triangle.sql itself does, just re-derived independently
-- here as a test rather than trusted by construction. Catches a join or
-- group-by bug (e.g. an accidental fan-out from a bad join key, or a
-- category silently miscounted) that a per-column not_null test can't see.
with triangle_total as (
    select sum(n) as n from {{ ref('int_reporting_triangle') }}
),
incident_total as (
    select count(*) as n
    from {{ ref('int_incidents_cleaned') }} as i
    inner join {{ ref('int_crime_taxonomy') }} as t
        on i.crm_cd = t.crm_cd
    where t.category != 'excluded'
)
select triangle_total.n as triangle_n, incident_total.n as incident_n
from triangle_total, incident_total
where triangle_total.n != incident_total.n
