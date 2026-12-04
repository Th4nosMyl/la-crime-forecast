-- Singular test, external anchor: 750,998 is the measured count of
-- int_incidents_cleaned INNER JOIN int_crime_taxonomy (category !=
-- 'excluded') WHERE date_occ <= 2023-12-31 — the reconciliation test named
-- explicitly in docs/01-plan.md's Phase 2 acceptance for fct_incident.
-- Deliberately re-derives the join here rather than trusting the model by
-- construction, same reasoning as
-- int_reporting_triangle_sum_n_matches_non_excluded_incidents.sql: catches
-- a join/filter bug (fan-out, wrong cutoff operator, missing category
-- filter) that a bare not_null test can't see.
with expected as (
    select count(*) as n
    from {{ ref('int_incidents_cleaned') }} as i
    inner join {{ ref('int_crime_taxonomy') }} as t
        on i.crm_cd = t.crm_cd
    where t.category != 'excluded'
      and i.date_occ <= '2023-12-31'
),
actual as (
    select count(*) as n from {{ ref('fct_incident') }}
)
select actual.n as actual_row_count, expected.n as expected_row_count
from actual, expected
where actual.n != expected.n
   or actual.n != {{ var("expected_incident_row_count") }}
