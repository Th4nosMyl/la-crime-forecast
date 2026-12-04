{{ config(materialized='table') }}

-- Reporting triangle (ADR-003 §A1, revised 2026-07-26): the single as-of
-- source for every lag/rolling/k-ring feature in Phase 3, for ALL FOUR
-- targets (y_total, y_violent, y_property, y_vehicle — see revision note
-- for why `category` is part of the grain).
--
-- Grain: 1 row = (h3_cell, date_occ, date_rptd, category, n) — n incidents
-- of `category` that occurred on date_occ in h3_cell, and were reported on
-- date_rptd. A future as-of view does:
--   SELECT h3_cell, date_occ, SUM(n)
--   FROM int_reporting_triangle
--   WHERE date_rptd <= t [AND category = '...']
--   GROUP BY h3_cell, date_occ
-- for y_total (no category filter) or any of the three secondary targets
-- (with one) — one mechanism, not four.
--
-- Known-at-t: date_occ/date_rptd pass through raw,
-- unchanged from int_incidents_cleaned. h3_cell and category are
-- deterministic functions of attributes already known at incident time
-- (lat/lon, crm_cd) — nothing computed here is unknown at occurrence time.
-- The leakage control lives entirely in HOW a downstream consumer filters
-- this table (WHERE date_rptd <= t), never in this table's own
-- construction.
--
-- category != 'excluded' (INNER JOIN, not LEFT JOIN + WHERE) mirrors the
-- structural exclusion fct_incident will apply (docs/01-plan.md Phase 2
-- acceptance) — so y_total = y_violent + y_property + y_vehicle holds for
-- every as-of view built on this table, not only on the final fact table.
-- Consequence: a (cell, date_occ) with only excluded-category incidents
-- does not appear here at all, for any date_rptd — a silent zero, same
-- convention as the panel's cross-join zeros (docs/00-problem-statement.md
-- §2).
--
-- materialized='table' (override of the intermediate-layer view default,
-- warehouse/dbt_project.yml): this table is read repeatedly, with as-of
-- WHERE filters, throughout Phase 3 — recomputing the join+groupby on
-- every read would be pure waste.

with categorized as (

    select
        i.date_occ,
        i.date_rptd,
        i.lat,
        i.lon,
        t.category

    from {{ ref('int_incidents_cleaned') }} as i
    inner join {{ ref('int_crime_taxonomy') }} as t
        on i.crm_cd = t.crm_cd
    where t.category != 'excluded'

)

select
    {{ h3_cell_from_latlng('lat', 'lon') }} as h3_cell,
    date_occ,
    date_rptd,
    category,
    count(*) as n

from categorized
group by all
