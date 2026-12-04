-- Marts: the hard grain (docs/01-plan.md:144, "1 row = (h3_cell, date)").
-- Last model of Phase 2 — every downstream Phase 3 feature and Phase 4/5
-- model reads this table.
--
-- Source: fct_incident, not int_reporting_triangle. Both would produce the
-- same numbers (SUM(n) FROM int_reporting_triangle WHERE date_occ <=
-- '2023-12-31' = 750,998 = COUNT(fct_incident), verified) — this is an
-- architectural choice, not a numeric one. fct_incident already has the
-- usable-range cutoff (date_occ <= 2023-12-31) and the excluded-category
-- exclusion baked in and tested; sourcing from int_reporting_triangle would
-- mean re-deriving that same WHERE date_occ <= '2023-12-31' filter a third
-- time. Marts-on-marts, not back into intermediate/.
--
-- Column names: y_violent, y_property, y_vehicle, y_total — matching
-- docs/00-problem-statement.md:65-73's own target naming exactly
-- ("y_total = y_violent + y_property + y_vehicle εξ ορισμού"), not an
-- invented n_* convention that Phase 3+ would have to rename around.
--
-- Zero-fill: dim_h3_cell CROSS JOIN dim_date FIRST (the full, dense grid —
-- 1,488 x 1,461 = 2,173,968 rows), THEN LEFT JOIN the aggregated counts.
-- Never the other order — an aggregate-first LEFT JOIN would silently drop
-- every (cell, day) with zero incidents, exactly the "ρητά μηδενικά" that
-- docs/00-problem-statement.md §2 requires. COALESCE(..., 0) is applied to
-- each of y_violent/y_property/y_vehicle individually, BEFORE summing into
-- y_total — not coalesced after — so y_total = y_violent + y_property +
-- y_vehicle holds by construction, not as something that could fail.
--
-- CTE ordering for memory (docs/01-plan.md:157-159's explicit warning):
-- aggregate fct_incident down to (h3_cell, date_occ, category) FIRST
-- (602,650 rows, measured) — never cross-join dim_h3_cell x dim_date first
-- and GROUP BY on top of the resulting 2.17M rows. The cross join only
-- ever meets an already-small aggregate.
--
-- Zero-inflation (informational, not a gate): 77.62% of rows have
-- y_total = 0 (1,687,524 / 2,173,968, measured) — well under the "98%+"
-- ADR-001 used to reject H3 resolution 9. Confirms this grid is dense
-- enough for the daily panel design ADR-001 committed to.

with incident_counts as (

    select
        h3_cell,
        date_occ as date,
        category,
        count(*) as n

    from {{ ref('fct_incident') }}
    group by h3_cell, date_occ, category

),

pivoted as (

    select
        h3_cell,
        date,
        sum(case when category = 'violent' then n else 0 end) as y_violent,
        sum(case when category = 'property' then n else 0 end) as y_property,
        sum(case when category = 'vehicle' then n else 0 end) as y_vehicle

    from incident_counts
    group by h3_cell, date

)

select
    g.h3_index as h3_cell,
    d.date,
    coalesce(p.y_violent, 0) as y_violent,
    coalesce(p.y_property, 0) as y_property,
    coalesce(p.y_vehicle, 0) as y_vehicle,
    coalesce(p.y_violent, 0) + coalesce(p.y_property, 0) + coalesce(p.y_vehicle, 0) as y_total

from {{ ref('dim_h3_cell') }} as g
cross join {{ ref('dim_date') }} as d
left join pivoted as p
    on g.h3_index = p.h3_cell
    and d.date = p.date
