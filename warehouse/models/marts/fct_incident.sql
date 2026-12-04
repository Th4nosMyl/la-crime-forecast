-- Marts: the incident-grain fact table (docs/01-plan.md:143, "grain: 1 row
-- = 1 incident"). Structural exclusion of category = 'excluded' via
-- INNER JOIN (not LEFT JOIN + WHERE) — same pattern as
-- int_reporting_triangle.sql, so y_total = y_violent + y_property +
-- y_vehicle (ADR-002 §3) holds here too, not just in that table.
--
-- Usable-range cutoff (docs/00-problem-statement.md §5, ADR-003 §A5):
-- date_occ <= 2023-12-31. This is what docs/01-plan.md's Phase 2 acceptance
-- "καμία μελλοντική ημερομηνία" means at this grain — not a comparison
-- against today's system date (max date_occ in the raw data is
-- 2024-12-30, so a > CURRENT_DATE check would be permanently, trivially
-- true and catch nothing). "Καμία γραμμή με date_occ >= 2024-01-01
-- χρησιμοποιείται πουθενά" is 00-problem-statement.md's own wording.
--
-- Grid membership (dim_h3_cell's >= 5 in-scope incidents / train-window
-- rule) is deliberately NOT applied here: this fact table represents every
-- incident that actually happened, independent of whether its cell is
-- dense enough to enter the modeling grid. That filtering is
-- panel_cell_day's job (next model, via the dim_h3_cell cross join) — the
-- resulting gap is exactly docs/01-plan.md's "SUM(panel.count) ==
-- COUNT(fct_incident) ± φιλτραρισμένα κελιά" acceptance line. Measured:
-- 253 of this table's rows fall outside the grid
-- (dim_h3_cell_grid_excludes_expected_incident_count.sql already pins this
-- number independently, from the dim_h3_cell side).
--
-- Columns: only what a known caller needs. No post-hoc/forbidden fields
-- (weapon_*, premis_*, vict_*, mocodes, status*) — those stay raw-only in
-- int_incidents_cleaned for lineage, never selected past that point. No
-- crm_cd/crm_cd_1-4/crm_cd_desc either: 00-problem-statement.md:112
-- forbids "crime_code του ίδιου περιστατικού" as a feature, and `category`
-- is already the one permitted, derived representation — no caller needs
-- the raw code today.
--
-- h3_cell: h3_cell_from_latlng macro, third caller (after
-- int_reporting_triangle, dim_h3_cell's round-trip test) — same UDF, no
-- new computation.
--
-- No bbox re-check here: lat/lon are unchanged pass-through from
-- int_incidents_cleaned (no new computation path, unlike dim_h3_cell's
-- centroid, which is why THAT model has its own bbox test). Re-testing an
-- already-structurally-guaranteed invariant a third time with no new code
-- behind it would be YAGNI-violating busywork, not a real safety net.

select
    i.dr_no,
    i.date_occ,
    i.date_rptd,
    i.lat,
    i.lon,
    {{ h3_cell_from_latlng('i.lat', 'i.lon') }} as h3_cell,
    t.category

from {{ ref('int_incidents_cleaned') }} as i
inner join {{ ref('int_crime_taxonomy') }} as t
    on i.crm_cd = t.crm_cd
where t.category != 'excluded'
  and i.date_occ <= '2023-12-31'
