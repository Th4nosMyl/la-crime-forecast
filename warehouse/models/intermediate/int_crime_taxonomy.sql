-- Intermediate: 140 crm_cd codes classified into violent/property/vehicle/
-- excluded per ADR-002 (docs/decisions/ADR-002-crime-taxonomy.md). Lookup
-- grain — 1 row = 1 code — NOT per-incident: docs/01-plan.md's Phase 2
-- model list ("140 codes → 3+1 groups") reads as a code-level partition,
-- and the per-incident join belongs to fct_incident (Phase 2, marts),
-- not here.
--
-- conf/crime_taxonomy.yml is the single source of truth, already pinned to
-- ADR-002 by tests/test_crime_taxonomy.py. warehouse/run_dbt.py's
-- load_crime_taxonomy_var reads it directly into the `crime_taxonomy` var
-- at build time — no seed file, no second copy, zero drift risk by
-- construction (there is nothing here that could go stale independently
-- of the yml).
--
-- Classifies on crm_cd only — int_incidents_cleaned's primary/reported
-- offense column, the same one ingestion/sanity_check.py:55,352
-- (_CSV_CRM_CD_COLUMN = "Crm Cd") already uses for the equivalent job at
-- the ingestion layer. crm_cd_1..4 are deliberately NOT used for
-- classification: measured on int_incidents_cleaned (1,002,654 rows),
-- crm_cd_1 differs from crm_cd in 1,964 rows and is NULL in 11 (crm_cd
-- itself is never NULL); crm_cd_2/3/4 (populated in 68,935 / 2,314 / 64
-- rows respectively) contain values entirely outside this 140-code
-- vocabulary (e.g. 430, 521, 972, 990, 998, 999 — administrative/generic
-- codes, not classifiable crime types). Joining on them would produce
-- unmapped values by construction, not a data-quality finding worth
-- surfacing here — out of scope for this model.
--
-- excluded codes are KEPT here, tagged category='excluded', not dropped:
-- dropping them would make "known-excluded" indistinguishable from
-- "genuinely unrecognized code" on a downstream left join, and
-- int_crime_taxonomy_no_unmapped_code.sql needs that distinction. The
-- actual removal of excluded incidents from y_total (ADR-002 §3) happens
-- in fct_incident via structural INNER JOIN — see docs/01-plan.md's
-- Phase 2 acceptance criteria.
--
-- crm_cd is VARCHAR in int_incidents_cleaned (bronze/staging pass numeric
-- LAPD codes through as strings) — matched here, not cast downstream.

select * from (values
    {% for row in var('crime_taxonomy') %}
    ('{{ row.code }}', '{{ row.category }}'){%- if not loop.last %},{% endif %}
    {% endfor %}
) as t(crm_cd, category)
