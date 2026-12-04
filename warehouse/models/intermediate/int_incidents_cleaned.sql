-- Intermediate: dedup + bbox/invalid-coords filter + date reconciliation,
-- on top of stg_lapd_incidents (docs/01-plan.md, Phase 2).
--
-- Dedup (dr_no): NOT implemented as a row-dropping transform here. Measured
-- 0 duplicate dr_no in stg_lapd_incidents, and it is structurally impossible
-- today for this model to ever see one: bronze's structural check (ε)
-- rejects a batch with a duplicate dr_no before it's ever written
-- (ingestion/schema.py), and stg_lapd_incidents pins to exactly one
-- batch_id (docs/01-plan.md, Phase 2) — there is no code path today where
-- two batches get unioned into this model's input. A QUALIFY/row_number()
-- transform here would be dead code under the current architecture. Instead: unique(dr_no) test below, as a tripwire — if the
-- architecture ever changes (e.g. a future multi-batch union), this breaks
-- the build immediately instead of silently double-counting incidents in
-- fct_incident/panel_cell_day.
--
-- ADR-003 §B3 exclusion, applied HERE for the first time in the DAG
-- (stg_lapd_incidents keeps everything, raw fidelity): area/area_name/
-- rpt_dist_no are admin-id proxies (§4 golden rule — same transferability
-- problem as ADR-001's "no LAPD-specific IDs"). location/cross_street are
-- excluded for a different reason — engineering judgment, not leakage:
-- redundant vs. the already-selected lat/lon, low generalizability as
-- LA-specific street toponyms, and (cross_street specifically) low/falling
-- coverage. None of these five columns are selected below.
--
-- crm_cd/crm_cd_1-4/crm_cd_desc are kept — they feed int_crime_taxonomy
-- (a sibling model), never a feature themselves (ADR-002).

with cleaned as (

    select
        dr_no,
        date_rptd,
        date_occ,
        time_occ,

        part_1_2,
        crm_cd,
        crm_cd_desc,
        mocodes,
        vict_age,
        vict_sex,
        vict_descent,
        premis_cd,
        premis_desc,
        weapon_used_cd,
        weapon_desc,
        status,
        status_desc,
        crm_cd_1,
        crm_cd_2,
        crm_cd_3,
        crm_cd_4,

        lat,
        lon,

        _ingested_at,
        _ingestion_batch_id

    from {{ ref('stg_lapd_incidents') }}

    -- Bbox / invalid-coords filter (ADR-004): rows outside this box are
    -- EXCLUDED entirely, not flagged. Measured on the committed batch: this
    -- drops exactly 2,240 rows, all of them the (0,0) geocoding-failure
    -- sentinel — see ADR-004 for the buffer rationale and the revision
    -- trigger if a future batch has real points outside this box.
    where lat between 33.60 and 34.40
      and lon between -118.75 and -118.05

)

select * from cleaned

-- Date reconciliation (ADR-003 §A1/§A5): date_occ and date_rptd pass
-- through unchanged, as separate raw DATE columns — no merged/derived
-- "event date", no delay/lag column computed here. That belongs to
-- int_reporting_triangle (Phase 2, next model), which needs the full,
-- untouched occ/rptd pairing (including the long tail — ADR-003 §Α treats
-- long reporting lag as a real, if rare, phenomenon, not an error) to
-- reconstruct what was known as of any historical t. Filtering or capping
-- lag here would bias that reconstruction and duplicate/conflict with
-- ADR-003 §A1's single as-of mechanism. The one logically impossible case
-- (date_occ > date_rptd) is checked as a singular test, not handled here,
-- because it is a data-integrity gate (0 rows today), not a transform.
