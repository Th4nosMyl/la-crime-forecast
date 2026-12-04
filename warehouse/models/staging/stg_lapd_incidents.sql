-- Staging: typing + rename only, 1:1 with bronze (docs/01-plan.md, Phase 2).
-- No filtering/exclusion of any crime code or field here — the ADR-003 §B3
-- classification (area_name/location/cross_street excluded as *features*) is
-- applied downstream in int_incidents_cleaned, not here. This model exists to
-- get types right and to pin the batch, nothing else.
--
-- Explicit column list, NOT `select *`: the bronze source also carries the
-- hive partition columns `batch_id`/`ingest_date`, which are properties of
-- OUR pull (lineage), not of the incident itself (ADR-003 §B3: "δεν
-- συγχωνεύονται"). `select *` would drag them into every downstream model
-- silently. We filter ON batch_id (it's the source's column, available for
-- the WHERE clause) without selecting it.
--
-- Filter column: batch_id (the hive partition key), per ingestion/schema.py's
-- LINEAGE_COLUMNS docstring ("Phase 2 should filter on batch_id ... and may
-- use _ingestion_batch_id for row-level verification") — the row-level
-- agreement between the two is checked separately, see
-- warehouse/tests/stg_lapd_incidents_batch_id_columns_agree.sql.

with source as (

    select * from {{ source('bronze', 'bronze_incidents') }}
    where batch_id = '{{ var("active_batch_id") }}'

)

select
    dr_no,

    -- date_rptd/date_occ arrive as ISO-timestamp strings but are always
    -- midnight (verified empirically: 0/1,004,894 rows have a non-"T00:00:00"
    -- time component in date_occ — see
    -- warehouse/tests/stg_lapd_incidents_date_occ_is_midnight.sql, which
    -- guards this assumption for future batches). Cast to DATE, not
    -- TIMESTAMP: the panel grain is (h3_cell, date) (ADR-001), and a bare
    -- DATE has no timezone of its own, which also means it can never be
    -- silently conflated with the tz-aware UTC `_ingested_at` below — these
    -- are LAPD-local calendar dates (when the incident happened/was
    -- reported), not UTC instants (ADR-003 §B3: "δεν συγχωνεύονται"). A
    -- plain `cast`, not `try_cast`: an unparseable value must break the
    -- build loudly, not become a silent NULL that a downstream `not_null`
    -- test would then treat as "missing" rather than "malformed".
    cast(date_rptd as date) as date_rptd,
    cast(date_occ as date) as date_occ,
    time_occ,

    area,
    area_name,
    rpt_dist_no,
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
    location,
    cross_street,

    cast(lat as double) as lat,
    cast(lon as double) as lon,

    -- Lineage columns (ADR-003 §B3, last bullet) — kept as-is, never typed
    -- as a feature. _ingested_at stays VARCHAR (a UTC ISO instant of our
    -- pull, not an incident fact); _ingestion_batch_id is the row-level
    -- verification column for the batch_id filter above.
    _ingested_at,
    _ingestion_batch_id

from source
