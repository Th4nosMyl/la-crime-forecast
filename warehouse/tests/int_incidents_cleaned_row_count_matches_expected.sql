-- Singular test, external anchor — same pattern as
-- stg_lapd_incidents_row_count_matches_expected.sql. NOTE on scope: this
-- confirms only INTERNAL consistency (the model's own bbox filter applied
-- correctly, no transcription/off-by-one between this number and the SQL
-- WHERE clause) — it does NOT validate that ADR-004's bbox itself is the
-- right choice of geographic boundary. The expected count was derived by
-- manually applying the same bbox this model uses, so a wrong bbox and a
-- correct implementation of that wrong bbox would both pass this test.
-- ADR-004 (not this test) is the place that argues the bbox itself is
-- reasonable.
select count(*) as actual_row_count
from {{ ref('int_incidents_cleaned') }}
having count(*) != {{ var("expected_cleaned_row_count") }}
