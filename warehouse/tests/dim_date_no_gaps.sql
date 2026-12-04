-- Singular test: MAX(date) - MIN(date) + 1 must equal COUNT(*) — proves the
-- calendar has zero gaps without needing a second list of dates as a
-- reference (the row count anchor test already pins the total; this one
-- pins contiguity). date_diff(), not a bare `-`: DATE minus DATE inside an
-- aggregate expression returns INTERVAL in this DuckDB version (not the
-- plain INTEGER a literal DATE-DATE subtraction gives), which then fails
-- to add against an integer literal.
select
    min(date) as min_date,
    max(date) as max_date,
    count(*) as actual_count,
    (date_diff('day', min(date), max(date)) + 1) as expected_count_from_range
from {{ ref('dim_date') }}
having count(*) != (date_diff('day', min(date), max(date)) + 1)
