-- Singular test over the RAW bronze source: date_occ must always carry a
-- midnight time component ("...T00:00:00...") on every row seen so far
-- (verified empirically: 0/1,004,894 in the committed batch). This is the
-- guard for stg_lapd_incidents' `cast(date_occ as date)` — if a future
-- batch ever brings a real time-of-day into date_occ, that cast would
-- silently discard it. This test fails loudly first.
select dr_no, date_occ
from {{ source('bronze', 'bronze_incidents') }}
where date_occ not like '%T00:00:00%'
