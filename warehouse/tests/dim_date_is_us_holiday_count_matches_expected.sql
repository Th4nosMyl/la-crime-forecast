-- Singular test, external anchor: 43 is the count of dates in
-- dim_date.sql's own us_holidays VALUES list (11 US federal holidays x 4
-- years, minus 1 since Juneteenth was not yet federal in 2020) — see that
-- model's comment for the derivation and the independent re-check that
-- confirmed it. Catches a transcription slip between the documented count
-- and the actual VALUES list (a duplicate date, a missed line) that a
-- not_null test on is_us_holiday alone would not see.
select count(*) as actual_holiday_count
from {{ ref('dim_date') }}
where is_us_holiday
having count(*) != {{ var("expected_holiday_count") }}
