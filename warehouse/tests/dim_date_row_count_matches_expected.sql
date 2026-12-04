-- Singular test, external anchor: 1,461 is the measured day count of the
-- usable range (2020-01-01..2023-12-31 inclusive — 2020 is a leap year,
-- 366 + 365 + 365 + 365). Catches transcription/off-by-one between
-- conf/warehouse.yml's expected_date_row_count and dim_date.sql's own
-- generate_series bounds.
select count(*) as actual_row_count
from {{ ref('dim_date') }}
having count(*) != {{ var("expected_date_row_count") }}
