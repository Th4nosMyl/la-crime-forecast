-- Singular test: day_of_week, month, day_of_year must be within their
-- valid ranges. Not a real-world data-quality concern (these are pure
-- functions of `date`) but a tripwire for a wrong DuckDB function choice
-- (e.g. dayofweek() 0-6 instead of isodow() 1-7 — same failure mode this
-- model's comment already flags as a footgun).
select date, day_of_week, month, day_of_year
from {{ ref('dim_date') }}
where day_of_week not between 1 and 7
   or month not between 1 and 12
   or day_of_year not between 1 and 366
