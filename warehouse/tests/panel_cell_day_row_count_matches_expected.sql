-- Singular test, external anchor: 2,173,968 = 1,488 (dim_h3_cell) x 1,461
-- (dim_date), already independently verified twice in earlier rounds.
-- Catches a join fan-out or a filtered cross join (e.g. an accidental
-- INNER JOIN instead of CROSS JOIN dropping cell/date combinations).
select count(*) as actual_row_count
from {{ ref('panel_cell_day') }}
having count(*) != {{ var("expected_panel_row_count") }}
