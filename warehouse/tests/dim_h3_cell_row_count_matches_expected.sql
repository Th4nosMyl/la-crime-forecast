-- Singular test, external anchor: 1,488 is a MEASURED count (grid rule
-- applied to the committed batch), not the "~1,700 cells" estimate in
-- docs/00-problem-statement.md §2 — that number was never verified against
-- real data. Catches transcription/off-by-one between conf/warehouse.yml's
-- expected_grid_cell_count and dim_h3_cell.sql's own grid-membership WHERE
-- clause — does NOT re-validate the >=5/train-window rule itself, that's
-- docs/00-problem-statement.md's job (see dim_h3_cell.sql's own comment).
select count(*) as actual_row_count
from {{ ref('dim_h3_cell') }}
having count(*) != {{ var("expected_grid_cell_count") }}
