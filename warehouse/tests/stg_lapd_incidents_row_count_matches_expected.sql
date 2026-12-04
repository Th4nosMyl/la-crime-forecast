-- Singular test, external anchor (mirrors ingestion structural check (γ)):
-- stg_lapd_incidents' row count must equal conf/warehouse.yml's
-- expected_row_count exactly. Fails (returns a row) if the batch_id filter
-- silently matched zero rows, more than one batch, or if the underlying
-- bronze_incidents view changed under us.
select count(*) as actual_row_count
from {{ ref('stg_lapd_incidents') }}
having count(*) != {{ var("expected_row_count") }}
