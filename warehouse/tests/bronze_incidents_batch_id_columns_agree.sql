-- Singular test over the RAW bronze source (not stg_lapd_incidents): the
-- hive partition column `batch_id` must equal the row-level
-- `_ingestion_batch_id` for every row, across the whole source — not just
-- within the one batch stg_lapd_incidents filters to. This is the
-- "row-level verification" half of ingestion/schema.py's LINEAGE_COLUMNS
-- docstring; stg_lapd_incidents' WHERE clause filters ON batch_id, so this
-- test confirms that column actually means what bronze.py's docstring
-- claims it means.
select dr_no, batch_id, _ingestion_batch_id
from {{ source('bronze', 'bronze_incidents') }}
where batch_id != _ingestion_batch_id
