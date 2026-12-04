-- Singular test: stg_lapd_incidents must contain rows from exactly ONE
-- batch, and it must be the one pinned in conf/warehouse.yml. Catches the
-- case row-count-alone can miss: the filter matching a DIFFERENT batch that
-- happens to have the same row count as active_batch_id.
select
    count(distinct _ingestion_batch_id) as n_distinct_batches,
    max(_ingestion_batch_id) as observed_batch_id
from {{ ref('stg_lapd_incidents') }}
having
    count(distinct _ingestion_batch_id) != 1
    or max(_ingestion_batch_id) != '{{ var("active_batch_id") }}'
