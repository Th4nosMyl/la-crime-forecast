-- Singular test, external anchor: 140 is ADR-002's vocabulary size
-- (tests/test_crime_taxonomy.py::test_adr_table_is_parsed_and_nonempty
-- pins the same number, parsed straight from the ADR markdown table).
-- Hardcoded literal deliberately, NOT len(var('crime_taxonomy')) — that
-- would make this test a tautology, since the model always has exactly as
-- many rows as its own input.
select count(*) as actual_row_count
from {{ ref('int_crime_taxonomy') }}
having count(*) != 140
