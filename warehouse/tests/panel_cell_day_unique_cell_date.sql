-- Singular test: (h3_cell, date) must be unique — the hard grain's own PK.
-- Plain GROUP BY/HAVING, not dbt_utils.unique_combination_of_columns: that
-- macro requires the dbt_utils package, which is outside this project's
-- closed stack no new dependency for a two-line check.
select h3_cell, date, count(*) as n
from {{ ref('panel_cell_day') }}
group by h3_cell, date
having count(*) > 1
