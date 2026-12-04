-- Singular test: y_total = y_violent + y_property + y_vehicle in every row.
-- Tautological by construction (the model computes y_total as that exact
-- sum of already-coalesced parts) — measured 0 violations across the whole
-- panel during planning. Written anyway, same tripwire spirit as
-- int_incidents_cleaned's unique(dr_no) self-check: guards against a
-- future edit to the model breaking the invariant silently.
select h3_cell, date, y_violent, y_property, y_vehicle, y_total
from {{ ref('panel_cell_day') }}
where y_total != y_violent + y_property + y_vehicle
