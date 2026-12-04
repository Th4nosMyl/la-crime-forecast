-- Singular test, tripwire (not expected to ever fire by construction — same
-- role as int_incidents_cleaned's unique(dr_no) self-check): date_occ must
-- never reach 2024-01-01, the usable-range cutoff
-- (docs/00-problem-statement.md §5, ADR-003 §A5). fct_incident.sql's own
-- WHERE already enforces this; this test fails the build loudly if a
-- future edit ever weakens or removes that filter, instead of silently
-- leaking post-NIBRS-transition rows (00-problem-statement.md: y_violent
-- collapses to ~5% of normal, y_property degrades ~50%, an artifact of the
-- RMS->NIBRS migration, not real crime data) into anything downstream.
select dr_no, date_occ
from {{ ref('fct_incident') }}
where date_occ >= '2024-01-01'
