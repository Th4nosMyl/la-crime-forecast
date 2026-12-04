-- Singular test, external anchor: ADR-002 (docs/decisions/ADR-002-crime-
-- taxonomy.md, "Ποσοστά εντός scope") states the expected incident-level
-- composition once this taxonomy is applied — violent 30.21%, property
-- 29.27%, vehicle 26.42%, excluded 14.10% (measured there on the raw
-- source CSV, before int_incidents_cleaned's bbox/column filters). Doing
-- the incident-level join here, in the test only — int_crime_taxonomy
-- itself stays lookup-grain (140 rows), see that model's own comment for
-- why. Tolerance ±0.1pp, looser than the <0.05pp gap already measured by
-- hand against the committed batch, to leave headroom for a future batch's
-- natural drift without becoming meaningless.
with composition as (
    select
        tax.category,
        count(*) * 100.0 / sum(count(*)) over () as pct
    from {{ ref('int_incidents_cleaned') }} ic
    join {{ ref('int_crime_taxonomy') }} tax on ic.crm_cd = tax.crm_cd
    group by tax.category
),
expected (category, expected_pct) as (
    values
        ('violent', 30.21),
        ('property', 29.27),
        ('vehicle', 26.42),
        ('excluded', 14.10)
)
select composition.category, composition.pct, expected.expected_pct
from composition
join expected on composition.category = expected.category
where abs(composition.pct - expected.expected_pct) > 0.1
