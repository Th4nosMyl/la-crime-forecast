-- Singular test: every crm_cd in int_incidents_cleaned must resolve to a
-- known category (including 'excluded' — that's a resolved code, not
-- unmapped). Measured 0 unmapped codes on the committed batch: all 140
-- distinct crm_cd values in the data are present in the ADR-002
-- vocabulary. This is a tripwire for a future batch introducing a crm_cd
-- outside the 140-code taxonomy — must fail the build loudly rather than
-- silently drop/mis-attribute incidents downstream.
select ic.dr_no, ic.crm_cd
from {{ ref('int_incidents_cleaned') }} ic
left join {{ ref('int_crime_taxonomy') }} tax on ic.crm_cd = tax.crm_cd
where tax.category is null
