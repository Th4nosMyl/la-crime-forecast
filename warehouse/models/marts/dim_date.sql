-- Marts: the calendar dimension (docs/01-plan.md:142, "calendar +
-- holidays") — the other side of panel_cell_day's cross join with
-- dim_h3_cell (docs/01-plan.md:157). Grain: 1 row = 1 calendar day.
--
-- Range: exactly the usable range, 2020-01-01..2023-12-31
-- (docs/00-problem-statement.md §5, ADR-003's cutoff — unchanged), not a
-- wider window. No buffer before/after is needed: Phase 3's lag/rolling/
-- k-ring features read directly from int_reporting_triangle through an
-- as-of filter (ADR-003 §A1), never from dim_date — this table exists only
-- to define panel_cell_day's date axis, not as a history source for
-- features. Measured: 1,461 days inclusive (2020 leap + 3x365).
--
-- Columns are calendar/holiday facts only (day_of_week, month, day_of_year,
-- is_weekend, is_us_holiday — docs/00-problem-statement.md:88-89's allowed
-- time features). Fourier terms are explicitly NOT here — that is Phase 3
-- work (docs/01-plan.md:190, src/features/), computed there from `date` or
-- from these same deterministic columns, not stored in this dimension.
--
-- day_of_week uses DuckDB's isodow(): 1=Monday .. 7=Sunday (ISO 8601) —
-- unambiguous across systems, unlike dayofweek() (0=Sunday) which some
-- other SQL dialects disagree on.
--
-- is_us_holiday: hardcoded VALUES list below, not a new `holidays` package
-- dependency (proposed, not installed; see this
-- decision's plan/review round for the trade-off). Computed once, offline,
-- with Python stdlib (datetime + calendar): the 11 US federal holidays
-- (5 U.S.C. § 6103, Juneteenth included from 2021 onward) for each of
-- 2020-2023, using (a) the nth-weekday-of-month rule for floating holidays
-- (MLK Day = 3rd Monday of January, Washington's Birthday = 3rd Monday of
-- February, Memorial Day = last Monday of May, Labor Day = 1st Monday of
-- September, Columbus Day = 2nd Monday of October, Thanksgiving = 4th
-- Thursday of November), and (b) the federal observed-day rule for
-- fixed-date holidays (Saturday -> observed the preceding Friday, Sunday ->
-- observed the following Monday) — the day federal offices actually close,
-- which is the behaviorally relevant date for crime patterns, not
-- necessarily the nominal date. 43 dates total (11 x 4 years - 1, since
-- Juneteenth was not yet a federal holiday in 2020). Independently
-- re-derived from scratch during review (same algorithm, blind) and
-- confirmed to match exactly, including the 2021-12-31 (New Year's Day
-- 2022, observed) spillover into the prior calendar year.
--
-- REVISION TRIGGER: this list is NOT automatically correct beyond
-- 2020-2023. If the usable range cutoff (ADR-003) is ever revised forward,
-- this VALUES list must be manually extended with the same algorithm
-- before dim_date's range grows to cover the new dates — a wider date
-- range with a stale holiday list would silently mark real holidays as
-- is_us_holiday = false past 2023-12-31.

with calendar_days as (

    select unnest(generate_series(date '2020-01-01', date '2023-12-31', interval 1 day)) as date

),

us_holidays (holiday_date) as (
    values
        (date '2020-01-01'), (date '2020-01-20'), (date '2020-02-17'), (date '2020-05-25'),
        (date '2020-07-03'), (date '2020-09-07'), (date '2020-10-12'), (date '2020-11-11'),
        (date '2020-11-26'), (date '2020-12-25'),
        (date '2021-01-01'), (date '2021-01-18'), (date '2021-02-15'), (date '2021-05-31'),
        (date '2021-06-18'), (date '2021-07-05'), (date '2021-09-06'), (date '2021-10-11'),
        (date '2021-11-11'), (date '2021-11-25'), (date '2021-12-24'), (date '2021-12-31'),
        (date '2022-01-17'), (date '2022-02-21'), (date '2022-05-30'), (date '2022-06-20'),
        (date '2022-07-04'), (date '2022-09-05'), (date '2022-10-10'), (date '2022-11-11'),
        (date '2022-11-24'), (date '2022-12-26'),
        (date '2023-01-02'), (date '2023-01-16'), (date '2023-02-20'), (date '2023-05-29'),
        (date '2023-06-19'), (date '2023-07-04'), (date '2023-09-04'), (date '2023-10-09'),
        (date '2023-11-10'), (date '2023-11-23'), (date '2023-12-25')
)

select
    c.date,
    isodow(c.date) as day_of_week,
    month(c.date) as month,
    dayofyear(c.date) as day_of_year,
    isodow(c.date) in (6, 7) as is_weekend,
    h.holiday_date is not null as is_us_holiday
from calendar_days c
left join us_holidays h on c.date = h.holiday_date
