-- Marts: the spatial grid — dim_h3_cell (docs/01-plan.md, Phase 2 marts:
-- h3_index, centroid, dist_to_downtown). First marts-layer model; two roles
-- beyond its own columns: (a) it DEFINES which H3 cells exist at all, and
-- (b) it is one side of the cross join (with dim_date) that produces the
-- panel's explicit zeros (docs/00-problem-statement.md §2) — the reporting
-- triangle deliberately carries none (ADR-003 §A1 revision 2026-07-26,
-- "silent zero" note).
--
-- Grid membership rule (docs/00-problem-statement.md §2, lines 42-49 —
-- already decided, not re-decided here): a cell is in the grid iff it has
-- >= 5 in-scope (non-excluded) incidents in the train window. Source is
-- int_reporting_triangle, which is already excluded-free by construction
-- (INNER JOIN against int_crime_taxonomy, category != 'excluded') — so the
-- spec's "counted only after int_crime_taxonomy filtering, not before" is
-- satisfied structurally, no extra join needed here.
--
-- as-of strictness: both date_occ AND date_rptd are constrained to the
-- train window (2020-01-01..2022-12-31, docs/00-problem-statement.md:139),
-- not just date_occ. Same two literal dates as conf/features.yml's
-- static_train_window_start/end (src/features/static_cell.py) — two
-- independent encodings of the same ADR-003 §A5 boundary, no shared
-- mechanism between this dbt model and that Python config (Phase 3
-- planning review round 16). If the train window is ever revised, both
-- must be updated together. Rationale: this grid is itself a train-window-only
-- static artifact (same status as the long-run base rate / entropy
-- features it sits next to in docs/00-problem-statement.md §4) — an
-- incident that occurred within the train window but was only reported
-- after it ended was not actually knowable by the end of that window,
-- matching the as-of discipline ADR-003 §A1 requires of every Phase 3
-- feature. Measured: 1,488 cells strict vs 1,489 with date_occ-only — a
-- 1-cell difference here, but the same principle governs every lag/rolling
-- feature built on this table later, so it is applied consistently now
-- rather than loosened for convenience.
--
-- The bbox (ADR-004) polyfill was considered and rejected: polyfilling the
-- whole bbox at resolution 8 yields 6,973 cells, 95.55% daily zeros in the
-- resulting panel — reproducing almost exactly the "res-9 rejected: ~12,500
-- cells, 98%+ zeros" argument ADR-001 already made against a finer
-- resolution, at 4.4x this grid's actual cell count. The >=5-incident train
-- window rule is the one docs/00-problem-statement.md already specifies;
-- this model applies it, it does not introduce a new one.
--
-- centroid + dist_to_downtown: see the h3_cell_to_latlng macro
-- (warehouse/macros/h3_cell_to_latlng.sql) for the centroid UDF, and
-- docs/decisions/ADR-005-downtown-anchor.md for the downtown anchor
-- (LA City Hall, 34.0522/-118.2437) and why it is an exogenous constant,
-- not a data-derived one (the "train window only" note on
-- docs/00-problem-statement.md:102 applies to its data-derived siblings —
-- long-run base rate, entropy — not to this one; see that ADR).
-- Haversine distance, km, Earth radius 6371.0088 km (IUGG mean radius,
-- same convention as reference/'s v1 usage of this constant).

with grid as (

    select h3_cell
    from {{ ref('int_reporting_triangle') }}
    where date_occ between '2020-01-01' and '2022-12-31'
      and date_rptd <= '2022-12-31'
    group by h3_cell
    having sum(n) >= 5

),

with_centroid as (

    select
        h3_cell as h3_index,
        ({{ h3_cell_to_latlng('h3_cell') }}).lat as centroid_lat,
        ({{ h3_cell_to_latlng('h3_cell') }}).lon as centroid_lon
    from grid

)

select
    h3_index,
    centroid_lat,
    centroid_lon,
    2 * 6371.0088 * asin(sqrt(
        pow(sin(radians(34.0522 - centroid_lat) / 2), 2)
        + cos(radians(centroid_lat)) * cos(radians(34.0522))
          * pow(sin(radians(-118.2437 - centroid_lon) / 2), 2)
    )) as dist_to_downtown_km
from with_centroid
