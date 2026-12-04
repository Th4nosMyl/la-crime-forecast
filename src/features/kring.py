"""H3 k-ring spatial neighbor features (docs/00-problem-statement.md §4:
"Τα ίδια lags/rollings αθροισμένα σε k-ring 1 (6 γείτονες) και k-ring 2").

Hollow ring, not cumulative disk (Phase 3 planning review round 16,
conf/features.yml's kring_k_values comment). Verified against the pinned
h3==4.5.0 package: `h3.grid_ring(cell, 1)` returns exactly 6 cells,
`h3.grid_ring(cell, 2)` returns exactly 12 cells at grid distance exactly
2 — never the 6 grid-distance-1 cells too. `h3.grid_disk(cell, k)` (the
cumulative alternative, rejected) returns the union of the center cell and
every ring up to k, which would make a kring_2 feature double-count the
same 6 neighbors already summed into kring_1 — two features carrying
overlapping information instead of two distinct distance bands.

as-of ordering (ADR-003 §A1, explicit for k-ring): the as-of filter is
already baked into `base_df` before this function ever runs — `base_df` is
the output of lags.build_lag_features/rolling.build_rolling_features,
already as-of-restricted per (t, h3_cell). This module only sums an
already-as-of-correct value across neighbor cells; it never touches
`date_rptd` itself. Reversing the order (summing raw neighbor counts first,
filtering as-of after) is exactly the wrong order ADR-003 §A1 warns
against — not applicable here because there is no raw sum happening in
this module at all, only a join+groupby over pre-filtered values.

Engine (round 17, "kring OOM" finding): the join+groupby
below used to run in pandas (`ring_df.merge(base_df, on="h3_cell")`) — for
a single category, that expands ~17,856 (center, neighbor) pairs (k=2, 1,488
centers x 12 neighbors) against base_df's ~2.17M (t, h3_cell) rows into tens
of millions of intermediate rows, entirely outside DuckDB's memory_limit
pragma (src/common/io.py) since pandas manages its own heap. Isolated
profiling reproduced an OOM at k=2 for one category alone (peak ~4.1GB then
kill), independent of any cross-category accumulation. Moving the same
join+groupby into DuckDB (spillable, same memory_limit pragma as everything
else) fixes this without changing what is computed — verified empirically
against the old pandas implementation on a synthetic fixture before this
rewrite replaced it (tests/test_features_kring.py).

Hollow-ring sanity (round 16 finding, re-verified here): every center must
have exactly 6*k neighbors in `ring_pairs` — a silent regression to
cumulative h3.grid_disk (which would give k=2 a variable, larger count
including k=1's 6 cells) is asserted against, not just documented.
"""

from __future__ import annotations

from collections.abc import Iterable

import duckdb
import h3
import pandas as pd


def build_kring_features(
    conn: duckdb.DuckDBPyConnection, base_df: pd.DataFrame, centers: Iterable[str], k: int
) -> pd.DataFrame:
    """Sums an already as-of-filtered feature set (base_df) over each
    center cell's k-ring neighbors — join+groupby executed in DuckDB, not
    pandas (see module docstring, round 17 OOM finding).

    Args:
        conn: an already-open DuckDB connection (src/common/io.py) — this
            function never opens its own. Used here only as a compute
            engine for the ring join; no table it creates or reads is part
            of the permanent schema (TEMP tables, dropped before return).
        base_df: output of build_lag_features/build_rolling_features —
            must have columns "t", "h3_cell", and one or more feature
            columns. Assumed already as-of-correct; this function performs
            no as-of filtering of its own.
        centers: the cells to compute a k-ring feature for (typically every
            grid cell, dim_h3_cell.h3_index) — neighbors are looked up via
            h3.grid_ring regardless of whether the neighbor itself is a
            grid cell, so near-repeat signal from a below-threshold
            neighbor is not silently dropped.
        k: H3 grid distance (conf/features.yml's kring_k_values, e.g. 1 or
            2). Hollow ring — see module docstring.

    Returns columns: t, h3_cell (= center cell), kring{k}_<feature> for
    every feature column in base_df. A (center, t) with no neighbor
    activity at all produces no row here — coalesced to 0 downstream in
    build.py, same convention as panel_cell_day's zero-fill.
    """
    feature_cols = [c for c in base_df.columns if c not in ("t", "h3_cell")]

    ring_pairs = [(center, neighbor) for center in centers for neighbor in h3.grid_ring(center, k)]
    ring_df = pd.DataFrame(ring_pairs, columns=["center_cell", "neighbor_cell"])

    conn.register("kring_ring_pairs_v", ring_df)
    conn.execute(
        "CREATE OR REPLACE TEMP TABLE _kring_ring_pairs AS SELECT * FROM kring_ring_pairs_v"
    )
    conn.unregister("kring_ring_pairs_v")

    # Hollow-ring sanity (module docstring): exactly 6*k neighbors per
    # center, every time, not just at h3.grid_ring call sites.
    bad_centers = conn.execute(
        "SELECT center_cell, COUNT(*) AS n FROM _kring_ring_pairs "
        "GROUP BY center_cell HAVING COUNT(*) != ?",
        [6 * k],
    ).fetchall()
    if bad_centers:
        raise ValueError(
            f"hollow-ring invariant violated for k={k}: expected exactly {6 * k} neighbors "
            f"per center, got other counts for {len(bad_centers)} center(s), e.g. {bad_centers[0]}"
        )

    conn.register("kring_base_v", base_df)
    conn.execute("CREATE OR REPLACE TEMP TABLE _kring_base AS SELECT * FROM kring_base_v")
    conn.unregister("kring_base_v")

    sum_selects = ",\n        ".join(f"SUM(b.{c}) AS kring{k}_{c}" for c in feature_cols)
    query = f"""
        SELECT rp.center_cell AS h3_cell, b.t,
        {sum_selects}
        FROM _kring_ring_pairs rp
        JOIN _kring_base b ON rp.neighbor_cell = b.h3_cell
        GROUP BY rp.center_cell, b.t
    """
    result = conn.execute(query).fetchdf()
    conn.execute("DROP TABLE _kring_ring_pairs")
    conn.execute("DROP TABLE _kring_base")
    return result
