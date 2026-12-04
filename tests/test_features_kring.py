"""kring.py's join+groupby moved from pandas to DuckDB SQL in round 17
after profiling showed the old pandas
`ring_df.merge(base_df, on="h3_cell")` OOM'd for a single category alone,
independent of any cross-category accumulation. Two things need direct
verification, not just a claim:

1. Equivalence: the new SQL-based `build_kring_features` produces the same
   values as the old pandas implementation on the same input. The old
   implementation is reproduced here (`_pandas_reference_impl`) purely as a
   frozen comparison baseline for this one test — it is not live code
   anywhere else in the codebase.
2. Hollow-ring invariant: exactly 6*k neighbors per center (round 16
   finding) — enforced inside build_kring_features itself now (raises
   ValueError), asserted here too so a regression fails a test, not just a
   runtime check nobody exercises.
"""

from __future__ import annotations

import duckdb
import h3
import pandas as pd
import pytest

from src.features.kring import build_kring_features


def _pandas_reference_impl(base_df: pd.DataFrame, centers, k: int) -> pd.DataFrame:
    """Frozen copy of kring.py's pre-round-17 pandas implementation — the
    equivalence baseline, not production code."""
    feature_cols = [c for c in base_df.columns if c not in ("t", "h3_cell")]
    ring_pairs = [(center, neighbor) for center in centers for neighbor in h3.grid_ring(center, k)]
    ring_df = pd.DataFrame(ring_pairs, columns=["center_cell", "h3_cell"])
    merged = ring_df.merge(base_df, on="h3_cell", how="inner")
    grouped = merged.groupby(["center_cell", "t"], as_index=False)[feature_cols].sum()
    return grouped.rename(
        columns={"center_cell": "h3_cell", **{c: f"kring{k}_{c}" for c in feature_cols}}
    )


def _make_base_df() -> tuple[pd.DataFrame, list[str]]:
    """A handful of real H3 res-8 cells (one center plus its actual k=1/k=2
    neighbors, via h3.grid_disk) with synthetic feature values across a few
    dates — enough to exercise a non-trivial ring join without needing the
    real warehouse."""
    center = "88283082a3fffff"  # arbitrary real res-8 cell
    neighborhood = sorted(h3.grid_disk(center, 2))  # center + ring1 + ring2, 19 cells
    dates = pd.to_datetime(["2023-01-01", "2023-01-02", "2023-01-03"])

    rows = []
    for i, cell in enumerate(neighborhood):
        for j, t in enumerate(dates):
            rows.append(
                {
                    "t": t,
                    "h3_cell": cell,
                    "lag_1": float(i + j),
                    "roll_mean_7": float(i * 2 + j),
                }
            )
    base_df = pd.DataFrame(rows)
    return base_df, neighborhood


@pytest.fixture
def conn():
    connection = duckdb.connect(":memory:")
    yield connection
    connection.close()


@pytest.mark.parametrize("k", [1, 2])
def test_sql_kring_matches_pandas_reference(conn, k: int) -> None:
    base_df, centers = _make_base_df()

    expected = _pandas_reference_impl(base_df, centers, k)
    actual = build_kring_features(conn, base_df, centers, k)

    expected = expected.sort_values(["h3_cell", "t"]).reset_index(drop=True)
    actual = actual.sort_values(["h3_cell", "t"]).reset_index(drop=True)

    pd.testing.assert_frame_equal(expected, actual, check_dtype=False, check_like=True)


@pytest.mark.parametrize("k", [1, 2])
def test_hollow_ring_exact_count(conn, k: int) -> None:
    base_df, centers = _make_base_df()
    result = build_kring_features(conn, base_df, centers, k)

    # The 6*k-neighbors invariant itself is enforced inside
    # build_kring_features (raises ValueError otherwise) and covered
    # directly by test_hollow_ring_violation_raises below. This test only
    # checks the un-broken path still produces output for a fixture with
    # real neighbor activity — a regression that broke the ring silently
    # (e.g. always zero rows) would fail here too, but this is not itself
    # a check of the 6*k count.
    assert not result.empty


def test_hollow_ring_violation_raises(conn) -> None:
    base_df, centers = _make_base_df()

    class _BadRing:
        """Monkeypatch target: returns one extra neighbor for one center,
        simulating a regression to a non-hollow ring."""

    import src.features.kring as kring_module

    real_grid_ring = h3.grid_ring

    def _broken_grid_ring(cell, k):
        neighbors = list(real_grid_ring(cell, k))
        if cell == centers[0]:
            neighbors.append(centers[1])  # inject a duplicate/extra neighbor
        return neighbors

    kring_module.h3.grid_ring = _broken_grid_ring
    try:
        with pytest.raises(ValueError, match="hollow-ring invariant violated"):
            build_kring_features(conn, base_df, centers, 1)
    finally:
        kring_module.h3.grid_ring = real_grid_ring
