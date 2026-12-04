"""Property test (docs/01-plan.md Phase 3 acceptance, "leakage / shuffled
future"): for every feature column produced by lags.py/rolling.py, the
value at a fixed cutoff `t` must not depend on any row of
`int_reporting_triangle` with `date_rptd > t`. Verified by shuffling only
those future-reported rows' `n` values and asserting the feature value at
`t` is unchanged — if any feature leaked future information, the shuffle
would perturb it.

Synthetic in-memory DuckDB fixture, not the real warehouse (tests/
convention established in Phase 0/1: no real data, no network).
"""

from __future__ import annotations

import random
from datetime import date, timedelta

import duckdb
import pandas as pd
import pytest

from src.features.lags import build_lag_features
from src.features.rolling import build_rolling_features

_CUTOFF = date(2023, 6, 1)
_N_CELLS = 4
_DATE_RANGE_DAYS = 500  # covers the largest lag offset (364) before cutoff
_SEED = 42


def _make_triangle(rng: random.Random) -> pd.DataFrame:
    """Random (h3_cell, date_occ, date_rptd, category, n) rows: date_occ
    anywhere in [_CUTOFF - _DATE_RANGE_DAYS, _CUTOFF + 60], date_rptd a
    random non-negative delay after date_occ (some landing before, some
    strictly after, _CUTOFF)."""
    rows = []
    start = _CUTOFF - timedelta(days=_DATE_RANGE_DAYS)
    end = _CUTOFF + timedelta(days=60)
    n_days = (end - start).days
    for cell_idx in range(_N_CELLS):
        for _ in range(300):
            date_occ = start + timedelta(days=rng.randint(0, n_days))
            delay = rng.randint(0, 120)
            date_rptd = date_occ + timedelta(days=delay)
            category = rng.choice(["violent", "property", "vehicle"])
            n = rng.randint(1, 5)
            rows.append((f"cell_{cell_idx}", date_occ, date_rptd, category, n))
    return pd.DataFrame(rows, columns=["h3_cell", "date_occ", "date_rptd", "category", "n"])


def _load_conn(triangle: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.register("triangle_view", triangle)
    conn.execute("CREATE TABLE int_reporting_triangle AS SELECT * FROM triangle_view")
    conn.unregister("triangle_view")
    start = _CUTOFF - timedelta(days=_DATE_RANGE_DAYS)
    end = _CUTOFF + timedelta(days=60)
    conn.execute(
        f"CREATE TABLE dim_date AS SELECT unnest(generate_series("
        f"DATE '{start}', DATE '{end}', INTERVAL 1 DAY)) AS date"
    )
    return conn


def _feature_row_at_cutoff(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    lag_df = build_lag_features(conn)
    rolling_df = build_rolling_features(conn)
    merged = lag_df.merge(rolling_df, on=["t", "h3_cell"], how="outer")
    merged = merged[merged["t"] == pd.Timestamp(_CUTOFF)].sort_values("h3_cell")
    return merged.reset_index(drop=True)


@pytest.mark.parametrize("trial", range(3))
def test_shuffled_future_does_not_change_asof_value(trial: int) -> None:
    rng = random.Random(_SEED + trial)
    triangle = _make_triangle(rng)

    conn_before = _load_conn(triangle)
    before = _feature_row_at_cutoff(conn_before)
    conn_before.close()

    is_future = triangle["date_rptd"] > _CUTOFF
    assert is_future.sum() > 0, "fixture must contain future-reported rows to be a real test"

    shuffled = triangle.copy()
    future_n = shuffled.loc[is_future, "n"].tolist()
    rng.shuffle(future_n)
    shuffled.loc[is_future, "n"] = future_n

    conn_after = _load_conn(shuffled)
    after = _feature_row_at_cutoff(conn_after)
    conn_after.close()

    feature_cols = [c for c in before.columns if c not in ("t", "h3_cell")]
    pd.testing.assert_frame_equal(
        before[["h3_cell"] + feature_cols], after[["h3_cell"] + feature_cols]
    )
