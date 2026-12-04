"""Property test (docs/01-plan.md Phase 3 acceptance, "as-of <= naive"):
for a historical day with real reporting lag, the as-of value of a
lag/rolling feature (date_rptd <= t) must be <= the naive value (full
knowledge, no date_rptd restriction) — as-of can only ever know a subset
of what naive knows.

Applies to every lag/rolling column except roll_std_* (see the inline
comment below the fixture setup for the mathematical counterexample —
standard deviation is not monotonic in "more known daily counts" the way
sum/mean/max/nonzero-count are).

Synthetic in-memory DuckDB fixture, same convention as
test_features_asof_leakage.py.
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
_DATE_RANGE_DAYS = 500
_SEED = 7


def _make_triangle(rng: random.Random) -> pd.DataFrame:
    """Same shape as test_features_asof_leakage.py's fixture — random
    incidents with a random non-negative reporting delay, guaranteed to
    include rows still unreported as of _CUTOFF (delay large enough to
    land after it for at least some rows)."""
    rows = []
    start = _CUTOFF - timedelta(days=_DATE_RANGE_DAYS)
    end = _CUTOFF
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
    conn.execute(
        f"CREATE TABLE dim_date AS SELECT unnest(generate_series("
        f"DATE '{start}', DATE '{_CUTOFF}', INTERVAL 1 DAY)) AS date"
    )
    return conn


def _features_at_cutoff(conn: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    lag_df = build_lag_features(conn)
    rolling_df = build_rolling_features(conn)
    merged = lag_df.merge(rolling_df, on=["t", "h3_cell"], how="outer")
    merged = merged[merged["t"] == pd.Timestamp(_CUTOFF)].sort_values("h3_cell")
    return merged.reset_index(drop=True)


@pytest.mark.parametrize("trial", range(3))
def test_asof_value_never_exceeds_naive_value(trial: int) -> None:
    rng = random.Random(_SEED + trial)
    triangle = _make_triangle(rng)

    still_unreported = triangle["date_rptd"] > _CUTOFF
    assert still_unreported.sum() > 0, "fixture must have real reporting lag past cutoff"

    conn_asof = _load_conn(triangle)
    asof = _features_at_cutoff(conn_asof)
    conn_asof.close()

    # Naive = full knowledge: every incident treated as reported on its own
    # date_occ, i.e. always <= t for any t >= date_occ. Achieved by setting
    # date_rptd = date_occ, not by removing the as-of filter in the
    # production code path — this exercises the same build_lag_features/
    # build_rolling_features functions under test, just against a fixture
    # with no reporting delay at all.
    naive_triangle = triangle.copy()
    naive_triangle["date_rptd"] = naive_triangle["date_occ"]
    conn_naive = _load_conn(naive_triangle)
    naive = _features_at_cutoff(conn_naive)
    conn_naive.close()

    # roll_std_* is deliberately excluded (round 16 code review, confirmed
    # mathematically): the "as-of <= naive" inequality holds pointwise for
    # every other feature here (mean/max/nonzero-count/lag are monotonic
    # in the underlying daily counts — as-of daily counts are always <=
    # naive daily counts, so sum/mean/max/count inherit the inequality),
    # but NOT for std. Counterexample: naive daily counts [5, 5, 5, 5] give
    # std=0, while as-of daily counts [5, 5, 5, 0] (one day not yet
    # reported) give std>0 — i.e. asof_std > naive_std, the reverse of
    # what this test checks. This is a real property of the standard
    # deviation, not a bug in rolling.py: asserting <= on roll_std_* here
    # would either go flaky under a different fixture/seed, or silently
    # mask a real bug behind an inequality that only happens to hold for
    # the current random fixture.
    feature_cols = [
        c for c in asof.columns if c not in ("t", "h3_cell") and not c.startswith("roll_std_")
    ]
    # NaN means "no as-of-known rows at all" (build.py's own zero-fill
    # convention downstream) — not a violation of the inequality, so it is
    # filled to 0 here rather than left to make every comparison False.
    merged = (
        asof[["h3_cell"] + feature_cols]
        .fillna(0.0)
        .merge(
            naive[["h3_cell"] + feature_cols].fillna(0.0),
            on="h3_cell",
            suffixes=("_asof", "_naive"),
        )
    )
    for col in feature_cols:
        assert (merged[f"{col}_asof"] <= merged[f"{col}_naive"] + 1e-9).all(), col
