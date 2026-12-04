"""src/models/train/dataset.py's _allowed_feature_columns — docs/00-
problem-statement.md §4/§9 criterion 4 compliance, checked against a
synthetic features_cell_day schema that intentionally includes every
banned column named in §4 ("Απαγορευμένα") plus every column family that
build_feature_table (src/features/build.py) actually produces, so this
test breaks if a future features_cell_day column silently falls outside
the allow-list *or* a banned column silently starts passing it.
"""

from __future__ import annotations

from datetime import date

import duckdb

from src.models.train.dataset import _allowed_feature_columns
from tests._baseline_fixtures import make_conn

_BANNED_COLUMNS = (
    "area_name",
    "rpt_dist_no",
    "weapon_code",
    "premises_description",
    "victim_age",
    "victim_sex",
    "victim_descent",
    "mocodes",
    "status",
    "crime_code",
)

_ALLOWED_COLUMNS = (
    "lag_1_total",
    "lag_364_violent",
    "roll_mean_28_property",
    "roll_std_91_vehicle",
    "roll_nonzero_28_total",
    "kring1_lag_1_total",
    "kring2_roll_mean_7_violent",
    "fourier_weekly_sin_1",
    "fourier_annual_cos_3",
    "base_rate_total",
    "category_entropy",
)


def _conn_with_schema() -> duckdb.DuckDBPyConnection:
    conn = make_conn(date(2021, 1, 1), date(2021, 1, 2), [])
    all_cols = ("h3_cell", "date") + _ALLOWED_COLUMNS + _BANNED_COLUMNS
    col_defs = ", ".join(f'"{c}" DOUBLE' for c in all_cols)
    conn.execute(f"CREATE TABLE features_cell_day ({col_defs})")
    return conn


def test_allowed_feature_columns_excludes_every_banned_column():
    conn = _conn_with_schema()
    allowed = set(_allowed_feature_columns(conn))
    conn.close()

    for banned in _BANNED_COLUMNS:
        assert banned not in allowed, f"{banned} must not pass the feature-rule allow-list"


def test_allowed_feature_columns_includes_every_real_feature_family():
    conn = _conn_with_schema()
    allowed = set(_allowed_feature_columns(conn))
    conn.close()

    for expected in _ALLOWED_COLUMNS:
        assert expected in allowed, f"{expected} unexpectedly excluded from the allow-list"


def test_allowed_feature_columns_excludes_identifiers():
    conn = _conn_with_schema()
    allowed = set(_allowed_feature_columns(conn))
    conn.close()

    assert "h3_cell" not in allowed
    assert "date" not in allowed
