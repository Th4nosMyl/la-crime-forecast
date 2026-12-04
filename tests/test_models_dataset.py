"""src/models/train/dataset.py"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.models.train.dataset import build_predict_matrix, build_train_matrix
from tests._baseline_fixtures import make_conn


def _features_and_panel():
    features = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1", "cell_0", "cell_1"],
            "date": [
                date(2021, 1, 8),
                date(2021, 1, 8),
                date(2021, 1, 9),
                date(2021, 1, 9),
            ],
            "lag_1_total": [1.0, 2.0, 3.0, 4.0],
            "roll_mean_28_total": [1.5, 2.5, 3.5, 4.5],
            "kring1_lag_1_total": [0.5, 0.6, 0.7, 0.8],
            "fourier_weekly_sin_1": [0.1, 0.1, 0.2, 0.2],
            "base_rate_total": [0.01, 0.02, 0.01, 0.02],
            "category_entropy": [0.9, 0.8, 0.9, 0.8],
            # Not on the allow-list — must never reach X (docs/00-problem-
            # statement.md §4, "area_name" is a banned admin-id proxy,
            # ADR-003 §B3). Included here specifically to prove the
            # allow-list excludes it, not because features_cell_day would
            # ever really carry this column.
            "area_name": ["Central", "Central", "Central", "Central"],
        }
    )
    panel = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1", "cell_0", "cell_1"],
            "date": [
                date(2021, 1, 8),
                date(2021, 1, 8),
                date(2021, 1, 9),
                date(2021, 1, 9),
            ],
            "y_violent": [1, 0, 2, 1],
            "y_property": [0, 1, 0, 0],
            "y_vehicle": [0, 0, 1, 0],
            "y_total": [1, 1, 3, 1],
        }
    )
    return features, panel


def test_build_train_matrix_keeps_only_allowed_feature_columns_plus_calendar():
    features, panel = _features_and_panel()
    conn = make_conn(
        date(2021, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    X, y = build_train_matrix(conn, date(2021, 1, 8), date(2021, 1, 9), category=None)
    conn.close()

    assert "area_name" not in X.columns
    assert "h3_cell" not in X.columns
    assert "date" not in X.columns
    for expected in (
        "lag_1_total",
        "roll_mean_28_total",
        "kring1_lag_1_total",
        "fourier_weekly_sin_1",
        "base_rate_total",
        "category_entropy",
        "day_of_week",
        "month",
        "is_weekend",
        "is_us_holiday",
    ):
        assert expected in X.columns
    # ORDER BY h3_cell, date (dataset.py): cell_0/01-08, cell_0/01-09,
    # cell_1/01-08, cell_1/01-09 — not raw fixture insertion order.
    assert list(y) == [1, 3, 1, 1]


def test_build_train_matrix_feature_columns_are_float32_not_float64():
    """Memory-safety regression (2026-08-04 OOM incident, model_backtest
    .py's docstring): feature columns must be float32, not the
    features_cell_day source's native float64 — halves DuckDB's own
    JOIN/SORT buffer footprint plus the final pandas object, not just a
    cosmetic dtype choice. Calendar columns are untouched (small, not the
    memory driver).
    """
    features, panel = _features_and_panel()
    conn = make_conn(
        date(2021, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    X, _ = build_train_matrix(conn, date(2021, 1, 8), date(2021, 1, 9), category=None)
    conn.close()

    for feature_col in (
        "lag_1_total",
        "roll_mean_28_total",
        "kring1_lag_1_total",
        "base_rate_total",
    ):
        assert X[feature_col].dtype == "float32", f"{feature_col} should be float32"


def test_build_train_matrix_category_selects_matching_target_column():
    features, panel = _features_and_panel()
    conn = make_conn(
        date(2021, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    _, y = build_train_matrix(conn, date(2021, 1, 8), date(2021, 1, 9), category="violent")
    conn.close()

    # Same ORDER BY h3_cell, date as the test above.
    assert list(y) == [1, 2, 0, 1]


def test_build_train_matrix_applies_adr006_cold_start_floor():
    """train_start before the ADR-006 floor (2020-12-30) must be clamped —
    a row dated before the floor must never appear in X/y even though it
    exists in features_cell_day/panel_cell_day, same
    effective_train_start() anchor Phase 4's B0/B1/B2/B4 already use.
    """
    features = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_0"],
            "date": [date(2020, 6, 1), date(2021, 1, 8)],
            "lag_1_total": [9.0, 1.0],
            "roll_mean_28_total": [9.0, 1.5],
            "base_rate_total": [0.01, 0.01],
            "category_entropy": [0.5, 0.5],
        }
    )
    panel = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_0"],
            "date": [date(2020, 6, 1), date(2021, 1, 8)],
            "y_violent": [99, 1],
            "y_property": [0, 0],
            "y_vehicle": [0, 0],
            "y_total": [99, 1],
        }
    )
    conn = make_conn(
        date(2020, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    X, y = build_train_matrix(conn, date(2020, 1, 1), date(2021, 1, 8), category=None)
    conn.close()

    assert len(X) == 1
    assert list(y) == [1]


def test_build_predict_matrix_keeps_ids_drops_target_no_cold_start_clamp():
    features, panel = _features_and_panel()
    conn = make_conn(
        date(2021, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    ids, X = build_predict_matrix(conn, date(2021, 1, 8), date(2021, 1, 9), category=None)
    conn.close()

    assert list(ids.columns) == ["h3_cell", "date"]
    assert "y" not in X.columns
    assert "h3_cell" not in X.columns
    assert "date" not in X.columns
    assert "area_name" not in X.columns
    assert len(ids) == len(X) == 4
    # Same ORDER BY h3_cell, date as build_train_matrix. DuckDB returns
    # `date` as a pandas Timestamp via fetchdf(), not a python date, so
    # compare via .dt.date rather than raw equality.
    assert list(ids["h3_cell"]) == ["cell_0", "cell_0", "cell_1", "cell_1"]
    assert list(ids["date"].dt.date) == [date(2021, 1, 8), date(2021, 1, 9)] * 2


def test_build_predict_matrix_does_not_apply_adr006_cold_start_floor():
    """Unlike build_train_matrix, a prediction window before the ADR-006
    floor (2020-12-30) must NOT be clamped — the floor only bounds
    training windows; model_backtest.py's eval windows are always in the
    2023 backtest anyway, but the function itself must not silently
    reinterpret a caller-given start date.
    """
    features = pd.DataFrame(
        {
            "h3_cell": ["cell_0"],
            "date": [date(2020, 6, 1)],
            "lag_1_total": [9.0],
            "roll_mean_28_total": [9.0],
            "base_rate_total": [0.01],
            "category_entropy": [0.5],
        }
    )
    panel = pd.DataFrame(
        {
            "h3_cell": ["cell_0"],
            "date": [date(2020, 6, 1)],
            "y_violent": [99],
            "y_property": [0],
            "y_vehicle": [0],
            "y_total": [99],
        }
    )
    conn = make_conn(
        date(2020, 1, 1), date(2020, 6, 2), [], feature_rows=features, panel_rows=panel
    )
    ids, X = build_predict_matrix(conn, date(2020, 6, 1), date(2020, 6, 1), category=None)
    conn.close()

    assert len(ids) == 1
    assert ids["date"].dt.date.iloc[0] == date(2020, 6, 1)
