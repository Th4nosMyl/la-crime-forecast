"""src/models/evaluate/backtest.py — fold generation and the
evaluate_predictions merge/metrics glue. Synthetic in-memory DuckDB
fixture (tests/ convention, Phase 0/1: no real data, no network).
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd
import pytest

from src.models.evaluate.backtest import Fold, evaluate_predictions, generate_folds


def test_generate_folds_twelve_monthly_expanding():
    folds = generate_folds(date(2020, 1, 1), 2023)
    assert len(folds) == 12
    assert [f.fold_id for f in folds] == list(range(1, 13))
    # every fold shares the same (configured) train_start.
    assert all(f.train_start == date(2020, 1, 1) for f in folds)
    # fold 1: train through end of 2022, eval January 2023.
    assert folds[0].train_end == date(2022, 12, 31)
    assert folds[0].eval_start == date(2023, 1, 1)
    assert folds[0].eval_end == date(2023, 1, 31)
    # fold 12: train through end of November 2023, eval December 2023.
    assert folds[11].train_end == date(2023, 11, 30)
    assert folds[11].eval_start == date(2023, 12, 1)
    assert folds[11].eval_end == date(2023, 12, 31)


def test_generate_folds_train_end_grows_expanding_not_sliding():
    folds = generate_folds(date(2020, 1, 1), 2023)
    train_ends = [f.train_end for f in folds]
    assert train_ends == sorted(train_ends)
    assert len(set(train_ends)) == 12
    # train_start never changes -> the window expands, it does not slide.
    assert len({f.train_start for f in folds}) == 1


def test_generate_folds_month_range_spans_multiple_years():
    """ADR-007's Optuna inner-CV path: 2021-01..2022-12, 24 folds, same
    expanding-window mechanism as the backtest_year path above."""
    folds = generate_folds(date(2020, 1, 1), month_range=(2021, 1, 2022, 12))
    assert len(folds) == 24
    assert [f.fold_id for f in folds] == list(range(1, 25))
    assert folds[0].eval_start == date(2021, 1, 1)
    assert folds[0].eval_end == date(2021, 1, 31)
    assert folds[0].train_end == date(2020, 12, 31)
    # fold 12 -> 13 crosses the 2021/2022 year boundary.
    assert folds[11].eval_start == date(2021, 12, 1)
    assert folds[11].eval_end == date(2021, 12, 31)
    assert folds[12].eval_start == date(2022, 1, 1)
    assert folds[12].train_end == date(2021, 12, 31)
    # last fold: December 2022.
    assert folds[23].eval_start == date(2022, 12, 1)
    assert folds[23].eval_end == date(2022, 12, 31)
    # train_start is still the configured (pre-ADR-006) value, unchanged.
    assert all(f.train_start == date(2020, 1, 1) for f in folds)


def test_generate_folds_month_range_single_month():
    folds = generate_folds(date(2020, 1, 1), month_range=(2021, 6, 2021, 6))
    assert len(folds) == 1
    assert folds[0].fold_id == 1
    assert folds[0].eval_start == date(2021, 6, 1)
    assert folds[0].eval_end == date(2021, 6, 30)
    assert folds[0].train_end == date(2021, 5, 31)


def test_generate_folds_requires_exactly_one_of_backtest_year_or_month_range():
    with pytest.raises(ValueError):
        generate_folds(date(2020, 1, 1))
    with pytest.raises(ValueError):
        generate_folds(date(2020, 1, 1), backtest_year=2023, month_range=(2021, 1, 2022, 12))


def _make_conn(panel: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    conn.register("panel_v", panel)
    conn.execute(
        "CREATE TABLE panel_cell_day AS SELECT "
        "h3_cell::VARCHAR AS h3_cell, date::DATE AS date, "
        "y_violent::BIGINT AS y_violent, y_property::BIGINT AS y_property, "
        "y_vehicle::BIGINT AS y_vehicle, y_total::BIGINT AS y_total FROM panel_v"
    )
    conn.unregister("panel_v")
    return conn


def test_evaluate_predictions_computes_metrics_against_panel():
    panel = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1"],
            "date": [date(2023, 1, 1), date(2023, 1, 1)],
            "y_violent": [2, 0],
            "y_property": [0, 0],
            "y_vehicle": [0, 0],
            "y_total": [2, 0],
        }
    )
    conn = _make_conn(panel)
    pred_df = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1"],
            # matches the datetime64 dtype fetchdf() returns for `actual`
            # below — every real predict_* function builds `date` the
            # same way, via a DuckDB query, never a raw python date.
            "date": pd.to_datetime([date(2023, 1, 1), date(2023, 1, 1)]),
            "pred": [2.0, 0.0],
        }
    )
    result = evaluate_predictions(
        conn,
        pred_df,
        category="violent",
        eval_start=date(2023, 1, 1),
        eval_end=date(2023, 1, 1),
        k_percents=[50],
        calibration_deciles=10,
    )
    assert result["n_rows"] == 2
    assert result["mean_poisson_deviance"] == pytest.approx(0.0, abs=1e-6)
    assert result["mae"] == pytest.approx(0.0)
    assert result["hit_rate_at_k"]["50"] == pytest.approx(1.0)
    conn.close()


def test_evaluate_predictions_raises_on_missing_prediction():
    panel = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1"],
            "date": [date(2023, 1, 1), date(2023, 1, 1)],
            "y_violent": [2, 0],
            "y_property": [0, 0],
            "y_vehicle": [0, 0],
            "y_total": [2, 0],
        }
    )
    conn = _make_conn(panel)
    # cell_1 missing from predictions entirely.
    pred_df = pd.DataFrame(
        {"h3_cell": ["cell_0"], "date": pd.to_datetime([date(2023, 1, 1)]), "pred": [2.0]}
    )
    with pytest.raises(ValueError, match="no prediction"):
        evaluate_predictions(
            conn,
            pred_df,
            category="violent",
            eval_start=date(2023, 1, 1),
            eval_end=date(2023, 1, 1),
            k_percents=[50],
            calibration_deciles=10,
        )
    conn.close()


def test_fold_is_a_frozen_dataclass():
    f = Fold(1, date(2020, 1, 1), date(2022, 12, 31), date(2023, 1, 1), date(2023, 1, 31))
    with pytest.raises(AttributeError):
        f.fold_id = 2  # type: ignore[misc]
