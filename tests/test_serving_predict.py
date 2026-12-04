"""src/serving/predict.py — Phase 7 acceptance criterion 2 (docs/01-plan.md
:293-296, ADR-003 §A4 part 2): "ρητό test που επιβεβαιώνει bit-for-bit
ταυτόσημο feature vector training vs serving για το ίδιο (cell, date)".

Compares the *production* training path (`dataset.build_train_matrix`)
against the *production* serving path (`dataset.build_predict_matrix`,
what `src.serving.predict.predict_for_date` calls) for the same
(h3_cell, date) — not one function against itself. Both are checked
against a shared reference query (`dataset._select_rows`, the one query
both public functions already select from) so the test still catches a
future asymmetric edit to either public function, even though today both
already read from the same underlying query by construction.
"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.models.train import dataset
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


def test_train_and_predict_paths_agree_bit_for_bit_on_shared_cell_date():
    """(h3_cell="cell_0", date=2021-01-09) is inside both the training
    window and the serving/predict window used below, and after the
    ADR-006 floor (2020-12-30) so build_train_matrix applies no clamp
    here — the two windows are identical.
    """
    features, panel = _features_and_panel()
    conn = make_conn(
        date(2021, 1, 1), date(2021, 1, 10), [], feature_rows=features, panel_rows=panel
    )
    window_start, window_end = date(2021, 1, 8), date(2021, 1, 9)
    target_cell, target_date = "cell_0", date(2021, 1, 9)

    reference = dataset._select_rows(conn, window_start, window_end, category=None)
    feature_cols = [c for c in reference.columns if c not in ("h3_cell", "date", "y")]
    reference_row = reference.loc[
        (reference["h3_cell"] == target_cell) & (reference["date"].dt.date == target_date),
        feature_cols,
    ].reset_index(drop=True)

    train_X, _ = dataset.build_train_matrix(conn, window_start, window_end, category=None)
    train_idx = reference.index[
        (reference["h3_cell"] == target_cell) & (reference["date"].dt.date == target_date)
    ][0]
    train_row = train_X.loc[[train_idx], feature_cols].reset_index(drop=True)

    predict_ids, predict_X = dataset.build_predict_matrix(
        conn, window_start, window_end, category=None
    )
    conn.close()
    predict_idx = predict_ids.index[
        (predict_ids["h3_cell"] == target_cell) & (predict_ids["date"].dt.date == target_date)
    ][0]
    predict_row = predict_X.loc[[predict_idx], feature_cols].reset_index(drop=True)

    # Column-set equality first: filtering both sides to `feature_cols`
    # (derived from the shared reference) would silently hide a future
    # asymmetric column-set drift between the two functions if skipped.
    assert set(train_row.columns) == set(predict_row.columns) == set(reference_row.columns)
    assert train_row.equals(reference_row)
    assert predict_row.equals(reference_row)
    assert train_row.equals(predict_row)
