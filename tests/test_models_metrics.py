"""src/models/evaluate/metrics.py — docs/01-plan.md Phase 4 acceptance:
"PAI/PEI hand-computed fixture" among the required tests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.models.evaluate.metrics import (
    aggregate_calibration,
    calibration_table,
    hit_rate_at_k,
    mae,
    mean_poisson_deviance,
    pai,
    pei,
    rmse,
)


def test_mean_poisson_deviance_zero_at_perfect_prediction():
    y = [0, 1, 5, 10]
    assert mean_poisson_deviance(y, y) == pytest.approx(0.0, abs=1e-9)


def test_mean_poisson_deviance_handles_true_zero():
    # y=0 contributes only -( -yhat) = yhat to the deviance sum (the
    # y*log(y/yhat) term is defined as 0 at y=0), not a NaN from log(0).
    dev = mean_poisson_deviance([0.0], [2.0])
    assert dev == pytest.approx(2 * 2.0)


def test_mae_rmse_basic():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 5.0]
    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt((0 + 0 + 4) / 3))


def test_hit_rate_at_k_hand_computed():
    # 10 rows, true counts descending-friendly so top-20% (2 rows) by
    # y_pred exactly matches the 2 highest-count rows.
    y_true = [10, 9, 1, 1, 1, 1, 1, 1, 1, 1]
    y_pred = [10, 9, 1, 1, 1, 1, 1, 1, 1, 1]
    total = sum(y_true)
    hr = hit_rate_at_k(y_true, y_pred, k_percent=20)
    assert hr == pytest.approx((10 + 9) / total)


def test_pai_pei_hand_computed_fixture():
    # 5 cells, 1 "day". True counts: one hot cell (100), four cold (0
    # each). At k=20% (ceil(0.2*5)=1 row flagged), a perfect ranking
    # flags exactly the hot cell.
    y_true = np.array([100, 0, 0, 0, 0])

    # A perfect predictor: same order as y_true.
    y_pred_perfect = np.array([100, 0, 0, 0, 0])
    hr_perfect = hit_rate_at_k(y_true, y_pred_perfect, k_percent=20)
    assert hr_perfect == pytest.approx(1.0)
    # PAI = (hits/total) / (area_flagged/total_area) = 1.0 / 0.2 = 5.0
    assert pai(y_true, y_pred_perfect, k_percent=20) == pytest.approx(5.0)
    # PEI = PAI / PAI_optimal = 5.0 / 5.0 = 1.0 (perfect ranking is optimal)
    assert pei(y_true, y_pred_perfect, k_percent=20) == pytest.approx(1.0)

    # A predictor that ranks a cold cell first instead: flags 0 hits.
    y_pred_worst = np.array([0, 100, 0, 0, 0])
    hr_worst = hit_rate_at_k(y_true, y_pred_worst, k_percent=20)
    assert hr_worst == pytest.approx(0.0)
    assert pai(y_true, y_pred_worst, k_percent=20) == pytest.approx(0.0)
    assert pei(y_true, y_pred_worst, k_percent=20) == pytest.approx(0.0)


def test_pai_pei_nan_when_no_incidents():
    y_true = [0, 0, 0, 0, 0]
    y_pred = [1, 2, 3, 4, 5]
    assert math.isnan(hit_rate_at_k(y_true, y_pred, k_percent=20))
    assert math.isnan(pai(y_true, y_pred, k_percent=20))
    assert math.isnan(pei(y_true, y_pred, k_percent=20))


def test_calibration_table_collapses_for_constant_prediction():
    # B0-shaped input: every prediction identical -> qcut cannot form
    # distinct bins -> single decile=0 bin, not an exception.
    y_true = [0, 1, 2, 3, 4]
    y_pred = [2.0] * 5
    table = calibration_table(y_true, y_pred, n_deciles=10)
    assert len(table) == 1
    assert table.loc[0, "n"] == 5
    assert table.loc[0, "predicted_mean"] == pytest.approx(2.0)
    assert table.loc[0, "observed_mean"] == pytest.approx(2.0)


def test_calibration_table_separates_deciles_when_varied():
    y_pred = list(range(10))
    y_true = list(range(10))
    table = calibration_table(y_true, y_pred, n_deciles=10)
    assert len(table) == 10
    assert table["n"].sum() == 10


def test_aggregate_calibration_weighted_average_across_folds():
    fold_a = [
        {"decile": 0, "n": 10, "predicted_mean": 1.0, "observed_mean": 1.2},
        {"decile": 1, "n": 10, "predicted_mean": 2.0, "observed_mean": 2.0},
    ]
    fold_b = [
        {"decile": 0, "n": 30, "predicted_mean": 1.0, "observed_mean": 0.8},
        {"decile": 1, "n": 10, "predicted_mean": 2.0, "observed_mean": 2.4},
    ]
    pooled = aggregate_calibration([fold_a, fold_b])

    assert [row["decile"] for row in pooled] == [0, 1]
    # decile 0: n-weighted (10*1.2 + 30*0.8) / 40 = 0.9
    assert pooled[0]["n"] == 40
    assert pooled[0]["observed_mean"] == pytest.approx(0.9)
    # decile 1: equal weights -> plain average
    assert pooled[1]["n"] == 20
    assert pooled[1]["observed_mean"] == pytest.approx(2.2)
    assert pooled[1]["predicted_mean"] == pytest.approx(2.0)


def test_aggregate_calibration_single_fold_is_identity():
    fold = [{"decile": 0, "n": 5, "predicted_mean": 3.0, "observed_mean": 3.5}]
    pooled = aggregate_calibration([fold])
    assert pooled == [{"decile": 0, "n": 5, "predicted_mean": 3.0, "observed_mean": 3.5}]
