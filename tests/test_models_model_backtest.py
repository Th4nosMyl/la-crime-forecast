"""src/models/evaluate/model_backtest.py — synthetic, tiny in-memory
DuckDB fixture (tests/ convention: no real data, no network). A fake
optuna.Study (SimpleNamespace, same duck-typed shape lgbm_poisson.
fit_final actually reads: .best_params, .best_trial.user_attrs) stands
in for a real Optuna search — running run_search here would need the
real, hours-long calibrated search, entirely out of scope for a unit
test (ADR-007 §"Environment").
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from src.models.evaluate import model_backtest as mb
from src.models.evaluate.backtest import Fold
from src.models.evaluate.model_backtest import run_model_backtest
from tests._baseline_fixtures import make_conn


def _fake_study():
    return SimpleNamespace(
        best_params={
            "num_leaves": 15,
            "max_depth": 3,
            "learning_rate": 0.2,
            "min_child_samples": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.01,
            "reg_lambda": 0.01,
        },
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [5, 8]}),
    )


def _synthetic_conn(seed: int = 3):
    rng = np.random.default_rng(seed)
    # Fold spans train [2020-12-30, 2021-01-10] and eval [2021-01-11,
    # 2021-01-15] — features_cell_day/panel_cell_day need rows covering
    # both, both cells.
    dates = pd.date_range("2020-12-30", "2021-01-15", freq="D").date
    cells = ["cell_0", "cell_1"]
    rows = [(c, d) for d in dates for c in cells]
    n = len(rows)
    lag_1 = rng.integers(0, 5, size=n).astype(float)
    features = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "lag_1_total": lag_1,
            "roll_mean_28_total": rng.uniform(0, 4, size=n),
            "base_rate_total": rng.uniform(0.01, 0.05, size=n),
            "category_entropy": rng.uniform(0.3, 1.0, size=n),
        }
    )
    y_violent = rng.poisson(lam=np.clip(lag_1, 0.1, None)).astype(int)
    y_property = rng.poisson(lam=np.clip(lag_1 * 0.7, 0.1, None)).astype(int)
    y_vehicle = rng.poisson(lam=1.0, size=n).astype(int)
    panel = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "y_violent": y_violent,
            "y_property": y_property,
            "y_vehicle": y_vehicle,
            "y_total": y_violent + y_property + y_vehicle,
        }
    )
    conn = make_conn(dates[0], dates[-1], [], feature_rows=features, panel_rows=panel)
    # See tests/test_models_nb_glm.py for why: constant is_us_holiday
    # (always false in the shared fixture) is collinear with the NB
    # GLM's intercept.
    conn.execute(
        "UPDATE dim_date SET is_us_holiday = true WHERE date IN (?, ?)",
        [dates[2], dates[10]],
    )
    return conn


def _one_fold() -> Fold:
    return Fold(
        fold_id=1,
        train_start=date(2020, 12, 30),
        train_end=date(2021, 1, 10),
        eval_start=date(2021, 1, 11),
        eval_end=date(2021, 1, 15),
    )


def test_run_model_backtest_returns_both_models_all_categories():
    conn = _synthetic_conn()
    results = run_model_backtest(
        conn, [_one_fold()], _fake_study(), k_percents=[5.0, 20.0], calibration_deciles=4
    )
    conn.close()

    assert len(results) == 2 * 4  # LightGBM + NBGLM, x 4 categories, x 1 fold
    model_ids = {r["model"] for r in results}
    assert model_ids == {"LightGBM", "NBGLM"}
    categories = {r["category"] for r in results}
    assert categories == {"total", "violent", "property", "vehicle"}


def test_run_model_backtest_row_shape_matches_baseline_backtest_convention():
    conn = _synthetic_conn()
    results = run_model_backtest(
        conn,
        [_one_fold()],
        _fake_study(),
        k_percents=[5.0],
        calibration_deciles=4,
        categories=[None],
    )
    conn.close()

    for row in results:
        assert row["fold_id"] == 1
        assert row["train_start"] == "2020-12-30"
        assert row["eval_start"] == "2021-01-11"
        assert "mean_poisson_deviance" in row
        assert "pai" in row
        assert "hit_rate_at_k" in row


def test_run_model_backtest_nb_glm_rows_carry_alpha_lightgbm_rows_do_not():
    conn = _synthetic_conn()
    results = run_model_backtest(
        conn,
        [_one_fold()],
        _fake_study(),
        k_percents=[5.0],
        calibration_deciles=4,
        categories=[None],
    )
    conn.close()

    nbglm_row = next(r for r in results if r["model"] == "NBGLM")
    lgbm_row = next(r for r in results if r["model"] == "LightGBM")
    assert "nb_glm_alpha" in nbglm_row
    assert "nb_glm_alpha" not in lgbm_row
    assert "nb_glm_train_rows" in nbglm_row
    assert "nb_glm_converged" in nbglm_row
    assert "nb_glm_converged" not in lgbm_row


def test_fold_category_worker_reconstructs_study_and_matches_direct_call(monkeypatch):
    """`_fold_category_worker` (the `run_model_backtest_isolated` subprocess
    entry point) must produce the same rows as calling `_evaluate_fold_
    category` directly with the real study — proves the plain-value
    extraction (`study.best_params` + `select_final_n_estimators(study)`)
    and `SimpleNamespace` reconstruction round-trip correctly. Runs
    in-process (not a real spawned subprocess — that requires the real
    data/warehouse.duckdb, see model_backtest.py's `run_model_backtest_
    isolated` docstring) via monkeypatching `open_warehouse_connection`
    to return the synthetic fixture connection instead of opening the
    real warehouse file.
    """
    # Two separate connections (same synthetic data, same seed): the
    # worker closes whatever open_warehouse_connection() hands it in its
    # own `finally` block, so it can't share one connection with the
    # direct-call side below.
    direct_conn = _synthetic_conn()
    worker_conn = _synthetic_conn()
    monkeypatch.setattr(mb, "open_warehouse_connection", lambda read_only=True: worker_conn)

    study = _fake_study()
    lgbm_params = dict(study.best_params)
    lgbm_n_estimators = mb.lp.select_final_n_estimators(study)

    worker_rows = mb._fold_category_worker(
        lgbm_params, lgbm_n_estimators, _one_fold(), None, [5.0], 4, None, None
    )

    direct_rows = mb._evaluate_fold_category(direct_conn, study, _one_fold(), None, [5.0], 4)
    direct_conn.close()

    assert len(worker_rows) == len(direct_rows) == 2
    worker_deviances = {r["model"]: r["mean_poisson_deviance"] for r in worker_rows}
    direct_deviances = {r["model"]: r["mean_poisson_deviance"] for r in direct_rows}
    assert worker_deviances == direct_deviances
