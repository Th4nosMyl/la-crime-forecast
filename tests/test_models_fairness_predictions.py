"""src/models/evaluate/fairness_predictions.py — synthetic, tiny in-memory
DuckDB fixture, same convention as test_models_model_backtest.py (no real
data, no network, no real subprocess spawn). `capture_lgbm_total_
predictions` itself always spawns a real subprocess per fold and needs
the real data/warehouse.duckdb (same reasoning as that file's `run_
model_backtest_isolated`, also not unit-tested directly) — only its
subprocess entry point, `_fold_prediction_worker`, is exercised here, via
monkeypatching `open_warehouse_connection` to the synthetic fixture.
"""

from __future__ import annotations

from src.models.evaluate import fairness_predictions as fp
from src.models.evaluate.backtest import merge_predictions_with_actuals
from src.models.evaluate.model_backtest import lgbm_pred_df
from src.models.train.lgbm_poisson import select_final_n_estimators
from tests.test_models_model_backtest import _fake_study, _one_fold, _synthetic_conn


def test_fold_prediction_worker_matches_direct_call(monkeypatch):
    """`_fold_prediction_worker` (the subprocess entry point) must
    reconstruct the study and reproduce exactly the same row-level
    predictions as calling `lgbm_pred_df`/`merge_predictions_with_
    actuals` directly with the real study — proves the plain-value
    extraction + `SimpleNamespace` reconstruction round-trips correctly,
    same proof `test_models_model_backtest.py`'s equivalent test gives
    for `_fold_category_worker`.
    """
    direct_conn = _synthetic_conn()
    worker_conn = _synthetic_conn()
    monkeypatch.setattr(fp, "open_warehouse_connection", lambda read_only=True: worker_conn)

    study = _fake_study()
    lgbm_params = dict(study.best_params)
    lgbm_n_estimators = select_final_n_estimators(study)
    fold = _one_fold()

    worker_result = fp._fold_prediction_worker(lgbm_params, lgbm_n_estimators, fold)

    direct_pred = lgbm_pred_df(direct_conn, study, fold, category=None)
    direct_merged = merge_predictions_with_actuals(
        direct_conn, direct_pred, category=None, eval_start=fold.eval_start, eval_end=fold.eval_end
    )
    direct_conn.close()

    assert list(worker_result.columns) == ["h3_cell", "date", "fold_id", "y_true", "pred"]
    assert len(worker_result) == len(direct_merged) > 0
    assert (worker_result["fold_id"] == fold.fold_id).all()
    assert worker_result["pred"].tolist() == direct_merged["pred"].tolist()
    assert worker_result["y_true"].tolist() == direct_merged["y_true"].tolist()
