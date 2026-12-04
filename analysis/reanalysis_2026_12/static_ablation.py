"""LightGBM/total refit WITHOUT the two static cell features.

``base_rate_total`` and ``category_entropy`` are computed once over 2020-2022.
This refits the 12 backtest folds with the same tuned params, folds and data,
dropping those two columns (runtime patch of ``dataset._EXACT_ALLOWED_COLUMNS``
only; the repo code is unchanged). No new hyperparameter search.
Run: ``python -m analysis.reanalysis_2026_12.static_ablation`` (~30 min).
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from types import SimpleNamespace

import pandas as pd

from analysis.reanalysis_2026_12._common import DATA_DIR, REPO, write_report

STATIC = ("base_rate_total", "category_entropy")
PARTIAL = DATA_DIR / "static_ablation_folds.json"
log = logging.getLogger("static_ablation")


def _worker(fold) -> dict:
    import src.models.train.dataset as ds
    from src.common.io import open_warehouse_connection
    from src.models.evaluate import metrics as m
    from src.models.evaluate.backtest import merge_predictions_with_actuals
    from src.models.evaluate.model_backtest import lgbm_pred_df

    ds._EXACT_ALLOWED_COLUMNS = set()  # runtime patch, per process
    tuned = json.loads((REPO / "reports/models/lgbm_tuned_params.json").read_text())
    study = SimpleNamespace(
        best_params=tuned["best_params"],
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [tuned["n_estimators"]]}),
    )
    conn = open_warehouse_connection(read_only=True)
    try:
        cols = ds._allowed_feature_columns(conn)
        pred = lgbm_pred_df(conn, study, fold, None)
        merged = merge_predictions_with_actuals(conn, pred, None, fold.eval_start, fold.eval_end)
    finally:
        conn.close()
    y, p = merged["y_true"].to_numpy(float), merged["pred"].to_numpy(float)
    return {
        "fold_id": fold.fold_id,
        "mean_poisson_deviance": m.mean_poisson_deviance(y, p),
        "mae": m.mae(y, p),
        "pai_5": m.pai(y, p, 5),
        "has_static_columns": any(c in cols for c in STATIC),
        "n_feature_columns": len(cols),
    }


def main() -> None:
    from src.common.config import load_config
    from src.models.evaluate.backtest import generate_folds

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("baselines")
    rows = []
    for f in generate_folds(
        date.fromisoformat(cfg["train_start"]), backtest_year=cfg["backtest_year"]
    ):
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            rows.append(ex.submit(_worker, f).result())
        log.info("fold %d dev=%.6f", rows[-1]["fold_id"], rows[-1]["mean_poisson_deviance"])
        PARTIAL.write_text(json.dumps(rows, indent=1))

    new = pd.DataFrame(rows).set_index("fold_id")
    lg = pd.DataFrame(json.loads((REPO / "reports/models/backtest_metrics.json").read_text()))
    lg = lg[(lg.model == "LightGBM") & (lg.category == "total")].set_index("fold_id")
    b1 = pd.DataFrame(json.loads((REPO / "reports/baselines/backtest_metrics.json").read_text()))
    b1 = b1[(b1.baseline == "B1") & (b1.category == "total")].set_index("fold_id")
    d_new, d_full, d_b1 = (x.mean_poisson_deviance for x in (new, lg, b1))
    per_fold = pd.DataFrame({"full_dev": d_full, "ablated_dev": d_new, "b1_dev": d_b1})
    results = {
        "assertions": {"static_columns_present_in_any_fold": bool(new.has_static_columns.any())},
        # allow-listed columns only (218 with the static pair); 4 calendar columns come separately
        "n_feature_columns_ablated": int(new.n_feature_columns.iloc[0]),
        "mean_dev_full": float(d_full.mean()),
        "mean_dev_ablated": float(d_new.mean()),
        "mean_dev_b1": float(d_b1.mean()),
        "ablation_cost_pct": float(100 * (d_new.mean() / d_full.mean() - 1)),
        "gain_vs_b1_pct_full": float(100 * (1 - d_full.mean() / d_b1.mean())),
        "gain_vs_b1_pct_ablated": float(100 * (1 - d_new.mean() / d_b1.mean())),
        "folds_ablated_beats_b1": int((d_new < d_b1).sum()),
        "fold_ids_ablated_not_beating_b1": [
            int(i) for i in per_fold.index[per_fold.ablated_dev >= per_fold.b1_dev]
        ],
        "mean_pai5_ablated": float(new.pai_5.mean()),
        "mean_mae_ablated": float(new.mae.mean()),
        "per_fold": per_fold.reset_index().to_dict("records"),
    }
    write_report(
        "static_ablation",
        "analysis/reanalysis_2026_12/static_ablation.py",
        [
            "data/warehouse.duckdb (read-only)",
            "reports/models/lgbm_tuned_params.json",
            "reports/models/backtest_metrics.json",
            "reports/baselines/backtest_metrics.json",
        ],
        results,
        "LightGBM/total refit without base_rate_total and category_entropy.",
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
