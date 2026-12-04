"""Poisson-deviance sensitivity to the clip ``eps`` in ``metrics.mean_poisson_deviance``.

For B0-B4 (re-predicted from the repo's baseline code) and LightGBM (stored
fairness predictions), per category and fold: share of exactly-zero
predictions, share of zero predictions on a cell-day with an incident, the
mean of the 12 per-fold deviances at eps in {1e-9 ... 1e-1}, and MAE.
Read-only. Run: ``python -m analysis.reanalysis_2026_12.clip_sensitivity``
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from analysis.reanalysis_2026_12._common import REPO, rel, write_report

EPS = [1e-9, 1e-6, 1e-3, 1e-2, 1e-1]
LGBM_PREDS = REPO / "reports" / "models" / "fairness" / "lgbm_total_predictions.parquet"


def main() -> None:
    from src.common.config import load_config
    from src.common.io import open_warehouse_connection
    from src.models.baselines import (
        b0_global_mean as b0,
    )
    from src.models.baselines import (
        b1_historical_mean as b1,
    )
    from src.models.baselines import (
        b2_historical_mean_dow as b2,
    )
    from src.models.baselines import (
        b3_rolling_mean as b3,
    )
    from src.models.baselines import (
        b4_kde_hotspot as b4,
    )
    from src.models.evaluate.backtest import generate_folds, merge_predictions_with_actuals
    from src.models.evaluate.metrics import mae, mean_poisson_deviance

    cfg = load_config("baselines")
    folds = generate_folds(
        date.fromisoformat(cfg["train_start"]), backtest_year=cfg["backtest_year"]
    )
    store: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    conn = open_warehouse_connection(read_only=True)
    try:
        for cat in (None, "violent"):
            for f in folds:
                a = (conn, f.train_start, f.train_end, f.eval_start, f.eval_end, cat)
                preds = {
                    "B0": b0.predict_b0(*a),
                    "B1": b1.predict_b1(*a),
                    "B2": b2.predict_b2(*a),
                    "B3": b3.predict_b3(conn, f.eval_start, f.eval_end, cat),
                    "B4": b4.predict_b4(
                        *a,
                        window_days=cfg["kde"]["window_days"],
                        bandwidth_method=cfg["kde"]["bandwidth_method"],
                    )[0],
                }
                for model, pdf in preds.items():
                    m = merge_predictions_with_actuals(conn, pdf, cat, f.eval_start, f.eval_end)
                    store.setdefault((cat or "total", model), []).append(
                        (m["y_true"].to_numpy(float), m["pred"].to_numpy(float))
                    )
    finally:
        conn.close()
    lg = pd.read_parquet(LGBM_PREDS)
    store[("total", "LightGBM")] = [
        (g["y_true"].to_numpy(float), g["pred"].to_numpy(float)) for _, g in lg.groupby("fold_id")
    ]

    results: dict[str, dict] = {}
    for (cat, model), per_fold in sorted(store.items()):
        y = np.concatenate([a for a, _ in per_fold])
        p = np.concatenate([b for _, b in per_fold])
        results[f"{cat}/{model}"] = {
            "n_folds": len(per_fold),
            "n_rows": int(len(y)),
            "pct_pred_zero": float((p == 0).mean() * 100),
            "pct_pred_zero_with_event": float(((p == 0) & (y > 0)).mean() * 100),
            "mean_dev_by_eps": {
                str(e): float(np.mean([mean_poisson_deviance(a, b, eps=e) for a, b in per_fold]))
                for e in EPS
            },
            "mae": float(np.mean([mae(a, b) for a, b in per_fold])),
            "min_pred": float(p.min()),
        }
    # Relative gaps of LightGBM to B1 and B3 at each eps (positive = LightGBM lower).
    gaps = {}
    for ref in ("B1", "B3"):
        gaps[ref] = {
            str(e): float(
                100
                * (
                    1
                    - results["total/LightGBM"]["mean_dev_by_eps"][str(e)]
                    / results[f"total/{ref}"]["mean_dev_by_eps"][str(e)]
                )
            )
            for e in EPS
        }
    results["lgbm_gain_pct_vs_baseline_by_eps"] = gaps
    write_report(
        "clip_sensitivity",
        "analysis/reanalysis_2026_12/clip_sensitivity.py",
        [rel(LGBM_PREDS), "data/warehouse.duckdb (read-only)", "conf/baselines.yml"],
        results,
        "Mean per-fold Poisson deviance of B0-B4 and LightGBM at different clip eps; "
        "share of zero predictions.",
    )


if __name__ == "__main__":
    main()
