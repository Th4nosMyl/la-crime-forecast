"""ADR-008 fairness audit applied to B1 (per-cell historical mean) predictions.

Same folds, bins and k as the LightGBM audit; only the predictions differ. A
control re-runs the audit on the stored LightGBM predictions. Uses the repo's
own ``build_fairness_report`` unchanged. Read-only against the warehouse;
B1 predictions go to ``data/reanalysis_2026_12/`` (not reports).
Run: ``python -m analysis.reanalysis_2026_12.b1_fairness`` (a few minutes).
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from analysis.reanalysis_2026_12._common import DATA_DIR, REPO, rel, write_report

LGBM_PRED = REPO / "reports" / "models" / "fairness" / "lgbm_total_predictions.parquet"
BINS = ("q0", "q1", "q2", "q3", "q4")
KS = ("1.0", "5.0", "10.0", "20.0")


def main() -> None:
    from src.common.config import load_config
    from src.common.io import open_warehouse_connection
    from src.models.baselines.b1_historical_mean import predict_b1
    from src.models.evaluate.backtest import generate_folds, merge_predictions_with_actuals
    from src.models.evaluate.fairness_report import (
        _MIN_REFERENCE_RATE,
        build_fairness_report,
        historical_crime_rate_by_tract,
        load_acs_data,
        load_tract_geometries,
    )
    from src.models.evaluate.fairness_spatial import assign_h3_to_tract, h3_cell_to_polygon

    cfg = load_config("baselines")
    train_start = date.fromisoformat(cfg["train_start"])
    folds = generate_folds(train_start, backtest_year=cfg["backtest_year"])
    lgbm = pd.read_parquet(LGBM_PRED)
    conn = open_warehouse_connection(read_only=True)
    try:
        frames = []
        for f in folds:
            pred = predict_b1(conn, f.train_start, f.train_end, f.eval_start, f.eval_end, None)
            m = merge_predictions_with_actuals(conn, pred, None, f.eval_start, f.eval_end)
            m["fold_id"] = f.fold_id
            frames.append(m[["h3_cell", "date", "fold_id", "y_true", "pred"]])
        # Canonical row order: B1 predicts one constant per cell, so the top-k% cut has ties and
        # ``flagged_mask`` breaks them by row order; the DuckDB join does not fix that order.
        b1 = pd.concat(frames, ignore_index=True).sort_values(
            ["fold_id", "date", "h3_cell"], ignore_index=True
        )
        assert len(b1) == len(lgbm) and set(b1["h3_cell"]) == set(lgbm["h3_cell"])
        polys = {c: h3_cell_to_polygon(c) for c in lgbm["h3_cell"].unique().tolist()}
        assignment, overlap = assign_h3_to_tract(polys, load_tract_geometries())
        rates = historical_crime_rate_by_tract(conn, overlap, train_start)
    finally:
        conn.close()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    b1.to_parquet(DATA_DIR / "b1_total_predictions.parquet", index=False)

    acs = load_acs_data()
    reports = {
        name: build_fairness_report(df, assignment, overlap, rates, acs, _MIN_REFERENCE_RATE)
        for name, df in (("b1", b1), ("lgbm_control", lgbm))
    }
    table = {
        k: {
            q: {
                metric: {
                    name: reports[name]["metrics_by_k_percent"][k][q][metric]
                    for name in ("lgbm_control", "b1")
                }
                for metric in (
                    "excess_ratio",
                    "disparate_impact_ratio",
                    "false_positive_rate",
                    "selection_rate",
                )
            }
            for q in BINS
        }
        for k in KS
    }
    m = b1.merge(lgbm, on=["h3_cell", "date", "fold_id"], suffixes=("_b1", "_lg"))
    shares = []
    for _, g in m.groupby("fold_id"):
        n = int(len(g) * 0.05)
        a = set(g.nlargest(n, "pred_b1", keep="first").index)
        c = set(g.nlargest(n, "pred_lg", keep="first").index)
        shares.append(len(a & c) / n)
    results = {
        "primary_k_percent": "5.0",
        "excess_ratio_q4_k5": {
            "lgbm_control": reports["lgbm_control"]["metrics_by_k_percent"]["5.0"]["q4"][
                "excess_ratio"
            ],
            "b1": reports["b1"]["metrics_by_k_percent"]["5.0"]["q4"]["excess_ratio"],
        },
        "by_k_and_bin": table,
        "top5pct_overlap_b1_vs_lgbm_mean_over_folds": float(np.mean(shares)),
        "metrics_by_k_percent": {n: r["metrics_by_k_percent"] for n, r in reports.items()},
    }
    write_report(
        "fairness_b1",
        "analysis/reanalysis_2026_12/b1_fairness.py",
        [
            rel(LGBM_PRED),
            "data/warehouse.duckdb (read-only)",
            "data/external (ACS and tract geometries, as in the ADR-008 audit)",
        ],
        results,
        "ADR-008 fairness audit with B1 predictions next to a LightGBM control.",
    )


if __name__ == "__main__":
    main()
