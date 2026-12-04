"""One-day as-of shift: features for row t built from reports known by end of t-1.

The repo builds features for row (cell, t) with ``date_rptd <= t`` and the target
is day t. This script rebuilds ``features_cell_day`` on a COPY of the warehouse
with ``date_rptd <= t - 1 DAY`` and refits LightGBM with the tuned params
(no new search) on the same 12 folds. The repo code is not modified: two
runtime patches only (see ``apply_patches``): the as-of predicate in
``src.features.lags``/``rolling``, and the warehouse path (to the copy).

Stages (repo root, one after the other)::

    python -m analysis.reanalysis_2026_12.asof_shift build     # copy + rebuild features (~3 min)
    python -m analysis.reanalysis_2026_12.asof_shift check     # monotonicity check
    python -m analysis.reanalysis_2026_12.asof_shift fit       # 12 folds, shifted (~30 min)
    python -m analysis.reanalysis_2026_12.asof_shift control   # folds 1 and 8, unpatched
    python -m analysis.reanalysis_2026_12.asof_shift report    # write the JSON report
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from types import SimpleNamespace

import pandas as pd

from analysis.reanalysis_2026_12._common import DATA_DIR, REPO, rel, write_report

COPY = DATA_DIR / "warehouse_asof.duckdb"
SRC = REPO / "data" / "warehouse.duckdb"
FOLD_FILE = DATA_DIR / "asof_fold_metrics.json"
CHECK_FILE = DATA_DIR / "asof_check.json"
CONTROL_FILE = DATA_DIR / "asof_control.json"
CONTROL_FOLDS = (1, 8)
log = logging.getLogger("asof_shift")


def apply_patches() -> None:
    """Runtime-only patches; idempotent. Nothing on disk in the repo changes."""
    import src.common.io as io
    import src.features.lags as lags
    import src.features.rolling as rolling

    if getattr(io, "_asof_patched", False):
        return
    orig_load = io.load_config

    def load_config(name):
        cfg = dict(orig_load(name))
        if name == "base":
            cfg["warehouse_path"] = str(COPY)  # absolute path wins over the repo-relative one
        return cfg

    def shifted(t_expr: str, rptd_col: str = "date_rptd") -> str:
        return f"{rptd_col} <= ({t_expr}) - INTERVAL 1 DAY"

    io.load_config = load_config
    lags.asof_predicate = shifted
    rolling.asof_predicate = shifted
    io._asof_patched = True


def _folds():
    from src.common.config import load_config
    from src.models.evaluate.backtest import generate_folds

    cfg = load_config("baselines")
    return generate_folds(
        date.fromisoformat(cfg["train_start"]), backtest_year=cfg["backtest_year"]
    )


def _tuned() -> dict:
    return json.loads((REPO / "reports/models/lgbm_tuned_params.json").read_text())


def stage_build() -> None:
    import src.features.build as build
    from src.common.io import open_warehouse_connection

    apply_patches()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not COPY.exists():
        t0 = time.time()
        shutil.copyfile(SRC, COPY)
        log.info("copied warehouse in %.0fs", time.time() - t0)
    t0 = time.time()
    conn = open_warehouse_connection(read_only=False)  # the COPY, never the original
    try:
        assert conn.execute("PRAGMA database_list").fetchall()[0][2].endswith(COPY.name)
        build.build_feature_table(conn)
    finally:
        conn.close()
    log.info("features_cell_day (shifted as-of) rebuilt in %.0fs", time.time() - t0)


def stage_check() -> None:
    """Shifted lag/roll/kring features must be <= the originals (fewer reports known).

    Standard-deviation columns (``*roll_std*``) are not monotone in the counts and
    are excluded from the check.
    """
    import duckdb

    new = duckdb.connect(str(COPY), read_only=True)
    new.execute(f"ATTACH '{SRC}' AS orig (READ_ONLY)")
    cols = [
        r[0]
        for r in new.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_catalog='warehouse_asof' AND table_name='features_cell_day' AND "
            "(column_name LIKE 'lag\\_%' ESCAPE '\\' "
            "OR column_name LIKE 'roll\\_mean%' ESCAPE '\\' "
            "OR column_name LIKE 'roll\\_max%' ESCAPE '\\' OR column_name LIKE 'roll\\_nonzero%' "
            "ESCAPE '\\' OR column_name LIKE 'kring%')"
        ).fetchall()
    ]
    monotone = [c for c in cols if "roll_std" not in c]
    sel = ", ".join(
        f"sum((a.{c} > b.{c} + 1e-9)::int) AS v_{i}, sum((abs(a.{c}-b.{c})>1e-9)::int) AS d_{i}"
        for i, c in enumerate(monotone)
    )
    row = new.execute(
        f"SELECT count(*), {sel} FROM main.features_cell_day a "
        "JOIN orig.main.features_cell_day b USING(h3_cell, date) "
        "WHERE a.date BETWEEN '2022-01-01' AND '2023-12-31'"
    ).fetchone()
    per_col = {
        c: {
            "violations_new_gt_orig": int(row[1 + 2 * i] or 0),
            "rows_changed": int(row[2 + 2 * i] or 0),
        }
        for i, c in enumerate(monotone)
    }
    out = {
        "rows_compared": int(row[0]),
        "columns_checked": len(monotone),
        "columns_with_violations": sum(1 for v in per_col.values() if v["violations_new_gt_orig"]),
        "columns_excluded_std": len(cols) - len(monotone),
        "lag_1_total": per_col.get("lag_1_total"),
        "per_column": per_col,
    }
    CHECK_FILE.write_text(json.dumps(out, indent=1))
    log.info("checked %d columns, %d violations", len(monotone), out["columns_with_violations"])


def _fold_worker(shifted: bool, fold) -> dict:
    from src.common.io import open_warehouse_connection
    from src.models.evaluate import metrics as m
    from src.models.evaluate.backtest import merge_predictions_with_actuals
    from src.models.evaluate.model_backtest import lgbm_pred_df

    if shifted:
        apply_patches()
    tuned = _tuned()
    study = SimpleNamespace(
        best_params=tuned["best_params"],
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [tuned["n_estimators"]]}),
    )
    conn = open_warehouse_connection(read_only=True)
    try:
        t0 = time.time()
        pred = lgbm_pred_df(conn, study, fold, None)
        merged = merge_predictions_with_actuals(conn, pred, None, fold.eval_start, fold.eval_end)
    finally:
        conn.close()
    y, p = merged["y_true"].to_numpy(), merged["pred"].to_numpy()
    return {
        "fold_id": fold.fold_id,
        "mean_poisson_deviance": m.mean_poisson_deviance(y, p),
        "mae": m.mae(y, p),
        "pai_5": m.pai(y, p, 5),
        "seconds": time.time() - t0,
    }


def _run(shifted: bool, folds, path) -> None:
    rows = []
    for f in folds:
        with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as ex:
            r = ex.submit(_fold_worker, shifted, f).result()
        rows.append(r)
        log.info("fold %d dev=%.6f (%.0fs)", r["fold_id"], r["mean_poisson_deviance"], r["seconds"])
        path.write_text(json.dumps(rows, indent=1))


def stage_fit() -> None:
    _run(True, _folds(), FOLD_FILE)


def stage_control() -> None:
    _run(False, [f for f in _folds() if f.fold_id in CONTROL_FOLDS], CONTROL_FILE)


def stage_report() -> None:
    new = pd.DataFrame(json.loads(FOLD_FILE.read_text())).set_index("fold_id")
    control = json.loads(CONTROL_FILE.read_text())
    lg = pd.DataFrame(json.loads((REPO / "reports/models/backtest_metrics.json").read_text()))
    lg = lg[(lg.model == "LightGBM") & (lg.category == "total")].set_index("fold_id")
    b1 = pd.DataFrame(json.loads((REPO / "reports/baselines/backtest_metrics.json").read_text()))
    b1 = b1[(b1.baseline == "B1") & (b1.category == "total")].set_index("fold_id")
    per_fold = pd.DataFrame(
        {
            "committed_dev": lg.mean_poisson_deviance,
            "asof_dev": new.mean_poisson_deviance,
            "b1_dev": b1.mean_poisson_deviance,
            "committed_pai5": lg.pai.map(lambda x: x["5"]),
            "asof_pai5": new.pai_5,
        }
    )
    per_fold["delta_dev"] = per_fold.asof_dev - per_fold.committed_dev
    per_fold["delta_pct"] = 100 * per_fold.delta_dev / per_fold.committed_dev
    mean = per_fold.mean()
    ctrl = {
        str(r["fold_id"]): {
            "control_dev": r["mean_poisson_deviance"],
            "committed_dev": float(lg.mean_poisson_deviance[r["fold_id"]]),
            "abs_diff": abs(
                r["mean_poisson_deviance"] - float(lg.mean_poisson_deviance[r["fold_id"]])
            ),
        }
        for r in control
    }
    results = {
        "mean_dev_committed": float(mean.committed_dev),
        "mean_dev_asof": float(mean.asof_dev),
        "mean_dev_b1": float(mean.b1_dev),
        "mean_delta_pct": float(100 * (mean.asof_dev - mean.committed_dev) / mean.committed_dev),
        # mean of the 12 per-fold relative changes (the "+0.064%" in the docs); the line above
        # is the relative change of the two means
        "mean_of_fold_delta_pct": float(per_fold.delta_pct.mean()),
        "mean_pai5_committed": float(mean.committed_pai5),
        "mean_pai5_asof": float(mean.asof_pai5),
        "mean_mae_asof": float(new.mae.mean()),
        "folds_beating_b1_asof": int((per_fold.asof_dev < per_fold.b1_dev).sum()),
        "folds_beating_b1_committed": int((per_fold.committed_dev < per_fold.b1_dev).sum()),
        "gain_vs_b1_pct_asof": float(100 * (1 - mean.asof_dev / mean.b1_dev)),
        "gain_vs_b1_pct_committed": float(100 * (1 - mean.committed_dev / mean.b1_dev)),
        "folds_asof_worse": int((per_fold.delta_dev > 0).sum()),
        "per_fold": per_fold.reset_index().to_dict("records"),
        "control_unpatched_vs_committed": ctrl,
        "monotonicity_check": {
            k: v for k, v in json.loads(CHECK_FILE.read_text()).items() if k != "per_column"
        },
    }
    write_report(
        "asof_shift",
        "analysis/reanalysis_2026_12/asof_shift.py",
        [
            "data/warehouse.duckdb (read-only; features rebuilt on a copy)",
            "reports/models/lgbm_tuned_params.json",
            "reports/models/backtest_metrics.json",
            "reports/baselines/backtest_metrics.json",
            rel(FOLD_FILE),
        ],
        results,
        "LightGBM/total with features built from reports known by end of t-1 (one-day shift).",
    )


STAGES = {
    "build": stage_build,
    "check": stage_check,
    "fit": stage_fit,
    "control": stage_control,
    "report": stage_report,
}

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    STAGES[sys.argv[1]]()
