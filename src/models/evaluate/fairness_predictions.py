"""Row-level LightGBM/total prediction capture for the fairness audit
(docs/decisions/ADR-008-fairness-audit-methodology.md §1: "flagging
γίνεται πάνω στο ίδιο σύνολο προβλέψεων backtest, όχι ξεχωριστό run").

Neither `reports/models/backtest_metrics.json` (pooled per-fold metrics
only) nor any other artifact on disk carries per-(h3_cell, date)
predictions — `evaluate_predictions`/`merge_predictions_with_actuals`
(`backtest.py`) build that row-level frame internally and, until this
module, every caller discarded it after pooling. This module re-fits the
already-tuned (`reports/models/lgbm_tuned_params.json`, written by
`model_backtest.main()`) LightGBM model per fold and persists the row-
level frame instead of discarding it — same folds, same tuned
hyperparameters, same category=total the real Phase 5 backtest already
validated, not a different model.

**Two-step correction (2026-08-06, real-rerun findings), narrowed down to
the actual, precise cause — not left at the first, wrong guess:**

1. Re-running `model_backtest.main()` end-to-end and diffing its fresh
   `backtest_metrics.json` against the previously committed one showed
   NB GLM unchanged to float64 epsilon (~1e-16, pure summation-order
   noise — consistent with its already-twice-demonstrated determinism)
   but LightGBM/total's `mean_poisson_deviance`/PAI@5 shifted by
   ~0.02–0.07% per fold — small, real, non-epsilon. First hypothesis (now
   ruled out below): unseeded final-fit-level stochasticity (`fit_final`
   never passes `random_state` to `LGBMRegressor`; `subsample`/
   `colsample_bytree` < 1 makes each fit's row/column sampling random
   without one).
2. This module's own real run (12 fresh LightGBM fits, each in its own
   subprocess, loading the **same** `lgbm_tuned_params.json` the just-
   diffed rerun wrote) diffed against that exact rerun's `backtest_
   metrics.json` LightGBM/total rows: **every fold matched to float64
   epsilon** (max relative diff `1.6e-16`) — i.e. **given identical
   hyperparameters, the final fit itself is deterministic** in this
   environment; hypothesis 1 is wrong. The real source of the
   ~0.02–0.07% shift in step 1 is upstream: `run_search`'s Optuna
   `TPESampler` is seeded, but two independent `run_search` calls
   apparently do not land on identical `best_params` (search-level
   non-reproducibility, not fit-level) — not diagnosed further here,
   out of this module's scope, but no longer misattributed to the final
   fit. Practical consequence for this module: comparing its output
   against the **same rerun's** `backtest_metrics.json` (not a
   differently-tuned historical one) is an exact-match check, not a
   tolerance-band one — which is what actually ran, cleanly.

Scope, explicit (ADR-008 review round, "Εκτός scope"): LightGBM only, not
NB GLM (not the primary gating model — same "LightGBM/total, primary
gating case" convention as `calibration_report.py`); category=total only,
not per-category. Both are the already-agreed-and-approved fairness audit
scope, not a new decision made here.

Process isolation (subprocess-per-fold, reusing `model_backtest.py`'s
`run_model_backtest_isolated` pattern rather than a plain sequential
loop): **required, not precautionary**. That module's docstring records
the 2026-08-04 real-data OOM incident — a single long-lived process does
not release memory between fits (neither `del` nor reopening the DuckDB
connection returns freed arenas to the OS; both the CPython allocator and
DuckDB's own buffer manager retain them), so peak RSS climbs
monotonically fold over fold on this project's *expanding*-window outer
backtest. The measured evidence from that incident: fold 12's LightGBM
fit *alone*, isolated in its own memory-capped subprocess, still peaked
at **6.35GB** even after the float32 feature-column fix (down from
OOM-above-13GB before that fix). This module fits LightGBM only (lighter
per-unit load than that incident's combined LightGBM+NB GLM unit) but
still re-fits on the same 12 expanding-window folds, fold 12 reaching the
same ~1.59M-row training window — 12 sequential fits in one process would
still accumulate retained arenas across folds 1-11 before ever reaching
fold 12's own ~6GB+ working set, on a 14GB-RAM machine. Same failure
mode, not a new one to rediscover.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from types import SimpleNamespace

import pandas as pd

from src.common.config import REPO_ROOT, load_config
from src.common.io import open_warehouse_connection
from src.models.evaluate.backtest import Fold, generate_folds, merge_predictions_with_actuals
from src.models.evaluate.model_backtest import lgbm_pred_df

logger = logging.getLogger(__name__)

_TUNED_PARAMS_PATH = REPO_ROOT / "reports" / "models" / "lgbm_tuned_params.json"
_OUTPUT_PATH = REPO_ROOT / "reports" / "models" / "fairness" / "lgbm_total_predictions.parquet"


def _fold_prediction_worker(lgbm_params: dict, lgbm_n_estimators: int, fold: Fold) -> pd.DataFrame:
    """Subprocess entry point — module-level (not a closure/lambda),
    `multiprocessing`'s `"spawn"` start method pickles the target by
    import path, not by value (same constraint as `model_backtest.py`'s
    `_fold_category_worker`, same reason). Opens its own read-only
    connection, reconstructs the same duck-typed `optuna.Study` stand-in
    `_fold_category_worker` uses (`fit_final` only ever reads
    `study.best_params` and `select_final_n_estimators(study)` —
    `src/models/train/lgbm_poisson.py`'s docstrings), fits+predicts via
    `lgbm_pred_df`, and returns the row-level merged frame with
    `fold_id` attached — `category=None` (total) always, this module's
    fixed scope.
    """
    fake_study = SimpleNamespace(
        best_params=lgbm_params,
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [lgbm_n_estimators]}),
    )
    conn = open_warehouse_connection(read_only=True)
    try:
        pred_df = lgbm_pred_df(conn, fake_study, fold, category=None)
        merged = merge_predictions_with_actuals(
            conn, pred_df, category=None, eval_start=fold.eval_start, eval_end=fold.eval_end
        )
    finally:
        conn.close()
    merged["fold_id"] = fold.fold_id
    return merged[["h3_cell", "date", "fold_id", "y_true", "pred"]]


def capture_lgbm_total_predictions(
    folds: list[Fold], lgbm_params: dict, lgbm_n_estimators: int
) -> pd.DataFrame:
    """One fresh `ProcessPoolExecutor(max_workers=1)` per fold — opened
    and closed per unit of work, not one pool reused for all 12 (reusing
    a pool would put every fold in the same long-lived worker process,
    exactly the accumulation this function exists to avoid; identical
    reasoning to `model_backtest.run_model_backtest_isolated`).
    `lgbm_params`/`lgbm_n_estimators` are plain values, never a real
    `optuna.Study` sent across the process boundary (not guaranteed
    pickle-safe under `"spawn"`).
    """
    ctx = mp.get_context("spawn")
    frames: list[pd.DataFrame] = []
    for fold in folds:
        logger.info(
            "fold %d/%d: fitting LightGBM/total (isolated subprocess)", fold.fold_id, len(folds)
        )
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
            future = executor.submit(_fold_prediction_worker, lgbm_params, lgbm_n_estimators, fold)
            try:
                frames.append(future.result())
            except BrokenProcessPool as exc:
                raise RuntimeError(
                    f"subprocess for fold {fold.fold_id} died (likely OOM-killed) "
                    "before returning row-level predictions"
                ) from exc
        logger.info("fold %d/%d done", fold.fold_id, len(folds))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if not _TUNED_PARAMS_PATH.exists():
        raise RuntimeError(
            f"{_TUNED_PARAMS_PATH} not found — run `python -m "
            "src.models.evaluate.model_backtest` first (it writes this file as part of "
            "its ADR-007 Optuna search). This module reuses that already-tuned model "
            "instead of re-running the ~3.6h search itself."
        )
    with _TUNED_PARAMS_PATH.open() as f:
        tuned = json.load(f)

    baselines_config = load_config("baselines")
    train_start = date.fromisoformat(baselines_config["train_start"])
    folds = generate_folds(train_start, backtest_year=baselines_config["backtest_year"])

    logger.info(
        "row-level LightGBM/total capture starting: %d folds (isolated subprocesses)", len(folds)
    )
    predictions = capture_lgbm_total_predictions(folds, tuned["best_params"], tuned["n_estimators"])

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_parquet(_OUTPUT_PATH, index=False)
    logger.info("wrote %s (%d rows)", _OUTPUT_PATH, len(predictions))


if __name__ == "__main__":
    main()
