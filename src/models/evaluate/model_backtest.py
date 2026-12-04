"""Outer 2023 rolling-origin backtest for the Phase 5 models (docs/01-
plan.md Phase 5), same shape as `evaluate/backtest.py`'s `run_backtest`
for the B0-B4 baselines (Phase 4) but for LightGBM-Poisson and NB GLM:
same `Fold`/`generate_folds`/`evaluate_predictions` (imported, not
duplicated), same "recompute inside every fold" discipline
(docs/00-problem-statement.md §5) applied as **re-fit per fold**, not
re-compute of `features_cell_day`'s already as-of-correct columns
(`src/models/train/dataset.py`'s docstring, same footing as B3's reuse
of `roll_mean_28_*` in Phase 4).

Optuna search runs once, *outside* this module's loop (ADR-007
§"Search scope", 2026-08-04): `category=None` (y_total) only — this
module's caller runs `lgbm_poisson.run_search()` once and passes the
resulting `optuna.Study` in; `run_model_backtest` itself never calls
`run_search`, so a ~3.6h search never sits inside a per-fold loop. The
same `total`-tuned `study` is reused via `lgbm_poisson.fit_final` for
every category's fold fit here — only `category` (hence `y`) varies.
"""

from __future__ import annotations

import json
import logging
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from datetime import date
from types import SimpleNamespace

import duckdb
import optuna

from src.common.config import REPO_ROOT, load_config
from src.common.io import open_warehouse_connection
from src.models.evaluate.backtest import Fold, evaluate_predictions, generate_folds
from src.models.train import lgbm_poisson as lp
from src.models.train import nb_glm
from src.models.train.dataset import build_predict_matrix

_CATEGORIES: list[str | None] = [None, "violent", "property", "vehicle"]

logger = logging.getLogger(__name__)


def lgbm_pred_df(
    conn: duckdb.DuckDBPyConnection, study: optuna.Study, fold: Fold, category: str | None
):
    """`fit_final` re-fits fresh on this fold's own [train_start,
    train_end] (the ADR-006 clamp is applied inside `build_train_matrix`,
    called by `fit_final` — not reapplied here), predicts on this fold's
    eval window, and returns the `(h3_cell, date, pred)` frame
    `evaluate_predictions` expects.

    Public (no leading underscore): `fairness_predictions.py` (ADR-008
    §1) is a second real caller, reusing this exact fit/predict step for
    its row-level LightGBM/total capture instead of duplicating it.
    """
    model = lp.fit_final(conn, study, fold.train_start, fold.train_end, category)
    ids, X = build_predict_matrix(conn, fold.eval_start, fold.eval_end, category)
    pred_df = ids.copy()
    pred_df["pred"] = model.predict(X)
    return pred_df


def _nb_glm_pred_df(
    conn: duckdb.DuckDBPyConnection,
    fold: Fold,
    category: str | None,
    nb_glm_sample_size: int | None,
    nb_glm_random_state: int | None,
):
    """Same per-fold re-fit as `_lgbm_pred_df`, NB GLM side — `fit.alpha`,
    `fit.n_train_rows`, and `fit.converged` are returned alongside the
    predictions so the caller can log them as per-fold audit trail (same
    pattern as Phase 4's B4Fit). `nb_glm_sample_size`/`nb_glm_random_
    state`: see `nb_glm.fit_nb_glm`'s docstring (2026-08-05 OOM incident)
    — `None` disables subsampling (used by the small-scale `run_model_
    backtest` tests); the real run passes `conf/models.yml`'s evidence-
    based `nb_glm_sample_size` and `conf/base.yml`'s `random_seed`.
    """
    fit = nb_glm.fit_nb_glm(
        conn,
        fold.train_start,
        fold.train_end,
        category,
        sample_size=nb_glm_sample_size,
        random_state=nb_glm_random_state,
    )
    ids, X = build_predict_matrix(conn, fold.eval_start, fold.eval_end, category)
    pred_df = ids.copy()
    pred_df["pred"] = nb_glm.predict_nb_glm(fit, X)
    return pred_df, fit.alpha, fit.n_train_rows, fit.converged


def _evaluate_fold_category(
    conn: duckdb.DuckDBPyConnection,
    lgbm_study: optuna.Study,
    fold: Fold,
    category: str | None,
    k_percents: list[float],
    calibration_deciles: int,
    nb_glm_sample_size: int | None = None,
    nb_glm_random_state: int | None = None,
) -> list[dict]:
    """The per-(fold, category) unit of work shared by both execution
    paths below: `run_model_backtest` (one shared connection/process —
    fine at synthetic-test scale) and `run_model_backtest_isolated` (one
    subprocess per unit — required at real data/warehouse.duckdb scale,
    see that function's docstring). `lgbm_study` only needs
    `.best_params` and `.best_trial.user_attrs["best_iterations"]`
    (duck-typed — `lgbm_poisson.fit_final`/`select_final_n_estimators`'s
    own contract, already exercised by a `SimpleNamespace` stand-in in
    `tests/test_models_lgbm_poisson.py`), so a real `optuna.Study` and
    the isolated path's reconstructed `SimpleNamespace` both work here
    unchanged.
    """
    lgbm_pred = lgbm_pred_df(conn, lgbm_study, fold, category)
    nbglm_pred, nbglm_alpha, nbglm_train_rows, nbglm_converged = _nb_glm_pred_df(
        conn, fold, category, nb_glm_sample_size, nb_glm_random_state
    )

    predictions = [
        ("LightGBM", lgbm_pred, {}),
        (
            "NBGLM",
            nbglm_pred,
            {
                "nb_glm_alpha": nbglm_alpha,
                "nb_glm_train_rows": nbglm_train_rows,
                "nb_glm_converged": nbglm_converged,
            },
        ),
    ]
    rows = []
    for model_id, pred_df, extra in predictions:
        metrics_result = evaluate_predictions(
            conn,
            pred_df,
            category,
            fold.eval_start,
            fold.eval_end,
            k_percents,
            calibration_deciles,
        )
        rows.append(
            {
                "model": model_id,
                "category": category or "total",
                "fold_id": fold.fold_id,
                "train_start": str(fold.train_start),
                "train_end": str(fold.train_end),
                "eval_start": str(fold.eval_start),
                "eval_end": str(fold.eval_end),
                **extra,
                **metrics_result,
            }
        )
        logger.info(
            "  %s fold %d category=%s: mean_poisson_deviance=%.4f",
            model_id,
            fold.fold_id,
            category or "total",
            metrics_result["mean_poisson_deviance"],
        )
    return rows


def run_model_backtest(
    conn: duckdb.DuckDBPyConnection,
    folds: list[Fold],
    lgbm_study: optuna.Study,
    k_percents: list[float],
    calibration_deciles: int,
    categories: list[str | None] = _CATEGORIES,
    nb_glm_sample_size: int | None = None,
    nb_glm_random_state: int | None = None,
) -> list[dict]:
    """LightGBM-Poisson + NB GLM, every category, every fold — same
    output row shape as Phase 4's `run_backtest` (`baseline` key holds
    `"LightGBM"`/`"NBGLM"` here instead of `"B0"`.."B4"`), so
    `reports/models/backtest_metrics.json` can be concatenated directly
    against `reports/baselines/backtest_metrics.json` for the docs/00-
    problem-statement.md §9 comparison table.

    Runs every fold x category unit inside this one process/connection —
    fine at synthetic-test scale (`tests/test_models_model_backtest.py`),
    but the real `data/warehouse.duckdb` run must use
    `run_model_backtest_isolated` instead: this function's shared-process
    execution is exactly the shape that caused the 2026-08-04 OOM
    incident that function's docstring documents.

    `nb_glm_sample_size`/`nb_glm_random_state` default to `None`
    (no subsampling) — existing/synthetic-scale callers of this function
    are far smaller than any real threshold and keep their prior
    behavior unchanged; the real run passes `conf/models.yml`'s
    evidence-based value (`nb_glm.fit_nb_glm`'s docstring, 2026-08-05
    OOM incident).
    """
    results = []
    for fold in folds:
        for category in categories:
            logger.info(
                "fold %d/%d category=%s: fitting LightGBM + NB GLM",
                fold.fold_id,
                len(folds),
                category or "total",
            )
            results.extend(
                _evaluate_fold_category(
                    conn,
                    lgbm_study,
                    fold,
                    category,
                    k_percents,
                    calibration_deciles,
                    nb_glm_sample_size,
                    nb_glm_random_state,
                )
            )
    return results


def _fold_category_worker(
    lgbm_params: dict,
    lgbm_n_estimators: int,
    fold: Fold,
    category: str | None,
    k_percents: list[float],
    calibration_deciles: int,
    nb_glm_sample_size: int | None,
    nb_glm_random_state: int | None,
) -> list[dict]:
    """Entry point for `run_model_backtest_isolated`'s subprocess pool —
    module-level (not a closure/lambda) because `multiprocessing`'s
    `"spawn"` start method pickles the target by import path, not by
    value. Opens its own read-only connection (safe: multiple read-only
    DuckDB connections to the same file coexist fine, only a
    read_only=False writer is exclusive — `src/common/io.py`'s
    docstring) and reconstructs a duck-typed stand-in for the real
    `optuna.Study` from the two plain values the caller extracted before
    spawning — see `run_model_backtest_isolated`'s docstring for why the
    real `Study` itself is never sent across the process boundary.
    """
    fake_study = SimpleNamespace(
        best_params=lgbm_params,
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [lgbm_n_estimators]}),
    )
    conn = open_warehouse_connection(read_only=True)
    try:
        return _evaluate_fold_category(
            conn,
            fake_study,
            fold,
            category,
            k_percents,
            calibration_deciles,
            nb_glm_sample_size,
            nb_glm_random_state,
        )
    finally:
        conn.close()


def run_model_backtest_isolated(
    folds: list[Fold],
    lgbm_study: optuna.Study,
    k_percents: list[float],
    calibration_deciles: int,
    categories: list[str | None] = _CATEGORIES,
    nb_glm_sample_size: int | None = None,
    nb_glm_random_state: int | None = None,
) -> list[dict]:
    """Same output as `run_model_backtest`, but runs each (fold,
    category) unit in its own freshly-spawned subprocess instead of one
    shared connection/process for the whole backtest. This is the
    function the real `data/warehouse.duckdb` run
    (`main()`) actually calls.

    Why (2026-08-04 real-data OOM incident): a single long-lived process
    running all 12 folds x 4 categories x 2 models sequentially does not
    release memory between iterations — `del`-ing Python objects and
    closing/reopening DuckDB queries does not return freed heap pages to
    the OS (both the CPython allocator and DuckDB's own buffer manager
    retain arenas), so peak RSS climbed monotonically fold over fold.
    Combined with the outer backtest's *expanding* training window (fold
    1's ~1.09M rows growing to fold 12's ~1.59M), the first attempt at
    this real run was OOM-killed within ~100s of starting the very first
    fold, at the tail end of a `MemoryMax=10G` systemd scope cap.
    Diagnosed with isolated, memory-capped subprocess measurements
    (`systemd-run --scope`, same methodology as Phase 3 round-17's OOM
    diagnosis): fold 12's LightGBM fit *alone* still peaked above a 13G
    cap. Two independent fixes landed together, not one: (1)
    `src/models/train/dataset.py`'s `_select_rows` now casts feature
    columns to float32 (measured: fold 12 dropped from OOM-at->13GB to a
    6.35GB peak); (2) this function — process-per-(fold, category)
    isolation, so nothing can accumulate across the 48 iterations
    regardless of any future growth in `X`'s size or column count. The
    float32 change alone was sufficient in the measurement that produced
    it, but isolation is kept as defense-in-depth (the same principle as
    `src/features/build.py`'s write-through fix, Phase 3 round 17) rather
    than trusting a single fix against a resource ceiling this tight
    (14GB total system RAM).

    `lgbm_study` is never sent across the process boundary — an
    `optuna.Study`'s internals are not guaranteed pickle-safe under
    `multiprocessing`'s `"spawn"` start method. Only its two actually-
    used, plain values (`study.best_params`,
    `lgbm_poisson.select_final_n_estimators(study)`) are extracted here,
    once, and passed to every worker, which reconstructs a duck-typed
    `SimpleNamespace` stand-in (`_fold_category_worker`) — not a new
    contract, the same one `lgbm_poisson.fit_final`'s existing tests
    already exercise.

    A fresh `ProcessPoolExecutor(max_workers=1)` is opened and closed
    **per unit of work** (not one pool reused for all 48) — reusing a
    pool would put every task in the same long-lived worker process,
    which is exactly the accumulation this function exists to avoid.
    `BrokenProcessPool` (raised by `future.result()` if the worker died,
    e.g. OOM-killed) is re-raised as a clear `RuntimeError` naming the
    failing fold/category instead of a generic pool-broken message.

    `nb_glm_sample_size`/`nb_glm_random_state` (2026-08-05 OOM incident,
    a *second*, independent fix layered on top of the two above): even
    with process isolation and float32 features, `NegativeBinomial`'s
    MLE on fold 12's full ~1.59M-row window alone still exceeded a 13G
    cap within ~13s (`src/models/train/nb_glm.py`'s `fit_nb_glm`
    docstring has the full calibration evidence). `main()` passes
    `conf/models.yml`'s evidence-based `nb_glm_sample_size` (200,000)
    and `conf/base.yml`'s `random_seed` through to every worker — NB GLM
    trains on a random subsample while LightGBM trains on the full
    window, an intentional, explicitly-reported asymmetry (see
    `fit_nb_glm`'s docstring's "Report-writing note").
    """
    lgbm_params = dict(lgbm_study.best_params)
    lgbm_n_estimators = lp.select_final_n_estimators(lgbm_study)
    ctx = mp.get_context("spawn")

    total_units = len(folds) * len(categories)
    done = 0
    results: list[dict] = []
    for fold in folds:
        for category in categories:
            logger.info(
                "fold %d/%d category=%s: fitting LightGBM + NB GLM (isolated subprocess)",
                fold.fold_id,
                len(folds),
                category or "total",
            )
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as executor:
                future = executor.submit(
                    _fold_category_worker,
                    lgbm_params,
                    lgbm_n_estimators,
                    fold,
                    category,
                    k_percents,
                    calibration_deciles,
                    nb_glm_sample_size,
                    nb_glm_random_state,
                )
                try:
                    rows = future.result()
                except BrokenProcessPool as exc:
                    raise RuntimeError(
                        f"subprocess for fold {fold.fold_id} category={category!r} "
                        "died (likely OOM-killed) before returning results"
                    ) from exc
            results.extend(rows)
            done += 1
            logger.info("%d/%d fold x category units done", done, total_units)
    return results


def main() -> None:
    """Real run entrypoint (docs/01-plan.md Phase 5, same pattern as
    Phase 4's evaluate/backtest.py main()): runs the ADR-007 Optuna
    search once (category=total), then the outer 2023 backtest for both
    models across all four categories, and writes reports/models/
    backtest_metrics.json — same list-of-dicts shape as Phase 4's
    reports/baselines/backtest_metrics.json (no metadata wrapper, same
    convention that file already established), so the two can be
    concatenated directly for the §9 comparison table.

    The search runs in this process/connection (never showed the
    accumulation problem `run_model_backtest_isolated`'s docstring
    documents — its inner-CV folds are much smaller than the outer
    2023 backtest's, and 30 trials measured a stable ~3-4GB peak on the
    real run). The connection is closed before the backtest phase starts
    — `run_model_backtest_isolated` opens its own per-subprocess
    connections, this one is no longer needed and would just sit on
    memory for no reason during what can be a multi-hour phase.

    Also writes `reports/models/lgbm_tuned_params.json` (`study.
    best_params` + `select_final_n_estimators(study)`) — the actual
    tuned hyperparameter values were previously never persisted anywhere
    (only `best_value`/trial number reached the README), so any future
    consumer that needs this exact tuned LightGBM (ADR-008's fairness
    audit row-level prediction capture is the first; not the last) would
    otherwise have to re-run the full ~3.6h Optuna search from scratch.
    Purely additive — does not change `backtest_metrics.json`'s shape or
    any existing behavior.
    """
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    baselines_config = load_config("baselines")
    models_config = load_config("models")
    base_config = load_config("base")
    train_start = date.fromisoformat(baselines_config["train_start"])
    k_percents = baselines_config["hit_rate_k_percents"]
    calibration_deciles = baselines_config["calibration_deciles"]
    nb_glm_sample_size = models_config["nb_glm_sample_size"]
    nb_glm_random_state = base_config["random_seed"]

    conn = open_warehouse_connection(read_only=True)
    try:
        logger.info("ADR-007 Optuna search starting (category=total)")
        study = lp.run_search(conn, category=None)
        logger.info(
            "Optuna search done: best_value=%.4f best_params=%s",
            study.best_value,
            study.best_params,
        )
    finally:
        conn.close()

    reports_dir = REPO_ROOT / "reports" / "models"
    reports_dir.mkdir(parents=True, exist_ok=True)
    tuned_params = {
        "best_params": study.best_params,
        "n_estimators": lp.select_final_n_estimators(study),
        "best_value": study.best_value,
    }
    with (reports_dir / "lgbm_tuned_params.json").open("w") as f:
        json.dump(tuned_params, f, indent=2, default=str)
    logger.info("wrote %s", reports_dir / "lgbm_tuned_params.json")

    folds = generate_folds(train_start, backtest_year=baselines_config["backtest_year"])
    logger.info(
        "outer 2023 backtest starting: %d folds x %d categories (isolated subprocesses)",
        len(folds),
        len(_CATEGORIES),
    )
    results = run_model_backtest_isolated(
        folds,
        study,
        k_percents,
        calibration_deciles,
        nb_glm_sample_size=nb_glm_sample_size,
        nb_glm_random_state=nb_glm_random_state,
    )

    with (reports_dir / "backtest_metrics.json").open("w") as f:
        json.dump(results, f, indent=2, default=str)
    logger.info("wrote %s", reports_dir / "backtest_metrics.json")


if __name__ == "__main__":
    main()
