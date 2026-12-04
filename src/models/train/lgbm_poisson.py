"""LightGBM-Poisson (docs/00-problem-statement.md §7, primary model),
Optuna-tuned per ADR-007 (docs/decisions/ADR-007-optuna-search-space.md)
— search space, sampler, pruner, objective, and the inner-CV fold range
here match that ADR exactly; this module does not introduce any tuning
decision the ADR doesn't already document.

Two distinct fold ranges exist side by side in Phase 5, both built from
the one `generate_folds` mechanism (src/models/evaluate/backtest.py,
generalized for this reuse): the
Optuna inner-CV folds here (`_INNER_CV_MONTH_RANGE`, 2022-05..2022-12,
strictly inside the train window) and the Phase 4/5 2023 backtest folds
(`src/models/evaluate/model_backtest.py`, not yet written). Never mixed:
the backtest year is only ever touched once, at the very end, by
`docs/00-problem-statement.md`'s "test set touched once" rule.
"""

from __future__ import annotations

import time
from datetime import date

import duckdb
import lightgbm as lgb
import numpy as np
import optuna

from src.common.config import load_config
from src.models.evaluate.backtest import Fold, generate_folds
from src.models.evaluate.metrics import mean_poisson_deviance
from src.models.train.dataset import build_train_matrix

# ADR-007 §"Objective συνάρτηση": inner-CV strictly inside the train
# window, never the 2023 backtest year. 8 months (2022-05..2022-12), not
# the full 24-month train window — reduced from an original 24-fold
# design after the real calibration run on data/warehouse.duckdb showed
# 24 folds/trial made even the ADR-007 floor of 30 trials cost ~11.8
# hours locally (58.9s/fit measured, no GPU). The most recent 8 months
# are kept (not the earliest 8) because they are chronologically closest
# to the 2023 backtest/serving regime this model is actually tuned for —
# hyperparameter *ranking* across trials does not need the same fold
# count as the final evaluation backtest to be useful (unlike the Phase
# 4/5 backtest itself, which keeps its full 12 folds unchanged). See
# ADR-007 §"Αριθμός trials" for the full numeric justification.
_INNER_CV_MONTH_RANGE = (2022, 5, 2022, 12)

# ADR-007 §"Search space": early stopping bounds, not part of the
# Optuna-suggested space itself.
_N_ESTIMATORS_MAX = 2000
_EARLY_STOPPING_ROUNDS = 50

# Fixed (non-suggested) LightGBM params — ADR-007 §"Search space":
# "objective='poisson' είναι σταθερό, όχι μέρος του search space".
# `subsample_freq` is likewise fixed (paired with the *suggested*
# `subsample` to actually enable bagging — LightGBM's bagging_freq
# defaults to 0, which silently disables bagging regardless of
# `subsample`'s value), not itself a `trial.suggest_*` call, so it never
# appears in `study.best_params`. One dict, used by both `_suggest_params`
# (search time) and `fit_final` (final fit) — review found this literal
# duplicated between the two call sites, with `fit_final` missing
# `subsample_freq`, silently disabling bagging in the production model
# that Optuna tuned *with* bagging enabled. Single source now, so the two
# call sites cannot drift apart again.
_FIXED_PARAMS = {"objective": "poisson", "verbosity": -1, "subsample_freq": 1}


def _suggest_params(trial: optuna.Trial) -> dict:
    """ADR-007 §"Search space" table, one `trial.suggest_*` call per row,
    same bounds, plus `_FIXED_PARAMS` (not suggested).
    """
    return {
        **_FIXED_PARAMS,
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 12),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }


def _inner_cv_folds(conn: duckdb.DuckDBPyConnection) -> list[Fold]:
    """The one set of Optuna inner-CV folds — `train_start` is the
    ADR-006-adjusted Phase 4/5 config value (`conf/baselines.yml`, same
    literal every baseline already reads), `month_range` is ADR-007's
    2022-05..2022-12, 8 folds (`_INNER_CV_MONTH_RANGE` above), never the
    `backtest_year` path.
    """
    baselines_config = load_config("baselines")
    train_start = date.fromisoformat(baselines_config["train_start"])
    return generate_folds(train_start, month_range=_INNER_CV_MONTH_RANGE)


def objective(
    trial: optuna.Trial,
    conn: duckdb.DuckDBPyConnection,
    inner_folds: list[Fold],
    category: str | None,
) -> float:
    """ADR-007 §"Objective συνάρτηση": mean Poisson deviance, averaged
    over `inner_folds`, one fit per fold with the same trial-suggested
    hyperparameters (re-**fit** per fold, not re-**compute** of
    `features_cell_day`'s already as-of-correct columns — same as
    `model_backtest.py`'s outer loop will do).

    Early stopping's `eval_set` is the same fold's held-out rows that the
    returned deviance is then scored on — standard LightGBM practice, not
    leakage (`X_eval`/`y_eval` never enter `X_train`/`y_train`), but
    documented explicitly since it does let the fold's own eval data pick
    the boosting round count, not just score a fixed one. Each fold's
    `best_iteration_` is recorded via `trial.set_user_attr` so
    `select_final_n_estimators` can turn tuned-per-fold iteration counts
    into one fixed `n_estimators` for `fit_final`'s single, full-window
    fit (no held-out set is available for early stopping in that fit).
    """
    params = _suggest_params(trial)
    deviances = []
    best_iterations = []
    for fold in inner_folds:
        X_train, y_train = build_train_matrix(conn, fold.train_start, fold.train_end, category)
        X_eval, y_eval = build_train_matrix(conn, fold.eval_start, fold.eval_end, category)

        model = lgb.LGBMRegressor(n_estimators=_N_ESTIMATORS_MAX, **params)
        model.fit(
            X_train,
            y_train,
            eval_X=X_eval,
            eval_y=y_eval,
            eval_metric="poisson",
            callbacks=[lgb.early_stopping(_EARLY_STOPPING_ROUNDS, verbose=False)],
        )
        pred = model.predict(X_eval)
        deviances.append(mean_poisson_deviance(y_eval.to_numpy(), pred))
        best_iterations.append(model.best_iteration_)

    trial.set_user_attr("best_iterations", best_iterations)
    return float(np.mean(deviances))


def run_search(conn: duckdb.DuckDBPyConnection, category: str | None) -> optuna.Study:
    """ADR-007 §"Sampler"/§"Pruning"/§"Αριθμός trials": TPE with the
    config `random_seed` (not a hardcoded literal), `NopPruner`,
    `n_trials` read from `conf/models.yml` (pinned there only after the
    real calibration measurement — `calibrate_single_fit_seconds` below —
    not guessed here).
    """
    base_config = load_config("base")
    models_config = load_config("models")
    inner_folds = _inner_cv_folds(conn)

    sampler = optuna.samplers.TPESampler(seed=base_config["random_seed"])
    study = optuna.create_study(
        direction="minimize", sampler=sampler, pruner=optuna.pruners.NopPruner()
    )
    study.optimize(
        lambda trial: objective(trial, conn, inner_folds, category),
        n_trials=models_config["optuna_n_trials"],
    )
    return study


def select_final_n_estimators(study: optuna.Study) -> int:
    """Mean of the best trial's per-fold `best_iteration_` values
    (`objective`'s `trial.set_user_attr("best_iterations", ...)`),
    rounded — the fixed `n_estimators` `fit_final` uses for its single
    full-window fit, since that fit has no held-out eval_set of its own
    for early stopping to run against.
    """
    return int(round(float(np.mean(study.best_trial.user_attrs["best_iterations"]))))


def fit_final(
    conn: duckdb.DuckDBPyConnection,
    study: optuna.Study,
    train_start: date,
    train_end: date,
    category: str | None,
) -> lgb.LGBMRegressor:
    """One fit over [effective_train_start(train_start), train_end]
    (ADR-006, applied inside `build_train_matrix` — not reapplied here)
    with `study.best_params` and `select_final_n_estimators(study)`. This
    is the model `model_backtest.py` re-fits per outer (2023 backtest)
    fold and the one MLflow logs as the registered model.

    `category` here selects which target column `build_train_matrix`
    reads (y_total/y_violent/y_property/y_vehicle) — it does **not**
    have to match the category `study` was tuned on. ADR-007 §"Search
    scope" (2026-08-04): the Optuna search runs once, for
    `category=None` (y_total) only — `model_backtest.py` calls
    `fit_final` with that one `total`-tuned `study` for every category's
    backtest fold, varying only `category` (hence `y`), never
    re-searching hyperparameters per category. ~4x cheaper than a
    per-category search; revisit if the backtest shows total-tuned
    hyperparameters generalizing poorly to a specific category (same
    ADR-007 section).

    `_FIXED_PARAMS` (not `study.best_params`) is the source for
    `objective`/`verbosity`/`subsample_freq` — `study.best_params` only
    ever contains keys that went through `trial.suggest_*` in
    `_suggest_params`, so a fixed param re-declared only there would
    silently vanish from every `fit_final` call (review finding: this is
    exactly what happened to `subsample_freq` before this fix).
    """
    X, y = build_train_matrix(conn, train_start, train_end, category)
    params = {**_FIXED_PARAMS, **study.best_params}
    model = lgb.LGBMRegressor(n_estimators=select_final_n_estimators(study), **params)
    model.fit(X, y)
    return model


def calibrate_single_fit_seconds(
    conn: duckdb.DuckDBPyConnection,
    category: str | None,
    train_start: date,
    train_end: date,
) -> float:
    """ADR-007 §"Αριθμός trials", step 1: wall-clock of **one** LightGBM
    fit over the full (ADR-006-adjusted) train window, fixed mid-range
    hyperparameters (no CV, no early stopping — a single plain fit, the
    cheapest realistic lower bound the calibration formula scales from).
    Not part of `run_search`'s hot path — called once, manually, to
    produce the numbers that get pinned into `conf/models.yml` (ADR-007:
    "καταγράφεται ... μετά την πρώτη πραγματική calibration μέτρηση").
    """
    X, y = build_train_matrix(conn, train_start, train_end, category)
    mid_params = {
        "objective": "poisson",
        "verbosity": -1,
        "num_leaves": 63,
        "max_depth": 7,
        "learning_rate": 0.1,
        "min_child_samples": 40,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.01,
        "reg_lambda": 0.01,
        "n_estimators": 500,
    }
    start = time.perf_counter()
    lgb.LGBMRegressor(**mid_params).fit(X, y)
    return time.perf_counter() - start
