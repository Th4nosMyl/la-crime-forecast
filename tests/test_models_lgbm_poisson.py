"""src/models/train/lgbm_poisson.py — synthetic, tiny in-memory DuckDB
fixture (tests/ convention: no real data, no network). Only enough rows
for LightGBM to actually fit, not a realistic dataset — the real
calibration/search run against data/warehouse.duckdb is a separate,
manual step (ADR-007 §"Αριθμός trials"), not covered by this test file.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import optuna
import pandas as pd

from src.models.evaluate.backtest import Fold
from src.models.train import lgbm_poisson as lp
from tests._baseline_fixtures import make_conn

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _synthetic_conn():
    dates = pd.date_range("2020-12-25", "2021-01-15", freq="D").date
    cells = ["cell_0", "cell_1"]
    rows = [(c, d) for d in dates for c in cells]
    n = len(rows)
    features = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "lag_1_total": [float(i % 5) for i in range(n)],
            "roll_mean_28_total": [float(i % 3) + 0.5 for i in range(n)],
            "base_rate_total": [0.02] * n,
            "category_entropy": [0.7] * n,
            "fourier_weekly_sin_1": [0.1 * (i % 7) for i in range(n)],
        }
    )
    panel = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "y_violent": [i % 2 for i in range(n)],
            "y_property": [i % 3 for i in range(n)],
            "y_vehicle": [i % 2 for i in range(n)],
            "y_total": [(i % 2) + (i % 3) for i in range(n)],
        }
    )
    return make_conn(
        date(2020, 12, 25), date(2021, 1, 15), [], feature_rows=features, panel_rows=panel
    )


def _one_fold() -> Fold:
    return Fold(
        fold_id=1,
        train_start=date(2020, 12, 30),
        train_end=date(2020, 12, 31),
        eval_start=date(2021, 1, 1),
        eval_end=date(2021, 1, 15),
    )


def test_suggest_params_returns_fixed_objective_and_all_search_dims():
    study = optuna.create_study()
    trial = study.ask()
    params = lp._suggest_params(trial)

    assert params["objective"] == "poisson"
    for key in (
        "num_leaves",
        "max_depth",
        "learning_rate",
        "min_child_samples",
        "subsample",
        "colsample_bytree",
        "reg_alpha",
        "reg_lambda",
    ):
        assert key in params


def test_objective_returns_float_and_records_best_iterations():
    conn = _synthetic_conn()
    study = optuna.create_study(direction="minimize")
    study.optimize(
        lambda trial: lp.objective(trial, conn, [_one_fold()], category=None), n_trials=1
    )
    conn.close()

    assert isinstance(study.best_value, float)
    assert "best_iterations" in study.best_trial.user_attrs
    assert len(study.best_trial.user_attrs["best_iterations"]) == 1
    assert study.best_trial.user_attrs["best_iterations"][0] >= 1


def test_select_final_n_estimators_averages_best_iterations():
    fake_study = SimpleNamespace(
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [10, 20, 30]})
    )
    assert lp.select_final_n_estimators(fake_study) == 20


def test_fit_final_uses_best_params_and_selected_n_estimators():
    conn = _synthetic_conn()
    # best_params deliberately mirrors what optuna.Study.best_params would
    # actually contain: every trial.suggest_* key from _suggest_params
    # (including "subsample", which IS suggested), but never the fixed
    # "subsample_freq"/"objective"/"verbosity" entries — those never go
    # through trial.suggest_*.
    fake_study = SimpleNamespace(
        best_params={
            "num_leaves": 15,
            "max_depth": 3,
            "learning_rate": 0.2,
            "min_child_samples": 20,
            "subsample": 0.7,
            "colsample_bytree": 0.9,
            "reg_alpha": 0.01,
            "reg_lambda": 0.01,
        },
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [5, 7]}),
    )
    model = lp.fit_final(conn, fake_study, date(2020, 12, 30), date(2021, 1, 15), category=None)
    conn.close()

    assert model.n_estimators == 6
    assert model.objective == "poisson"
    # Regression test (review finding): fit_final must not silently drop
    # subsample_freq — LightGBM's bagging_freq defaults to 0, which
    # disables bagging outright regardless of `subsample`'s value.
    assert model.get_params()["subsample_freq"] == 1
    assert model.get_params()["subsample"] == 0.7


def test_calibrate_single_fit_seconds_returns_positive_wall_clock():
    conn = _synthetic_conn()
    seconds = lp.calibrate_single_fit_seconds(
        conn, category=None, train_start=date(2020, 12, 30), train_end=date(2021, 1, 15)
    )
    conn.close()

    assert seconds > 0
