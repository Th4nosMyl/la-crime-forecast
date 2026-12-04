"""Tests for src.models.train.publish. No real REPO_ROOT git state, no
real conf/orchestration.yml, no real reports/models/*.json — every
dependency is injected or monkeypatched, mlflow itself points at a
tmp_path local file backend (real mlflow-skinny run, no network).
"""

from __future__ import annotations

import json
from datetime import date

import lightgbm as lgb
import mlflow
import numpy as np
import pytest

from src.models.train import publish


def _write_reports(tmp_path, category_label: str = "total"):
    backtest_rows = [
        {
            "model": "LightGBM",
            "category": category_label,
            "fold_id": i,
            "mean_poisson_deviance": 0.7 + 0.01 * i,
            "pai": {"5": 5.0 + 0.1 * i},
        }
        for i in range(1, 4)
    ]
    backtest_rows.append(
        {
            "model": "NBGLM",
            "category": category_label,
            "fold_id": 1,
            "mean_poisson_deviance": 1.5,
            "pai": {"5": 2.0},
        }
    )
    (tmp_path / "backtest_metrics.json").write_text(json.dumps(backtest_rows))

    calibration = {
        "by_model_category": {
            f"LightGBM/{category_label}": {"systematic_high_decile_bias": False},
        }
    }
    (tmp_path / "calibration_summary.json").write_text(json.dumps(calibration))

    tuned = {
        "best_params": {"num_leaves": 15, "max_depth": 3, "learning_rate": 0.1},
        "n_estimators": 50,
        "best_value": 0.71,
    }
    (tmp_path / "lgbm_tuned_params.json").write_text(json.dumps(tuned))
    return backtest_rows


# --- load_tuned_params / _load_historical_backtest_metrics -----------------


def test_load_tuned_params_reads_best_params_and_n_estimators(tmp_path, monkeypatch):
    _write_reports(tmp_path)
    monkeypatch.setattr(publish, "_REPORTS_MODELS_DIR", tmp_path)

    params, n_estimators = publish.load_tuned_params()

    assert params == {"num_leaves": 15, "max_depth": 3, "learning_rate": 0.1}
    assert n_estimators == 50


def test_historical_backtest_metrics_averages_only_lightgbm_rows(tmp_path, monkeypatch):
    _write_reports(tmp_path)
    monkeypatch.setattr(publish, "_REPORTS_MODELS_DIR", tmp_path)

    metrics = publish._load_historical_backtest_metrics(category=None)

    # LightGBM rows only: deviance 0.71, 0.72, 0.73 -> mean 0.72; pai 5.1, 5.2, 5.3 -> mean 5.2
    assert metrics["historical_backtest_mean_poisson_deviance"] == pytest.approx(0.72)
    assert metrics["historical_backtest_pai_at_5"] == pytest.approx(5.2)
    assert metrics["historical_backtest_n_folds"] == 3
    assert metrics["historical_backtest_systematic_high_decile_bias"] is False


def test_historical_backtest_metrics_raises_when_category_missing(tmp_path, monkeypatch):
    _write_reports(tmp_path, category_label="total")
    monkeypatch.setattr(publish, "_REPORTS_MODELS_DIR", tmp_path)

    with pytest.raises(ValueError, match="violent"):
        publish._load_historical_backtest_metrics(category="violent")


# --- log_and_register --------------------------------------------------------


def _fake_model():
    X = np.array([[0.0, 1.0], [1.0, 2.0], [2.0, 0.5], [3.0, 1.5]])
    y = np.array([0.1, 0.5, 0.3, 0.8])
    model = lgb.LGBMRegressor(n_estimators=5, num_leaves=3, min_child_samples=1, verbosity=-1)
    model.fit(X, y)
    return model


def test_log_and_register_writes_run_and_returns_model_uri(tmp_path, monkeypatch):
    _write_reports(tmp_path)
    monkeypatch.setattr(publish, "_REPORTS_MODELS_DIR", tmp_path)

    db_path = tmp_path / "mlflow" / "mlflow.db"

    def fake_load_config(name: str) -> dict:
        assert name == "orchestration"
        return {
            "mlflow_tracking_db": str(db_path),
            "mlflow_experiment_name": "test_experiment",
        }

    # Pre-create the experiment with an explicit tmp_path artifact_location
    # before log_and_register's own mlflow.set_experiment() call. Without
    # this, set_experiment() creates a brand-new experiment on this tmp
    # sqlite DB with MLflow's default artifact location — a relative
    # ./mlruns/<experiment_id> resolved against the real process CWD, not
    # tmp_path — which leaks a real, orphaned artifact dir into this
    # repo's actual mlruns/ on every test run (src/models/train/publish.py
    # itself is correct/intentional here per ADR-009; this is a test-only
    # fix). set_experiment() matches by name and reuses an existing
    # experiment's artifact location instead of creating a new one, so
    # pre-creating it here redirects the artifact under tmp_path.
    db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.create_experiment("test_experiment", artifact_location=str(tmp_path / "mlruns"))

    model_uri = publish.log_and_register(
        _fake_model(),
        category=None,
        train_start=date(2020, 1, 1),
        train_end=date(2023, 12, 31),
        params={"num_leaves": 15},
        load_config_fn=fake_load_config,
        git_sha_fn=lambda: "deadbeef",
    )

    assert model_uri.startswith("runs:/") or model_uri.startswith("models:/")
    assert db_path.exists()


def test_log_and_register_uses_production_train_end_constant():
    """ADR-009: the production fit's train_end is the ADR-003 usable-data
    cutoff, never a backtest fold's train_end."""
    assert publish.PRODUCTION_TRAIN_END == date(2023, 12, 31)
