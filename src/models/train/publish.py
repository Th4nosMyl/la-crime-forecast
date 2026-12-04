"""MLflow logging/registration for the production LightGBM-Poisson fit
(docs/01-plan.md Phase 6, ADR-009). This module never fits or searches a
model itself — `flows/pipeline.py`'s retrain task owns the `fit_final`
call and passes the resulting model in; this module only logs/registers
it.

Historical-metrics framing (ADR-009, reviewed decision): the production
fit uses `PRODUCTION_TRAIN_END` (2023-12-31, ADR-003's fixed usable data
cutoff) — a window no 2023 rolling-origin backtest fold ever reaches
(every fold's `train_end` falls before its own eval month inside 2023).
The already-committed §9 backtest metrics (`reports/models/
backtest_metrics.json`/`calibration_summary.json`) therefore describe the
same tuned hyperparameters evaluated on 12 *different* fit windows, not
this specific production fit. They are logged here under an explicit
`historical_backtest_` prefix, with an MLflow run tag/note, so they are
never mistaken for a fresh held-out evaluation of this run's own model —
no such evaluation exists (no data survives past the usable cutoff to
hold out).
"""

from __future__ import annotations

import json
import logging
import subprocess
from collections.abc import Callable
from datetime import date
from typing import Any

import lightgbm as lgb
import mlflow
import mlflow.sklearn

from src.common.config import REPO_ROOT, load_config

logger = logging.getLogger(__name__)

# ADR-003 "Usable data cutoff | 2023-12-31 — αμετάβλητο". The production
# fit's train_end — deliberately NOT any backtest fold's train_end (see
# module docstring).
PRODUCTION_TRAIN_END = date(2023, 12, 31)

_REPORTS_MODELS_DIR = REPO_ROOT / "reports" / "models"


def _git_sha() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def load_tuned_params() -> tuple[dict, int]:
    """`reports/models/lgbm_tuned_params.json`'s `best_params`/
    `n_estimators` — the one Optuna search ADR-007 §"Search scope" already
    committed (`category=None`/total only). Never re-runs `run_search()`
    (a ~3.6h job, out of scope for an orchestration run — ADR-007
    §"Αριθμός trials")."""
    path = _REPORTS_MODELS_DIR / "lgbm_tuned_params.json"
    with path.open() as f:
        tuned = json.load(f)
    return tuned["best_params"], tuned["n_estimators"]


def _load_historical_backtest_metrics(category: str | None) -> dict:
    """Already-committed §9 LightGBM backtest numbers for this category,
    read as-is — never recomputed here (see module docstring for why
    these are historical, not this run's own validation)."""
    category_label = category or "total"

    with (_REPORTS_MODELS_DIR / "backtest_metrics.json").open() as f:
        backtest_rows = json.load(f)
    lgbm_rows = [
        row
        for row in backtest_rows
        if row["model"] == "LightGBM" and row["category"] == category_label
    ]
    if not lgbm_rows:
        raise ValueError(f"No LightGBM backtest rows found for category={category_label!r}")

    mean_deviance = sum(row["mean_poisson_deviance"] for row in lgbm_rows) / len(lgbm_rows)
    mean_pai_5 = sum(row["pai"]["5"] for row in lgbm_rows) / len(lgbm_rows)

    with (_REPORTS_MODELS_DIR / "calibration_summary.json").open() as f:
        calibration = json.load(f)
    systematic_bias = calibration["by_model_category"][f"LightGBM/{category_label}"][
        "systematic_high_decile_bias"
    ]

    return {
        "historical_backtest_mean_poisson_deviance": mean_deviance,
        "historical_backtest_pai_at_5": mean_pai_5,
        "historical_backtest_n_folds": len(lgbm_rows),
        "historical_backtest_systematic_high_decile_bias": systematic_bias,
    }


def log_and_register(
    model: lgb.LGBMRegressor,
    category: str | None,
    train_start: date,
    train_end: date,
    params: dict,
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
    git_sha_fn: Callable[[], str] = _git_sha,
) -> str:
    """Logs one production fit to MLflow (local file backend,
    `conf/orchestration.yml`) and registers it under
    `lgbm_poisson_<category>`. Returns the registered model's URI.

    `model` must be exactly the object `lgbm_poisson.fit_final(...)`
    returned for this `(train_start, train_end, category)` — no other
    artifact (e.g. a per-fold `model_backtest.py` refit) is ever
    registered here. `mlflow.sklearn.log_model`, not `mlflow.lightgbm`:
    `fit_final` returns the sklearn wrapper (`lgb.LGBMRegressor`), not a
    native `Booster` (ADR-009) — Phase 7's serving path must load with
    `mlflow.sklearn.load_model`/`mlflow.pyfunc.load_model`, not
    `mlflow.lightgbm.load_model`.

    `load_config_fn`/`git_sha_fn`: injectable for tests (same pattern as
    `ingestion/run_ingest.py`'s `main()`) — a test points
    `mlflow_tracking_uri` at a tmp dir and stubs the git call, with no
    real REPO_ROOT git state or config file needed.
    """
    category_label = category or "total"
    registered_name = f"lgbm_poisson_{category_label}"

    orchestration_config = load_config_fn("orchestration")
    # REPO_ROOT / an already-absolute path (e.g. a test's tmp_path)
    # collapses to that absolute path unchanged — Path's own join
    # semantics, same trick warehouse/run_dbt.py's build_dbt_env relies on
    # for warehouse_path.
    db_path = REPO_ROOT / orchestration_config["mlflow_tracking_db"]
    db_path.parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db_path}")
    mlflow.set_experiment(orchestration_config["mlflow_experiment_name"])

    historical_metrics = _load_historical_backtest_metrics(category)

    with mlflow.start_run(run_name=f"retrain_{category_label}") as run:
        mlflow.set_tags(
            {
                "evaluation_type": "historical_backtest_reference",
                "git_sha": git_sha_fn(),
                "category": category_label,
                "historical_backtest_systematic_high_decile_bias": str(
                    historical_metrics["historical_backtest_systematic_high_decile_bias"]
                ),
                "note": (
                    "historical_backtest_* metrics are the ADR-007/§9 12-fold "
                    "2023 backtest of these same tuned hyperparameters, NOT a "
                    "held-out evaluation of this specific fit: train_end="
                    f"{train_end.isoformat()} is the ADR-003 usable-data cutoff "
                    "that no backtest fold's train_end ever reaches, and no "
                    "data survives past it to hold out. This run logs no fresh "
                    "validation metric of its own."
                ),
            }
        )
        mlflow.log_params(
            {
                **params,
                "category": category_label,
                "train_start": str(train_start),
                "train_end": str(train_end),
            }
        )
        mlflow.log_metrics(
            {
                "historical_backtest_mean_poisson_deviance": historical_metrics[
                    "historical_backtest_mean_poisson_deviance"
                ],
                "historical_backtest_pai_at_5": historical_metrics["historical_backtest_pai_at_5"],
                "historical_backtest_n_folds": historical_metrics["historical_backtest_n_folds"],
            }
        )
        model_info = mlflow.sklearn.log_model(
            model,
            name="model",
            registered_model_name=registered_name,
            # cloudpickle, not skops (mlflow.sklearn.log_model's current
            # default): skops' default trusted-type allowlist doesn't
            # include LightGBM's own types (collections.OrderedDict,
            # lightgbm.basic.Booster, lightgbm.sklearn.LGBMRegressor —
            # discovered as a hard MlflowException during implementation),
            # and maintaining a hand-picked trusted-types list that has to
            # track LightGBM's internals across versions is worse than
            # just using cloudpickle here: this module only ever
            # deserializes models it produced itself (its own `fit_final`
            # output), never an untrusted third-party artifact, so skops'
            # threat model (safe loading of externally-sourced models)
            # does not apply.
            serialization_format="cloudpickle",
        )

    logger.info(
        "Registered %s from MLflow run %s (%s)",
        registered_name,
        run.info.run_id,
        model_info.model_uri,
    )
    return model_info.model_uri
