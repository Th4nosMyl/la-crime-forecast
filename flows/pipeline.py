"""Prefect orchestration flow (docs/01-plan.md Phase 6, ADR-009):
ingest -> dbt build -> features -> retrain -> publish, one flow, manually/
on-demand triggered — no automatic cron schedule (ADR-009: the source
dataset is frozen, ADR-003 §"Data provenance and discontinuity", so a
recurring ingest schedule has no real caller).

Each task is a thin wrapper around an already-existing, already-tested
entrypoint (`ingestion/run_ingest.py`, `warehouse/run_dbt.py`,
`src/features/build.py`, `src/models/train/lgbm_poisson.py` +
`src/models/train/publish.py`) — no pipeline logic is duplicated here.
Every task takes its real dependency as an injectable default (same
pattern as those modules' own `main()` functions) so tests can call
`<task>.fn(...)` with fakes, no real DB/network/MLflow required.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from types import SimpleNamespace
from typing import Any

import duckdb
from prefect import flow, task

from ingestion.run_ingest import main as run_ingest_main
from src.common.config import load_config
from src.common.io import open_warehouse_connection
from src.common.logging import setup_logging
from src.features.build import build_feature_table
from src.models.evaluate.backtest import CATEGORIES
from src.models.train import lgbm_poisson as lp
from src.models.train.publish import PRODUCTION_TRAIN_END, load_tuned_params, log_and_register
from warehouse.run_dbt import main as run_dbt_main

logger = logging.getLogger(__name__)


class PipelineStepError(RuntimeError):
    """A wrapped entrypoint (ingest/dbt) returned a non-zero exit code."""


@task
def ingest_task(run_ingest: Callable[[], int] = run_ingest_main) -> None:
    exit_code = run_ingest()
    if exit_code != 0:
        raise PipelineStepError(f"ingest failed, exit code {exit_code}")


@task
def dbt_build_task(run_dbt: Callable[[list[str]], int] = run_dbt_main) -> None:
    exit_code = run_dbt(["build"])
    if exit_code != 0:
        raise PipelineStepError(f"dbt build failed, exit code {exit_code}")


@task
def features_task(
    open_conn: Callable[..., duckdb.DuckDBPyConnection] = open_warehouse_connection,
    build_features: Callable[[duckdb.DuckDBPyConnection], None] = build_feature_table,
) -> None:
    conn = open_conn(read_only=False)
    try:
        build_features(conn)
    finally:
        conn.close()


@task
def retrain_and_publish_task(
    category: str | None,
    open_conn: Callable[..., duckdb.DuckDBPyConnection] = open_warehouse_connection,
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
    load_tuned_params_fn: Callable[[], tuple[dict, int]] = load_tuned_params,
    fit_final: Callable[..., Any] = lp.fit_final,
    publish: Callable[..., str] = log_and_register,
) -> str:
    """One category's production fit (ADR-009: `train_end=PRODUCTION_
    TRAIN_END`, the ADR-003 usable-data cutoff — deliberately never a
    backtest fold's `train_end`, see `publish.py`'s module docstring) +
    MLflow registration. Reuses the already-tuned hyperparameters
    (ADR-007) via the same duck-typed `SimpleNamespace` stand-in
    `src/models/evaluate/model_backtest.py`'s isolated-process path
    already uses for `fit_final`'s `study` argument — never re-runs
    Optuna's `run_search()` here (~3.6h, out of scope for an
    orchestration run).
    """
    best_params, n_estimators = load_tuned_params_fn()
    fake_study = SimpleNamespace(
        best_params=best_params,
        best_trial=SimpleNamespace(user_attrs={"best_iterations": [n_estimators]}),
    )
    baselines_config = load_config_fn("baselines")
    train_start = date.fromisoformat(baselines_config["train_start"])
    train_end = PRODUCTION_TRAIN_END

    conn = open_conn(read_only=True)
    try:
        model = fit_final(conn, fake_study, train_start, train_end, category)
    finally:
        conn.close()

    return publish(model, category, train_start, train_end, best_params)


@flow(name="full-pipeline")
def full_pipeline_flow(retrain: bool = True) -> None:
    """docs/01-plan.md Phase 6 acceptance: one `prefect deployment run`
    executes this end-to-end on a clean DB. `retrain=False` runs only the
    data-refresh half (ingest/dbt/features) — no automatic schedule
    exists for either half (ADR-009); both are manually/on-demand
    triggered.
    """
    base_config = load_config("base")
    setup_logging(base_config.get("log_level", "INFO"))

    ingest_task()
    dbt_build_task()
    features_task()
    if retrain:
        for category in CATEGORIES:
            retrain_and_publish_task(category)


if __name__ == "__main__":
    full_pipeline_flow()
