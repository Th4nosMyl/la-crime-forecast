"""Tests for flows.pipeline. No real network/DB/dbt/MLflow — every task
is called via its `.fn` (Prefect's undecorated original function, same
convention Prefect itself recommends for unit tests) with fake injected
dependencies, mirroring ingestion/run_ingest.py's own test style
(tests/test_run_ingest.py: `run_batch` is always a fake stub).
"""

from __future__ import annotations

from datetime import date

import pytest

from flows import pipeline

# --- ingest_task / dbt_build_task: exit-code wiring -------------------------


def test_ingest_task_succeeds_on_exit_code_zero():
    pipeline.ingest_task.fn(run_ingest=lambda: 0)


def test_ingest_task_raises_on_nonzero_exit_code():
    with pytest.raises(pipeline.PipelineStepError, match="ingest failed"):
        pipeline.ingest_task.fn(run_ingest=lambda: 1)


def test_dbt_build_task_calls_run_dbt_with_build_argv():
    calls = []

    def fake_run_dbt(argv):
        calls.append(argv)
        return 0

    pipeline.dbt_build_task.fn(run_dbt=fake_run_dbt)
    assert calls == [["build"]]


def test_dbt_build_task_raises_on_nonzero_exit_code():
    with pytest.raises(pipeline.PipelineStepError, match="dbt build failed"):
        pipeline.dbt_build_task.fn(run_dbt=lambda argv: 2)


# --- features_task: connection lifecycle ------------------------------------


def test_features_task_opens_write_connection_builds_and_closes():
    events = []

    class FakeConn:
        def close(self):
            events.append("closed")

    def fake_open_conn(read_only):
        events.append(("opened", read_only))
        return FakeConn()

    def fake_build_features(conn):
        events.append("built")

    pipeline.features_task.fn(open_conn=fake_open_conn, build_features=fake_build_features)

    assert events == [("opened", False), "built", "closed"]


def test_features_task_closes_connection_even_if_build_raises():
    events = []

    class FakeConn:
        def close(self):
            events.append("closed")

    def fake_open_conn(read_only):
        return FakeConn()

    def fake_build_features(conn):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        pipeline.features_task.fn(open_conn=fake_open_conn, build_features=fake_build_features)

    assert events == ["closed"]


# --- retrain_and_publish_task: production fit window + wiring ---------------


def test_retrain_and_publish_task_uses_production_train_end_and_baselines_train_start():
    fit_calls = []
    publish_calls = []

    class FakeConn:
        def close(self):
            pass

    def fake_open_conn(read_only):
        assert read_only is True
        return FakeConn()

    def fake_load_config(name):
        assert name == "baselines"
        return {"train_start": "2020-01-01"}

    def fake_load_tuned_params():
        return {"num_leaves": 15}, 50

    def fake_fit_final(conn, study, train_start, train_end, category):
        fit_calls.append((train_start, train_end, category))
        assert study.best_params == {"num_leaves": 15}
        assert study.best_trial.user_attrs["best_iterations"] == [50]
        return "fake_model"

    def fake_publish(model, category, train_start, train_end, params):
        publish_calls.append((model, category, train_start, train_end, params))
        return "models:/lgbm_poisson_total/1"

    result = pipeline.retrain_and_publish_task.fn(
        category=None,
        open_conn=fake_open_conn,
        load_config_fn=fake_load_config,
        load_tuned_params_fn=fake_load_tuned_params,
        fit_final=fake_fit_final,
        publish=fake_publish,
    )

    assert fit_calls == [(date(2020, 1, 1), date(2023, 12, 31), None)]
    assert publish_calls == [
        ("fake_model", None, date(2020, 1, 1), date(2023, 12, 31), {"num_leaves": 15})
    ]
    assert result == "models:/lgbm_poisson_total/1"


def test_retrain_and_publish_task_closes_connection():
    events = []

    class FakeConn:
        def close(self):
            events.append("closed")

    pipeline.retrain_and_publish_task.fn(
        category="violent",
        open_conn=lambda read_only: FakeConn(),
        load_config_fn=lambda name: {"train_start": "2020-01-01"},
        load_tuned_params_fn=lambda: ({}, 10),
        fit_final=lambda conn, study, train_start, train_end, category: "m",
        publish=lambda model, category, train_start, train_end, params: "uri",
    )

    assert events == ["closed"]


# --- full_pipeline_flow: category loop only when retrain=True ---------------


def test_full_pipeline_flow_is_a_prefect_flow():
    assert hasattr(pipeline.full_pipeline_flow, "fn")
    assert pipeline.full_pipeline_flow.name == "full-pipeline"
