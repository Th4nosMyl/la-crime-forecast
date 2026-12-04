"""Tests for ingestion.run_ingest. No network, no real bronze/report writes —
run_batch is always a fake stub here; the actual ingestion logic is already
covered by tests/test_bronze.py. This file only covers the wiring
(config -> paths -> run_ingestion_batch arguments, exit codes) that
test_bronze.py can't reach.
"""

from __future__ import annotations

import pytest

from ingestion import run_ingest
from ingestion.bronze import BronzeIngestionError
from src.common.config import CONF_DIR, REPO_ROOT

# --- _require: presence at every level + type checking ------------------------


def test_require_missing_top_level_key_raises_config_error():
    with pytest.raises(run_ingest.ConfigError, match="warehouse_path"):
        run_ingest._require({}, "warehouse_path", str, "base")


def test_require_missing_nested_intermediate_key_raises_config_error():
    """The whole `expected_row_count:` block is absent — must fail at that
    level, not crash trying to index into it for `.min`."""
    with pytest.raises(run_ingest.ConfigError, match="expected_row_count"):
        run_ingest._require({}, "expected_row_count.min", dict, "ingestion")


def test_require_present_but_none_raises_config_error():
    """`socrata:` with nothing after it parses as None in YAML — present,
    wrong type, must be caught here rather than surfacing later as an
    opaque NoneType error deep inside SocrataClient."""
    with pytest.raises(run_ingest.ConfigError, match="socrata"):
        run_ingest._require({"socrata": None}, "socrata", dict, "ingestion")


def test_require_present_but_wrong_type_raises_config_error():
    with pytest.raises(run_ingest.ConfigError, match="max_accumulated_rows_multiplier"):
        run_ingest._require(
            {"max_accumulated_rows_multiplier": "2"},
            "max_accumulated_rows_multiplier",
            int,
            "ingestion",
        )


def test_require_returns_value_when_present_and_correct_type():
    config = {"bronze": {"root": "data/bronze/incidents"}}
    assert run_ingest._require(config, "bronze.root", str, "ingestion") == "data/bronze/incidents"


# --- bool rejected for numeric types, float accepted ----------------------------------


def test_require_rejects_bool_for_numeric_type():
    """isinstance(True, int) is True in Python — without an explicit guard,
    `max_accumulated_rows_multiplier: true` would silently become `* 1`."""
    with pytest.raises(run_ingest.ConfigError, match="boolean"):
        run_ingest._require({"m": True}, "m", int, "ingestion")


def test_require_rejects_bool_for_int_or_float_type():
    with pytest.raises(run_ingest.ConfigError, match="boolean"):
        run_ingest._require({"m": False}, "m", (int, float), "ingestion")


def test_require_accepts_float_when_int_or_float_allowed():
    """`multiplier: 2.0` is a legitimate YAML number — a bare `int` check
    would wrongly reject it."""
    assert run_ingest._require({"m": 2.0}, "m", (int, float), "ingestion") == 2.0


def test_require_still_rejects_float_when_only_int_allowed():
    with pytest.raises(run_ingest.ConfigError, match="int"):
        run_ingest._require({"m": 2.0}, "m", int, "ingestion")


# --- main(): wiring --------------------------------------------------------------


def test_main_wires_paths_and_config_correctly_from_repo_root():
    """Uses the REAL conf/base.yml and conf/ingestion.yml (both already
    validated by their own conf-level tests) — only run_ingestion_batch
    itself is faked, so this exercises the real path/config computation
    without touching the network or the filesystem outside this call."""
    captured: dict = {}

    def fake_run_batch(ingestion_config, config_path, bronze_root, warehouse_path, reports_dir):
        captured.update(
            ingestion_config=ingestion_config,
            config_path=config_path,
            bronze_root=bronze_root,
            warehouse_path=warehouse_path,
            reports_dir=reports_dir,
        )
        return {"batch_id": "fake"}

    exit_code = run_ingest.main(run_batch=fake_run_batch)

    assert exit_code == 0
    assert captured["bronze_root"] == REPO_ROOT / "data" / "bronze" / "incidents"
    assert captured["warehouse_path"] == REPO_ROOT / "data" / "warehouse.duckdb"
    assert captured["reports_dir"] == REPO_ROOT / "reports" / "ingestion"
    assert captured["config_path"] == CONF_DIR / "ingestion.yml"
    assert "socrata" in captured["ingestion_config"]


def test_main_returns_1_on_bronze_ingestion_error():
    def failing_run_batch(*args, **kwargs):
        raise BronzeIngestionError("simulated pull failure")

    assert run_ingest.main(run_batch=failing_run_batch) == 1


# --- main(): config error -> exit code 2, distinct from BronzeIngestionError's 1 --

_VALID_INGESTION_CONFIG = {
    "socrata": {
        "domain": "data.lacity.org",
        "dataset_id": "2nrs-mtv8",
        "page_size": 50000,
        "order_by": ":id",
        "connect_timeout_seconds": 10,
        "read_timeout_seconds": 60,
        "max_retries": 5,
        "backoff_base_seconds": 2,
        "backoff_max_seconds": 60,
    },
    "expected_row_count": {"min": 950000, "max": 1050000},
    "max_accumulated_rows_multiplier": 2,
    "bronze": {"root": "data/bronze/incidents"},
}


def test_main_returns_2_on_missing_config_key():
    """load_config_fn is injectable, symmetric with run_batch — no
    monkeypatch needed to exercise a config-error path through main()."""

    def fake_load_config(name: str):
        return {} if name == "base" else _VALID_INGESTION_CONFIG

    exit_code = run_ingest.main(load_config_fn=fake_load_config)

    assert exit_code == 2
    assert exit_code != 1  # not to be confused with a BronzeIngestionError


def test_main_returns_2_on_null_socrata_key():
    def fake_load_config(name: str):
        if name == "base":
            return {"warehouse_path": "data/warehouse.duckdb"}
        return {**_VALID_INGESTION_CONFIG, "socrata": None}  # present, wrong type

    assert run_ingest.main(load_config_fn=fake_load_config) == 2


def test_main_returns_2_when_socrata_is_missing_a_leaf_key():
    """A socrata dict missing e.g. page_size must be caught here as a
    ConfigError/exit 2 — not crash later inside SocrataClient.__init__."""
    broken_socrata = {
        k: v for k, v in _VALID_INGESTION_CONFIG["socrata"].items() if k != "page_size"
    }

    def fake_load_config(name: str):
        if name == "base":
            return {"warehouse_path": "data/warehouse.duckdb"}
        return {**_VALID_INGESTION_CONFIG, "socrata": broken_socrata}

    exit_code = run_ingest.main(load_config_fn=fake_load_config)

    assert exit_code == 2


def test_main_returns_2_when_expected_row_count_is_missing_a_leaf_key():
    broken = {k: v for k, v in _VALID_INGESTION_CONFIG["expected_row_count"].items() if k != "max"}

    def fake_load_config(name: str):
        if name == "base":
            return {"warehouse_path": "data/warehouse.duckdb"}
        return {**_VALID_INGESTION_CONFIG, "expected_row_count": broken}

    exit_code = run_ingest.main(load_config_fn=fake_load_config)

    assert exit_code == 2
