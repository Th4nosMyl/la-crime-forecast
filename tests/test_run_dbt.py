"""Tests for warehouse.run_dbt. No real dbt/subprocess invocation, no
network — `run` is always a fake stub here. Covers: (1) the config
validation the plan's blocking-issue #4/#5 fixes depend on, and (2) that the
env/vars wiring produces an absolute, single-source-of-truth path — never
that dbt itself behaves correctly (that's `dbt build`'s own job, exercised
manually per the plan's Verification section, not in this suite).
"""

from __future__ import annotations

import json

import pytest

from src.common.config import REPO_ROOT
from warehouse import run_dbt

_VALID_WAREHOUSE_CONFIG = {
    "active_batch_id": "92ee3191-75f1-4917-ac04-a9480cf1b8f5",
    "expected_row_count": 1004894,
    "expected_cleaned_row_count": 1002654,
    "expected_grid_cell_count": 1488,
    "expected_date_row_count": 1461,
    "expected_holiday_count": 43,
    "expected_incident_row_count": 750998,
    "expected_panel_row_count": 2173968,
}
_VALID_BASE_CONFIG = {"warehouse_path": "data/warehouse.duckdb"}
_VALID_CRIME_TAXONOMY_CONFIG = {
    "codes": [
        {
            "code": 110,
            "description": "CRIMINAL HOMICIDE",
            "category": "violent",
            "exclusion_criterion": None,
        },
        {
            "code": 761,
            "description": "BRANDISH WEAPON",
            "category": "violent",
            "exclusion_criterion": None,
        },
        {
            "code": 762,
            "description": "LEWD CONDUCT",
            "category": "excluded",
            "exclusion_criterion": "1",
        },
    ]
}


def _fake_load_config(name: str):
    """Shared stub for main()'s three config lookups (base/warehouse/
    crime_taxonomy) — used by every main() test below."""
    return {
        "base": _VALID_BASE_CONFIG,
        "warehouse": _VALID_WAREHOUSE_CONFIG,
        "crime_taxonomy": _VALID_CRIME_TAXONOMY_CONFIG,
    }[name]


# --- build_dbt_env: absolute path, single source of truth ------------------


def test_build_dbt_env_resolves_absolute_path_from_repo_root():
    env = run_dbt.build_dbt_env(_VALID_BASE_CONFIG, _VALID_WAREHOUSE_CONFIG)
    assert env["DBT_WAREHOUSE_PATH"] == str(REPO_ROOT / "data" / "warehouse.duckdb")


def test_build_dbt_env_sets_module_path_to_repo_root():
    """DBT_MODULE_PATH must be REPO_ROOT — profiles.yml's `module_paths`
    reads this so `warehouse.dbt_plugins.h3_udf` (int_reporting_triangle's
    h3_cell UDF) is importable when `dbt` runs as its own subprocess and
    REPO_ROOT is not on its sys.path by default."""
    env = run_dbt.build_dbt_env(_VALID_BASE_CONFIG, _VALID_WAREHOUSE_CONFIG)
    assert env["DBT_MODULE_PATH"] == str(REPO_ROOT)


def test_build_dbt_env_is_absolute_regardless_of_cwd(monkeypatch, tmp_path):
    """The whole point of blocking issue #4: the resolved path must not
    depend on the caller's current working directory."""
    monkeypatch.chdir(tmp_path)
    env = run_dbt.build_dbt_env(_VALID_BASE_CONFIG, _VALID_WAREHOUSE_CONFIG)
    assert env["DBT_WAREHOUSE_PATH"] == str(REPO_ROOT / "data" / "warehouse.duckdb")


def test_build_dbt_env_raises_config_error_on_missing_warehouse_path():
    with pytest.raises(run_dbt.ConfigError, match="warehouse_path"):
        run_dbt.build_dbt_env({}, _VALID_WAREHOUSE_CONFIG)


def test_build_dbt_env_raises_config_error_on_missing_active_batch_id():
    with pytest.raises(run_dbt.ConfigError, match="active_batch_id"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, {"expected_row_count": 1004894})


def test_build_dbt_env_raises_config_error_on_missing_expected_row_count():
    with pytest.raises(run_dbt.ConfigError, match="expected_row_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, {"active_batch_id": "x"})


def test_build_dbt_env_raises_config_error_on_missing_expected_cleaned_row_count():
    config = {"active_batch_id": "x", "expected_row_count": 1004894}
    with pytest.raises(run_dbt.ConfigError, match="expected_cleaned_row_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_raises_config_error_on_missing_expected_grid_cell_count():
    config = {
        "active_batch_id": "x",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
    }
    with pytest.raises(run_dbt.ConfigError, match="expected_grid_cell_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_raises_config_error_on_missing_expected_date_row_count():
    config = {
        "active_batch_id": "x",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
        "expected_grid_cell_count": 1488,
    }
    with pytest.raises(run_dbt.ConfigError, match="expected_date_row_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_raises_config_error_on_missing_expected_holiday_count():
    config = {
        "active_batch_id": "x",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
        "expected_grid_cell_count": 1488,
        "expected_date_row_count": 1461,
    }
    with pytest.raises(run_dbt.ConfigError, match="expected_holiday_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_raises_config_error_on_missing_expected_incident_row_count():
    config = {
        "active_batch_id": "x",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
        "expected_grid_cell_count": 1488,
        "expected_date_row_count": 1461,
        "expected_holiday_count": 43,
    }
    with pytest.raises(run_dbt.ConfigError, match="expected_incident_row_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_raises_config_error_on_missing_expected_panel_row_count():
    config = {
        "active_batch_id": "x",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
        "expected_grid_cell_count": 1488,
        "expected_date_row_count": 1461,
        "expected_holiday_count": 43,
        "expected_incident_row_count": 750998,
    }
    with pytest.raises(run_dbt.ConfigError, match="expected_panel_row_count"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, config)


def test_build_dbt_env_rejects_wrong_type_active_batch_id():
    with pytest.raises(run_dbt.ConfigError, match="str"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, {**_VALID_WAREHOUSE_CONFIG, "active_batch_id": 1})


def test_build_dbt_env_rejects_bool_for_expected_row_count():
    """Same isinstance(True, int) trap ingestion/run_ingest.py's _require guards."""
    warehouse_config = {**_VALID_WAREHOUSE_CONFIG, "expected_row_count": True}
    with pytest.raises(run_dbt.ConfigError, match="boolean"):
        run_dbt.build_dbt_env(_VALID_BASE_CONFIG, warehouse_config)


# --- build_dbt_vars ----------------------------------------------------------


def test_build_dbt_vars_returns_only_the_declared_vars():
    dbt_vars = run_dbt.build_dbt_vars(_VALID_WAREHOUSE_CONFIG)
    assert dbt_vars == {
        "active_batch_id": "92ee3191-75f1-4917-ac04-a9480cf1b8f5",
        "expected_row_count": 1004894,
        "expected_cleaned_row_count": 1002654,
        "expected_grid_cell_count": 1488,
        "expected_date_row_count": 1461,
        "expected_holiday_count": 43,
        "expected_incident_row_count": 750998,
        "expected_panel_row_count": 2173968,
    }


# --- load_crime_taxonomy_var --------------------------------------------------


def test_load_crime_taxonomy_var_keeps_only_code_and_category():
    def fake_load_config(name: str):
        assert name == "crime_taxonomy"
        return _VALID_CRIME_TAXONOMY_CONFIG

    result = run_dbt.load_crime_taxonomy_var(fake_load_config)

    assert result == [
        {"code": 110, "category": "violent"},
        {"code": 761, "category": "violent"},
        {"code": 762, "category": "excluded"},
    ]


# --- profiles.yml / dbt_project.yml: no silent default (blocking issue #4/#5) -----


def test_profiles_yml_has_no_default_for_dbt_warehouse_path():
    """A default here would let a bare `dbt build` (bypassing run_dbt.py)
    silently resolve against an unintended path instead of failing loudly —
    the whole point of the fail-loud design in the plan's blocking issue #4."""
    text = (REPO_ROOT / "warehouse" / "profiles.yml").read_text()
    assert "env_var('DBT_WAREHOUSE_PATH')" in text
    assert "env_var('DBT_WAREHOUSE_PATH', " not in text  # no default argument


def test_dbt_project_yml_declares_no_vars_block():
    """No `vars:` block at all in dbt_project.yml — active_batch_id/
    expected_row_count only ever arrive via run_dbt.py's --vars, never a
    checked-in default a bare `dbt build` could fall back on. (The name
    "active_batch_id" may still appear in a comment explaining this.)"""
    import yaml

    parsed = yaml.safe_load((REPO_ROOT / "warehouse" / "dbt_project.yml").read_text())
    assert "vars" not in parsed


# --- main(): wiring, fake `run` (no real subprocess) -------------------------


def test_main_invokes_dbt_with_project_and_profiles_dir_and_forwards_argv():
    captured: dict = {}

    def fake_run(cmd, env):
        captured["cmd"] = cmd
        captured["env"] = env

        class Result:
            returncode = 0

        return Result()

    exit_code = run_dbt.main(["build"], load_config_fn=_fake_load_config, run=fake_run)

    assert exit_code == 0
    cmd = captured["cmd"]
    assert cmd[0] == "dbt"
    assert cmd[1] == "build"
    assert "--project-dir" in cmd
    assert str(REPO_ROOT / "warehouse") in cmd
    assert "--profiles-dir" in cmd
    assert captured["env"]["DBT_WAREHOUSE_PATH"] == str(REPO_ROOT / "data" / "warehouse.duckdb")
    assert captured["env"]["DBT_MODULE_PATH"] == str(REPO_ROOT)
    dbt_vars = json.loads(cmd[cmd.index("--vars") + 1])
    assert dbt_vars["crime_taxonomy"] == [
        {"code": 110, "category": "violent"},
        {"code": 761, "category": "violent"},
        {"code": 762, "category": "excluded"},
    ]


def test_main_returns_dbt_exit_code_on_failure():
    def fake_run(cmd, env):
        class Result:
            returncode = 1

        return Result()

    assert run_dbt.main(["build"], load_config_fn=_fake_load_config, run=fake_run) == 1


def test_main_returns_2_on_missing_warehouse_config_key():
    def fake_load_config(name: str):
        return _VALID_BASE_CONFIG if name == "base" else {}

    def unreachable_run(cmd, env):
        raise AssertionError("dbt must not be invoked when config is invalid")

    exit_code = run_dbt.main(["build"], load_config_fn=fake_load_config, run=unreachable_run)

    assert exit_code == 2
