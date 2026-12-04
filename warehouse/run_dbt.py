"""CLI entrypoint for Phase 2 dbt runs. Mirrors ingestion/run_ingest.py's
shape: loads conf/base.yml + conf/warehouse.yml, computes absolute paths from
REPO_ROOT, sets the environment dbt/profiles.yml need, and forwards the rest
of argv straight to the dbt CLI (e.g. `build`, `docs generate`, `test`).

Why this exists instead of "just run dbt": warehouse/profiles.yml's `path`
reads `env_var('DBT_WAREHOUSE_PATH')` with NO default, and
warehouse/dbt_project.yml declares `active_batch_id`/`expected_row_count`
with no var default either — both deliberately, so a bare `dbt build` run
from the wrong cwd (or without this wiring) fails loudly instead of silently
opening/creating a DuckDB file in an unintended location, or silently
resolving `var()` to some prior/implicit value. This script is the one place
that turns conf/base.yml's warehouse_path (the single source of truth) into
that absolute path, and conf/warehouse.yml's values into --vars — no value
is ever copied by hand into dbt_project.yml or profiles.yml.

Config validation follows ingestion/run_ingest.py's pattern: every key this
script reads is checked up front (missing/wrong-type -> exit 2), not left to
surface later as an opaque dbt error.

Invocation: `uv run python -m warehouse.run_dbt <dbt args>` from REPO_ROOT —
same convention as `ingestion/run_ingest.py` (`-m ...`, not a direct script
path). `-m` adds the current working directory to sys.path, which is what
makes `from src.common.config import ...` resolve; running this file as a
bare script path (`python warehouse/run_dbt.py`) puts `warehouse/` itself on
sys.path instead and that import fails.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable
from typing import Any

from src.common.config import REPO_ROOT, load_config
from src.common.logging import setup_logging

logger = logging.getLogger(__name__)

WAREHOUSE_DIR = REPO_ROOT / "warehouse"

_WAREHOUSE_REQUIRED_KEYS: list[tuple[str, type | tuple[type, ...]]] = [
    ("active_batch_id", str),
    ("expected_row_count", int),
    ("expected_cleaned_row_count", int),
    ("expected_grid_cell_count", int),
    ("expected_date_row_count", int),
    ("expected_holiday_count", int),
    ("expected_incident_row_count", int),
    ("expected_panel_row_count", int),
]


class ConfigError(RuntimeError):
    """Missing/null/wrong-type conf/*.yml key — exit code 2, same convention
    as ingestion/run_ingest.py.ConfigError (distinct from a dbt-level
    failure, exit code 1, so monitoring can tell "fix the yaml" apart from
    "investigate the dbt run")."""


def _require(config: dict[str, Any], key: str, expected_type: type | tuple[type, ...]) -> Any:
    """Same fail-fast semantics as ingestion/run_ingest.py's `_require` —
    duplicated rather than imported: sharing it would couple this module to
    ingestion/'s source-name string ("ingestion") baked into that function's
    error messages, for one call site that doesn't need the dotted-path
    nesting `_require` there supports (conf/warehouse.yml is flat)."""
    if key not in config:
        raise ConfigError(f"Missing required key '{key}' in conf/warehouse.yml")
    value = config[key]
    allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    if isinstance(value, bool) and bool not in allowed:
        raise ConfigError(
            f"Key '{key}' in conf/warehouse.yml must not be a boolean (got {value!r})"
        )
    if not isinstance(value, allowed):
        type_names = " or ".join(t.__name__ for t in allowed)
        raise ConfigError(
            f"Key '{key}' in conf/warehouse.yml must be {type_names}, "
            f"got {type(value).__name__} ({value!r})"
        )
    return value


def build_dbt_env(base_config: dict[str, Any], warehouse_config: dict[str, Any]) -> dict[str, str]:
    """Computes the absolute DBT_WAREHOUSE_PATH from conf/base.yml's
    warehouse_path + REPO_ROOT. Pure function (no os.environ mutation) so
    tests can assert on the returned dict directly.

    Also sets DBT_MODULE_PATH = REPO_ROOT: `dbt` runs as a separate
    subprocess below (not `python -m dbt`), so REPO_ROOT is not on its
    sys.path by default. profiles.yml's `module_paths` reads this env var
    to make `warehouse.dbt_plugins.h3_udf` (int_reporting_triangle's h3_cell
    UDF, ADR-003 §A1 revision 2026-07-26) importable by dbt-duckdb's plugin
    loader — same "absolute value computed here, never hand-copied into
    profiles.yml" pattern as DBT_WAREHOUSE_PATH above.
    """
    warehouse_path_rel = _require(base_config, "warehouse_path", str)
    for key, expected_type in _WAREHOUSE_REQUIRED_KEYS:
        _require(warehouse_config, key, expected_type)
    return {
        "DBT_WAREHOUSE_PATH": str(REPO_ROOT / warehouse_path_rel),
        "DBT_MODULE_PATH": str(REPO_ROOT),
    }


def build_dbt_vars(warehouse_config: dict[str, Any]) -> dict[str, Any]:
    """The --vars payload — only the keys dbt_project.yml declares without a
    default. Kept separate from build_dbt_env so tests can check each half
    independently."""
    return {
        "active_batch_id": warehouse_config["active_batch_id"],
        "expected_row_count": warehouse_config["expected_row_count"],
        "expected_cleaned_row_count": warehouse_config["expected_cleaned_row_count"],
        "expected_grid_cell_count": warehouse_config["expected_grid_cell_count"],
        "expected_date_row_count": warehouse_config["expected_date_row_count"],
        "expected_holiday_count": warehouse_config["expected_holiday_count"],
        "expected_incident_row_count": warehouse_config["expected_incident_row_count"],
        "expected_panel_row_count": warehouse_config["expected_panel_row_count"],
    }


def load_crime_taxonomy_var(
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
) -> list[dict[str, Any]]:
    """conf/crime_taxonomy.yml -> the `crime_taxonomy` dbt var consumed by
    int_crime_taxonomy.sql. Only code+category travel — exclusion_criterion/
    description are ADR-002 rationale, not needed by the model. Read
    directly from the yml at build time (no seed file, no copy): the yml is
    already pinned to ADR-002 by tests/test_crime_taxonomy.py, so this is
    zero-drift by construction rather than a second representation that
    could go stale."""
    data = load_config_fn("crime_taxonomy")
    return [{"code": entry["code"], "category": entry["category"]} for entry in data["codes"]]


def main(
    argv: list[str] | None = None,
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
    run: Callable[..., subprocess.CompletedProcess[bytes]] = subprocess.run,
) -> int:
    """Runs `dbt <argv>` with the environment/vars this project needs.

    Args:
        argv: dbt subcommand + flags, e.g. ["build"] or ["docs", "generate"].
            Defaults to sys.argv[1:].
        load_config_fn: injectable for tests.
        run: injectable for tests — defaults to subprocess.run.

    Returns:
        0 on success, 2 on ConfigError, or dbt's own exit code otherwise.
    """
    if argv is None:
        argv = sys.argv[1:]

    base_config = load_config_fn("base")
    setup_logging(base_config.get("log_level", "INFO"))

    try:
        warehouse_config = load_config_fn("warehouse")
        env_overrides = build_dbt_env(base_config, warehouse_config)
        dbt_vars = build_dbt_vars(warehouse_config)
        dbt_vars["crime_taxonomy"] = load_crime_taxonomy_var(load_config_fn)
    except ConfigError as exc:
        logger.error(str(exc))
        return 2

    env = {**os.environ, **env_overrides}

    cmd = [
        "dbt",
        *argv,
        "--project-dir",
        str(WAREHOUSE_DIR),
        "--profiles-dir",
        str(WAREHOUSE_DIR),
        "--vars",
        _vars_to_yaml_inline(dbt_vars),
    ]
    logger.info("Running: %s", " ".join(cmd))
    result = run(cmd, env=env)
    return result.returncode


def _vars_to_yaml_inline(dbt_vars: dict[str, Any]) -> str:
    """dbt's --vars accepts a YAML/JSON string. JSON is valid YAML, so
    json.dumps is used rather than hand-building a YAML flow mapping —
    correct quoting for free."""
    return json.dumps(dbt_vars)


if __name__ == "__main__":
    sys.exit(main())
