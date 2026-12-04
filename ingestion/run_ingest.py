"""CLI entrypoint for Phase 1 ingestion: loads conf/base.yml + conf/ingestion.yml,
computes paths from REPO_ROOT, and runs one bronze batch.

Deliberately thin — no CLI arguments for paths/dataset/date ranges, no sanity check (separate,
manual step per docs/01-plan.md Phase 1), no git commit of anything. All the
actual ingestion logic lives in ingestion/bronze.py, already tested there;
this module's own test (tests/test_run_ingest.py) only covers the wiring
(config -> paths -> run_ingestion_batch arguments) that bronze.py's tests
can't reach.

setup_logging() is called ONLY here, once, at process entry — every other
module in ingestion/ uses plain logging.getLogger(__name__) for exactly
this reason.

Config validation: every key `ingestion/bronze.py` and
`ingestion/socrata_client.py` read unguarded from `ingestion_config` is
validated here, up front, before any network request — not just the
top-level `socrata`/`expected_row_count` dicts' presence, but their leaf
keys too. Two places could plausibly own this: here (single spot, all
config errors surface as ConfigError/exit 2, at the cost of duplicating
key names that SocrataClient also "knows about"), or inside
SocrataClient.__init__ itself (validation lives next to consumption, no
duplication). Chose here, for two reasons: (1) SocrataClient stays a
general HTTP client that takes a dict matching its interface — it has no
reason to know about ConfigError, conf/ingestion.yml, or exit codes, all
of which are this CLI's concerns, not the client's; (2) SocrataClient's
own construction call inside bronze.py's run_ingestion_batch() happens
OUTSIDE its `except SocrataError` block — a KeyError raised from inside
__init__ would propagate as an uncaught exception with no clean exit code
at all, silently defeating the exit-code contract this module exists to
provide, rather than surfacing as the deliberate "unmodeled bug" case.
Validating everything up front here closes that gap.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from typing import Any

from ingestion.bronze import BronzeIngestionError, run_ingestion_batch
from src.common.config import CONF_DIR, REPO_ROOT, load_config
from src.common.logging import setup_logging

logger = logging.getLogger(__name__)

# (dotted key path, expected type — a tuple means "any of these", and bool
# is always rejected for numeric types regardless, see _require()).
_SOCRATA_REQUIRED_KEYS: list[tuple[str, type | tuple[type, ...]]] = [
    ("socrata.domain", str),
    ("socrata.dataset_id", str),
    ("socrata.page_size", int),
    ("socrata.order_by", str),
    ("socrata.connect_timeout_seconds", (int, float)),
    ("socrata.read_timeout_seconds", (int, float)),
    ("socrata.max_retries", int),
    ("socrata.backoff_base_seconds", (int, float)),
    ("socrata.backoff_max_seconds", (int, float)),
]
_EXPECTED_ROW_COUNT_REQUIRED_KEYS: list[tuple[str, type | tuple[type, ...]]] = [
    ("expected_row_count.min", int),
    ("expected_row_count.max", int),
]


class ConfigError(RuntimeError):
    """Raised by _require() for a missing, null, or wrong-type conf/*.yml
    key. Caught in main() -> exit code 2 — distinct from
    BronzeIngestionError's exit code 1: a broken config is an
    operator/setup mistake, not a domain-level pull/validation failure,
    and conflating their exit codes would make monitoring/alerting unable
    to tell "fix the yaml" apart from "investigate the data"."""


def _require(
    config: dict[str, Any], path: str, expected_type: type | tuple[type, ...], source: str
) -> Any:
    """Fail-fast lookup of a dotted key path in a parsed conf/<source>.yml
    dict. Checks presence at EVERY level, not just the leaf — a missing
    *intermediate* key (e.g. the whole `expected_row_count:` block absent)
    must produce the same clear ConfigError as a missing leaf, not a
    TypeError from indexing into whatever the previous, absent level
    happened to be.

    Also checks the leaf's type, with two YAML-specific traps closed
    explicitly:
    - `bool` is REJECTED for any numeric `expected_type`, even though
      `isinstance(True, int)` is `True` in Python — `multiplier: true`
      must not silently become `multiplier: 1`.
    - `float` is ACCEPTED wherever a caller passes `(int, float)` as
      `expected_type` — `multiplier: 2.0` is a legitimate YAML number that
      a bare `int` check would wrongly reject.
    A bare `None` (e.g. `socrata:` with nothing after it) fails the type
    check like any other wrong type, instead of surfacing later as an
    opaque "NoneType is not subscriptable" deep inside a consumer.
    """
    keys = path.split(".")
    node: Any = config
    consumed: list[str] = []
    for key in keys:
        consumed.append(key)
        if not isinstance(node, dict) or key not in node:
            raise ConfigError(f"Missing required key '{'.'.join(consumed)}' in conf/{source}.yml")
        node = node[key]

    allowed = expected_type if isinstance(expected_type, tuple) else (expected_type,)
    if isinstance(node, bool) and bool not in allowed:
        raise ConfigError(f"Key '{path}' in conf/{source}.yml must not be a boolean (got {node!r})")
    if not isinstance(node, allowed):
        type_names = " or ".join(t.__name__ for t in allowed)
        raise ConfigError(
            f"Key '{path}' in conf/{source}.yml must be {type_names}, "
            f"got {type(node).__name__} ({node!r})"
        )
    return node


def main(
    run_batch: Callable[..., dict[str, Any]] = run_ingestion_batch,
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
) -> int:
    """Runs one bronze ingestion batch. Returns the process exit code.

    Args:
        run_batch: injectable for tests — defaults to the real
            `ingestion.bronze.run_ingestion_batch`.
        load_config_fn: injectable for tests — defaults to the real
            `src.common.config.load_config`. Symmetric with `run_batch`;
            without it, config-error tests would need to monkeypatch this
            module's `load_config` name instead of just calling `main()`
            with different arguments.

    Returns:
        0: success.
        1: `BronzeIngestionError` — a domain-level pull or structural-check
           failure (see `ingestion/bronze.py` for what state that leaves
           behind; this function just logs and returns).
        2: `ConfigError` — a missing/null/wrong-type conf/*.yml key.

    Any OTHER exception is NOT caught here and propagates with its full
    traceback — it's an unmodeled bug, not one of the two expected failure
    modes above, and hiding it behind a clean exit code would make it
    harder to diagnose, not easier.
    """
    base_config = load_config_fn("base")
    # A missing log_level must never block a pull — it's cosmetic, unlike
    # every other key this module reads. Default via .get(), not _require().
    setup_logging(base_config.get("log_level", "INFO"))

    try:
        warehouse_path_rel = _require(base_config, "warehouse_path", str, "base")
        ingestion_config = load_config_fn("ingestion")
        for key_path, expected_type in _SOCRATA_REQUIRED_KEYS + _EXPECTED_ROW_COUNT_REQUIRED_KEYS:
            _require(ingestion_config, key_path, expected_type, "ingestion")
        _require(ingestion_config, "max_accumulated_rows_multiplier", (int, float), "ingestion")
        bronze_root_rel = _require(ingestion_config, "bronze.root", str, "ingestion")
    except ConfigError as exc:
        logger.error(str(exc))
        return 2

    bronze_root = REPO_ROOT / bronze_root_rel
    warehouse_path = REPO_ROOT / warehouse_path_rel
    reports_dir = REPO_ROOT / "reports" / "ingestion"
    config_path = CONF_DIR / "ingestion.yml"

    try:
        run_batch(ingestion_config, config_path, bronze_root, warehouse_path, reports_dir)
    except BronzeIngestionError as exc:
        logger.error("Ingestion failed: %s", exc)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
