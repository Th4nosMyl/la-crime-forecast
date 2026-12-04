"""MLflow model-registry lookup for the serving path (docs/01-plan.md
Phase 7, ADR-009, ADR-010).

`src/models/train/publish.py`'s `log_and_register()` never assigns a
registry stage or alias to the versions it registers — every category's
`lgbm_poisson_<category>` accumulates plain, unlabeled version numbers.
This module picks the latest one itself rather than relying on a
stage/alias that does not exist.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightgbm as lgb
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from src.common.config import REPO_ROOT, load_config


def _tracking_uri(load_config_fn: Callable[[str], dict[str, Any]]) -> str:
    orchestration_config = load_config_fn("orchestration")
    # REPO_ROOT / an already-absolute path collapses to that absolute path
    # unchanged (Path's own join semantics) — same convention
    # src/models/train/publish.py's log_and_register already relies on for
    # the same config key.
    db_path = REPO_ROOT / orchestration_config["mlflow_tracking_db"]
    return f"sqlite:///{db_path}"


def _repo_relative_artifact_dir(client: MlflowClient, model_version: Any) -> Path:
    """Resolves a registered model version's artifact directory relative
    to this process's own `REPO_ROOT`, never trusting the absolute path
    MLflow has on file.

    `mlflow.tracking.ModelVersion.source` (e.g. "models:/m-<hex>") names
    the logged model; `MlflowClient.get_logged_model(model_id)
    .artifact_location` resolves that to an absolute filesystem path —
    but it's the absolute path of whatever machine ran training
    (`src/models/train/publish.py`'s `log_and_register`), written
    verbatim into `data/mlflow/mlflow.db` at training time. On any other
    machine (e.g. Streamlit Cloud, where the repo is mounted at
    `/mount/src/la-crime-forecast` instead of wherever training ran) that
    absolute path doesn't exist, so `mlflow.sklearn.load_model` on the
    stored URI raises. `mlruns/` is a committed, tracked directory at
    this repo's root on every machine (see `.gitignore`) — everything
    from `"mlruns"` onward in the stored path is portable, so this drops
    the machine-specific prefix and rejoins the tail with `REPO_ROOT`,
    the same convention `src/common/io.py` and this module's own
    `_tracking_uri` already use for every other on-disk path.
    """
    model_id = model_version.source.split("models:/")[1]
    logged_model = client.get_logged_model(model_id)
    artifact_path = Path(logged_model.artifact_location)
    mlruns_index = artifact_path.parts.index("mlruns")
    return REPO_ROOT / Path(*artifact_path.parts[mlruns_index:])


def load_latest_model(
    category: str | None,
    load_config_fn: Callable[[str], dict[str, Any]] = load_config,
) -> lgb.LGBMRegressor:
    """Loads the highest-version registered model for `category`
    (`lgbm_poisson_<category>`, `category or "total"`) via
    `mlflow.sklearn.load_model` — never `mlflow.lightgbm.load_model`
    (ADR-009: `fit_final()` returns the sklearn wrapper, not a native
    `Booster`).

    `load_config_fn`: same injectable-config seam as `publish.py`'s
    `log_and_register` — a test points it at a tmp-dir tracking DB
    without touching the real `conf/orchestration.yml`.
    """
    category_label = category or "total"
    registered_name = f"lgbm_poisson_{category_label}"

    tracking_uri = _tracking_uri(load_config_fn)
    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    # `registered_name` is always built programmatically from the closed
    # CATEGORIES set (src.models.evaluate.backtest.CATEGORIES), never raw
    # user input — no injection surface, no escaping needed for this
    # filter string.
    versions = client.search_model_versions(f"name='{registered_name}'")
    if not versions:
        raise ValueError(f"No registered versions found for {registered_name!r}")
    # ModelVersion.version is a string ("1", "2", ...) — max() over
    # strings sorts lexicographically ("10" < "9"), not numerically.
    # Cast to int explicitly so this keeps picking the true latest version
    # once a category passes 9 registered versions.
    latest = max(versions, key=lambda mv: int(mv.version))

    artifact_dir = _repo_relative_artifact_dir(client, latest)
    return mlflow.sklearn.load_model(str(artifact_dir))
