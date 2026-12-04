"""src/serving/registry.py — model-version selection and artifact-path
resolution (ADR-010).

No real MLflow tracking DB/model artifact here: `MlflowClient` and
`mlflow.sklearn.load_model` are monkeypatched so this only exercises
`load_latest_model`'s own logic (tracking-uri resolution via the
injectable `load_config_fn`, the int-cast version-max selection, and the
`REPO_ROOT`-relative artifact-dir resolution that replaced the old
"trust the DB's absolute path" approach — see `_repo_relative_artifact_dir`
docstring for why: that absolute path is whichever machine ran training,
not necessarily this one).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.common.config import REPO_ROOT
from src.serving import registry


def _fake_load_config(name: str) -> dict:
    assert name == "orchestration"
    return {"mlflow_tracking_db": "data/mlflow/mlflow.db"}


def test_load_latest_model_picks_highest_version_numerically(monkeypatch):
    """search_model_versions returns ModelVersion.version as a string —
    version "10" must win over "9", not lose to it lexicographically.

    Also exercises the artifact-path resolution: `get_logged_model` here
    returns a training-machine absolute path (`/training-machine/...`)
    that does not exist on the machine running this test — the assertion
    on `loaded_uris` confirms `load_latest_model` never passes that
    absolute path to `mlflow.sklearn.load_model`, only the `REPO_ROOT`-
    relative one reconstructed from the `mlruns/...` tail.
    """
    versions = [
        SimpleNamespace(version="9", source="models:/m-v9"),
        SimpleNamespace(version="10", source="models:/m-v10"),
        SimpleNamespace(version="2", source="models:/m-v2"),
    ]

    class _FakeClient:
        def __init__(self, tracking_uri=None):
            pass

        def search_model_versions(self, filter_string):
            assert filter_string == "name='lgbm_poisson_total'"
            return versions

        def get_logged_model(self, model_id):
            assert model_id == "m-v10"
            return SimpleNamespace(
                artifact_location=f"/training-machine/mlruns/1/models/{model_id}/artifacts"
            )

    loaded_uris = []

    def fake_load_model(model_uri):
        loaded_uris.append(model_uri)
        return "fake-model"

    monkeypatch.setattr(registry, "MlflowClient", _FakeClient)
    monkeypatch.setattr(registry.mlflow.sklearn, "load_model", fake_load_model)
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda uri: None)

    model = registry.load_latest_model(category=None, load_config_fn=_fake_load_config)

    assert model == "fake-model"
    expected = REPO_ROOT / "mlruns" / "1" / "models" / "m-v10" / "artifacts"
    assert loaded_uris == [str(expected)]


def test_load_latest_model_raises_when_no_versions_registered(monkeypatch):
    class _FakeClient:
        def __init__(self, tracking_uri=None):
            pass

        def search_model_versions(self, filter_string):
            return []

    monkeypatch.setattr(registry, "MlflowClient", _FakeClient)
    monkeypatch.setattr(registry.mlflow, "set_tracking_uri", lambda uri: None)

    with pytest.raises(ValueError, match="lgbm_poisson_violent"):
        registry.load_latest_model(category="violent", load_config_fn=_fake_load_config)
