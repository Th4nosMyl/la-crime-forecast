"""YAML config loading from conf/."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONF_DIR = REPO_ROOT / "conf"


def load_config(name: str = "base") -> dict[str, Any]:
    """Load conf/<name>.yml and return its contents as a dict.

    Args:
        name: config file stem, e.g. "base" for conf/base.yml.

    Raises:
        FileNotFoundError: if conf/<name>.yml does not exist.
        ValueError: if the file parses to an empty document.
    """
    path = CONF_DIR / f"{name}.yml"
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        raise ValueError(f"Config file is empty: {path}")
    return data
