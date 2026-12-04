"""Shared helpers for the 2026-12 re-analysis scripts.

Every script reads the existing warehouse read-only, patches nothing on disk,
and writes exactly one JSON report into ``reports/reanalysis_2026_12/`` via
:func:`write_report`. Large intermediates go to ``data/reanalysis_2026_12/``
(gitignored). Run scripts from the repo root as modules, e.g.
``.venv/bin/python -m analysis.reanalysis_2026_12.clip_sensitivity``.
"""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

REPORT_DIR = REPO / "reports" / "reanalysis_2026_12"
DATA_DIR = REPO / "data" / "reanalysis_2026_12"

_PACKAGES = ("lightgbm", "pandas", "duckdb", "numpy", "h3", "scikit-learn")


def rel(path: Path | str) -> str:
    """Repo-relative POSIX path (reports never contain absolute paths)."""
    p = Path(path)
    try:
        return p.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return p.name


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.rstrip("\n")


def git_state() -> dict[str, Any]:
    """HEAD sha plus whether tracked files differ from it."""
    modified = [ln[3:] for ln in _git("status", "--porcelain").splitlines() if ln[:2] != "??"]
    return {
        "git_sha": _git("rev-parse", "HEAD").strip(),
        "dirty": bool(modified),
        "modified_tracked": modified,
    }


def package_versions() -> dict[str, str]:
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            out[name] = "not installed"
    return out


def seed() -> int:
    from src.common.config import load_config

    return int(load_config("base")["random_seed"])


def write_report(
    name: str, script: str, inputs: list[str], results: dict[str, Any], description: str
) -> Path:
    """Write ``reports/reanalysis_2026_12/<name>.json`` with run metadata."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    doc = {
        "meta": {
            "script": script,
            "description": description,
            "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **git_state(),
            "python": platform.python_version(),
            "packages": package_versions(),
            "seed": seed(),
            "inputs": inputs,
        },
        "results": results,
    }
    path = REPORT_DIR / f"{name}.json"
    path.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    return path
