"""Structural sanity checks on conf/ingestion.yml itself — values consumed
by ingestion/bronze.py (not yet written) must live in this file, never as a
hardcoded constant in a .py module."""

from __future__ import annotations

from pathlib import Path

import yaml

CONF_PATH = Path(__file__).resolve().parent.parent / "conf" / "ingestion.yml"


def _load() -> dict:
    return yaml.safe_load(CONF_PATH.read_text(encoding="utf-8"))


def test_expected_row_count_is_a_sane_range():
    conf = _load()
    erc = conf["expected_row_count"]
    assert erc["min"] > 0
    assert erc["max"] > erc["min"]


def test_max_accumulated_rows_multiplier_is_present_and_sane():
    """Backs ingestion/socrata_client.py's max_accumulated_rows guard: the
    multiplier applied to expected_row_count.max must be sourced from this
    file, not hardcoded in bronze.py when it's written."""
    conf = _load()
    multiplier = conf["max_accumulated_rows_multiplier"]
    assert isinstance(multiplier, int)
    # must be > 1: a multiplier of 1 or less would make the guard trigger on
    # (or below) a legitimate full pull, defeating its purpose
    assert multiplier > 1


def test_max_accumulated_rows_multiplier_times_expected_max_stays_well_above_known_dataset_size():
    """Sanity check against the real dataset size (~1.0M rows, ADR-003 /
    live count(1) both ~1.0M) — the derived hard cap must not be so tight
    that a legitimate full pull could ever trip it."""
    conf = _load()
    derived_cap = conf["expected_row_count"]["max"] * conf["max_accumulated_rows_multiplier"]
    known_dataset_size = 1_004_894  # live $select=count(1), 2026-07-24
    assert derived_cap > known_dataset_size * 1.5
