"""Cross-check conf/crime_taxonomy.yml against the ADR-002 markdown table.

conf/crime_taxonomy.yml is the machine-readable source of truth used by the
dbt seed (Phase 2, int_crime_taxonomy). docs/decisions/ADR-002-crime-taxonomy.md
is the human-readable rationale. This test makes sure the two cannot silently
drift apart: any edit to one without the other fails here.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
YAML_PATH = REPO_ROOT / "conf" / "crime_taxonomy.yml"
ADR_PATH = REPO_ROOT / "docs" / "decisions" / "ADR-002-crime-taxonomy.md"

# Matches "| 110 | CRIMINAL HOMICIDE | violent |" (in-scope rows, 3 data cols)
_INSCOPE_ROW = re.compile(
    r"^\|\s*(\d{3})\s*\|[^|]+\|\s*(violent|property|vehicle)\s*\|\s*$",
    re.IGNORECASE,
)
# Matches "| 347 | GRAND THEFT / INSURANCE FRAUD | EXCLUDED | [2] |"
_EXCLUDED_ROW = re.compile(
    r"^\|\s*(\d{3})\s*\|[^|]+\|\s*EXCLUDED\s*\|[^|]+\|\s*$",
)


def _load_yaml_mapping() -> dict[int, str]:
    data = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    return {entry["code"]: entry["category"] for entry in data["codes"]}


def _load_adr_mapping() -> dict[int, str]:
    mapping: dict[int, str] = {}
    for line in ADR_PATH.read_text(encoding="utf-8").splitlines():
        m = _INSCOPE_ROW.match(line)
        if m:
            code, category = m.groups()
            mapping[int(code)] = category.lower()
            continue
        m = _EXCLUDED_ROW.match(line)
        if m:
            mapping[int(m.group(1))] = "excluded"
    return mapping


def test_adr_table_is_parsed_and_nonempty() -> None:
    adr_mapping = _load_adr_mapping()
    assert len(adr_mapping) == 140, (
        f"Expected 140 codes parsed from ADR-002, got {len(adr_mapping)}. "
        "The regex may need updating if the table format changed."
    )


def test_yaml_and_adr_agree_on_every_code() -> None:
    yaml_mapping = _load_yaml_mapping()
    adr_mapping = _load_adr_mapping()

    assert set(yaml_mapping) == set(adr_mapping), (
        f"Code sets differ. Only in yml: {set(yaml_mapping) - set(adr_mapping)}; "
        f"only in ADR: {set(adr_mapping) - set(yaml_mapping)}"
    )

    mismatches = {
        code: (yaml_mapping[code], adr_mapping[code])
        for code in yaml_mapping
        if yaml_mapping[code] != adr_mapping[code]
    }
    assert not mismatches, f"category mismatch (yml, adr) by code: {mismatches}"


def test_yaml_and_adr_agree_on_count_per_category() -> None:
    yaml_mapping = _load_yaml_mapping()
    adr_mapping = _load_adr_mapping()

    for category in ("violent", "property", "vehicle", "excluded"):
        yaml_count = sum(1 for c in yaml_mapping.values() if c == category)
        adr_count = sum(1 for c in adr_mapping.values() if c == category)
        assert yaml_count == adr_count, (
            f"Category '{category}': yml has {yaml_count} codes, ADR table has {adr_count}"
        )


def test_violent_property_vehicle_partition_is_exhaustive_and_disjoint() -> None:
    yaml_mapping = _load_yaml_mapping()
    categories = set(yaml_mapping.values())
    assert categories <= {
        "violent",
        "property",
        "vehicle",
        "excluded",
    }, f"Unexpected category values: {categories - {'violent', 'property', 'vehicle', 'excluded'}}"


def test_no_code_is_null_category() -> None:
    data = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    missing = [entry["code"] for entry in data["codes"] if not entry.get("category")]
    assert not missing, f"codes with no category assigned: {missing}"


def test_excluded_iff_exclusion_criterion_set() -> None:
    """category == 'excluded' iff exclusion_criterion is not null.

    Every excluded code must carry a reason ([1], [2], both, or [3] —
    residual: passes both positive inclusion criteria but does not fit any
    of the 3 target category definitions). There is no "excluded, no
    reason" state.
    """
    data = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    bad = [
        entry["code"]
        for entry in data["codes"]
        if (entry["category"] == "excluded") != (entry["exclusion_criterion"] is not None)
    ]
    assert not bad, (
        "category == 'excluded' must hold iff exclusion_criterion is not null; "
        f"violating codes: {bad}"
    )


def test_exclusion_criterion_values_are_valid() -> None:
    data = yaml.safe_load(YAML_PATH.read_text(encoding="utf-8"))
    valid = {None, "1", "2", "both", "3"}
    bad = {
        entry["code"]: entry["exclusion_criterion"]
        for entry in data["codes"]
        if entry["exclusion_criterion"] not in valid
    }
    assert not bad, f"invalid exclusion_criterion values: {bad}"
