"""src/models/evaluate/fairness_spatial.py — ADR-008 §5 h3->tract
plurality/majority-area assignment. Synthetic square polygons standing in
for tracts/h3 cells (exact overlap areas computable by hand), no real h3
grid or TIGER data.
"""

from __future__ import annotations

import pytest
from shapely.geometry import Polygon

from src.models.evaluate.fairness_spatial import assign_h3_to_tract, weak_majority_fraction

# Two adjacent unit-height tracts sharing the boundary x=1.
_TRACT_A = "06037000100"  # x in [0, 1]
_TRACT_B = "06037000200"  # x in [1, 2]


def _tracts():
    return {
        _TRACT_A: Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        _TRACT_B: Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),
    }


def test_cell_fully_inside_one_tract():
    cells = {"cell_in_a": Polygon([(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)])}
    assignment, shares = assign_h3_to_tract(cells, _tracts())
    assert assignment["cell_in_a"] == _TRACT_A
    assert shares["cell_in_a"][_TRACT_A] == pytest.approx(1.0)


def test_cell_straddling_boundary_plurality_wins():
    # x in [0.7, 1.2], width 0.5, area 0.5. Overlap A: x[0.7,1.0]=0.3 ->
    # share 0.6 (60%). Overlap B: x[1.0,1.2]=0.2 -> share 0.4 (40%).
    cells = {"cell_60_40": Polygon([(0.7, 0), (1.2, 0), (1.2, 1), (0.7, 1)])}
    assignment, shares = assign_h3_to_tract(cells, _tracts())
    assert assignment["cell_60_40"] == _TRACT_A
    assert shares["cell_60_40"][_TRACT_A] == pytest.approx(0.6)
    assert shares["cell_60_40"][_TRACT_B] == pytest.approx(0.4)


def test_exact_tie_breaks_to_smaller_geoid():
    # x in [0.8, 1.2], width 0.4, area 0.4. Overlap A: x[0.8,1.0]=0.2 ->
    # share 0.5. Overlap B: x[1.0,1.2]=0.2 -> share 0.5. Exact tie.
    cells = {"cell_tie": Polygon([(0.8, 0), (1.2, 0), (1.2, 1), (0.8, 1)])}
    assignment, shares = assign_h3_to_tract(cells, _tracts())
    assert assignment["cell_tie"] == _TRACT_A  # "06037000100" < "06037000200"
    assert shares["cell_tie"][_TRACT_A] == pytest.approx(0.5)
    assert shares["cell_tie"][_TRACT_B] == pytest.approx(0.5)


def test_cell_outside_all_tracts_is_omitted():
    cells = {"cell_far": Polygon([(10, 10), (11, 10), (11, 11), (10, 11)])}
    assignment, shares = assign_h3_to_tract(cells, _tracts())
    assert "cell_far" not in assignment
    assert "cell_far" not in shares


def test_weak_majority_fraction():
    # cell_60_40 (§ above, 60% winner) is "weak" at the ADR-008 default
    # threshold (0.66). cell_in_a (100% winner) is not.
    cells = {
        "cell_in_a": Polygon([(0.1, 0.1), (0.4, 0.1), (0.4, 0.4), (0.1, 0.4)]),
        "cell_60_40": Polygon([(0.7, 0), (1.2, 0), (1.2, 1), (0.7, 1)]),
    }
    assignment, shares = assign_h3_to_tract(cells, _tracts())
    fraction = weak_majority_fraction(assignment, shares)
    assert fraction == pytest.approx(0.5)  # 1 of 2 cells is weak


def test_weak_majority_fraction_empty_assignment_is_nan():
    result = weak_majority_fraction({}, {})
    assert result != result  # NaN
