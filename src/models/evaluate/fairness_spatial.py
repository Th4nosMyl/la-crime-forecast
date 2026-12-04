"""h3 -> census tract spatial assignment (docs/decisions/
ADR-008-fairness-audit-methodology.md §5) — plurality/majority-area
overlap, deterministic tie-break, and the weak-majority robustness check.

Pure geometry over already-loaded `shapely.Polygon` objects; loading H3
cell boundaries and tract GeoJSON from disk is `fairness_data.py`'s job
(one-time ACS/TIGER fetch), not this module's.
"""

from __future__ import annotations

import h3
from shapely.geometry import Polygon
from shapely.strtree import STRtree

# ADR-008 §5 robustness check default: dominant tract covers < 66% of the
# cell's area. See ADR-008 §5's "Μετριασμός του υπολειπόμενου σφάλματος"
# for the (heuristic, pending real-data recalibration) rationale.
_DEFAULT_WEAK_MAJORITY_THRESHOLD = 0.66


def h3_cell_to_polygon(h3_cell: str) -> Polygon:
    """`h3.cell_to_boundary` returns (lat, lng) vertex tuples; `Polygon`
    expects (x, y) = (lon, lat) — this is the only place that ordering
    swap happens, so no other module needs to remember it.
    """
    boundary = h3.cell_to_boundary(h3_cell)
    return Polygon([(lng, lat) for lat, lng in boundary])


def assign_h3_to_tract(
    cell_polygons: dict[str, Polygon], tract_geoms: dict[str, Polygon]
) -> tuple[dict[str, str], dict[str, dict[str, float]]]:
    """ADR-008 §5: each h3 cell -> the census tract GEOID with the largest
    overlap area (plurality/majority-area overlap, not fractional). A
    cell with no overlap against any given `tract_geoms` (e.g. outside
    the supplied tract set) is silently omitted from both return values
    — `tract_geoms` is expected to already cover the full grid extent
    (LA County), so this is only reachable for genuinely out-of-county
    cells, not a masked error.

    Returns `(assignment, overlap_shares)`:
    - `assignment`: cell -> winning tract GEOID.
    - `overlap_shares`: cell -> {tract GEOID: fraction of the cell's own
      area overlapping that tract}, for every tract the cell touches at
      all (not just the winner) — `weak_majority_fraction` below needs
      the winner's own share, not just who won.

    Tie-break (ADR-008 §5, exact-area ties): smallest GEOID string wins.
    Tract GEOIDs are fixed-width (11-digit FIPS) so lexicographic string
    order equals numeric order.
    """
    tract_ids = list(tract_geoms.keys())
    tract_polys = [tract_geoms[t] for t in tract_ids]
    tree = STRtree(tract_polys)

    assignment: dict[str, str] = {}
    overlap_shares: dict[str, dict[str, float]] = {}
    for cell_id, cell_poly in cell_polygons.items():
        cell_area = cell_poly.area
        candidate_positions = tree.query(cell_poly)
        shares: dict[str, float] = {}
        for pos in candidate_positions:
            tract_id = tract_ids[pos]
            overlap_area = cell_poly.intersection(tract_polys[pos]).area
            if overlap_area > 0:
                shares[tract_id] = overlap_area / cell_area
        if not shares:
            continue
        max_share = max(shares.values())
        winner = min(t for t, s in shares.items() if s == max_share)
        assignment[cell_id] = winner
        overlap_shares[cell_id] = shares
    return assignment, overlap_shares


def weak_majority_fraction(
    assignment: dict[str, str],
    overlap_shares: dict[str, dict[str, float]],
    threshold: float = _DEFAULT_WEAK_MAJORITY_THRESHOLD,
) -> float:
    """ADR-008 §5 robustness check: fraction of assigned cells whose
    winning tract covers less than `threshold` of the cell's own area —
    "weak" plurality, boundary cells most exposed to the majority-area
    method's approximation error (vs. full area-weighted assignment).
    NaN if `assignment` is empty (undefined, not "0% weak").
    """
    if not assignment:
        return float("nan")
    weak = sum(
        1
        for cell_id, tract_id in assignment.items()
        if overlap_shares[cell_id][tract_id] < threshold
    )
    return weak / len(assignment)
