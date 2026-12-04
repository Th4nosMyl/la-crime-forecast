"""src/models/evaluate/fairness_report.py — synthetic fixtures only, no
real ACS/TIGER/prediction data (same convention as every other Phase 5
fairness test)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Polygon

from src.models.evaluate.fairness_metrics import flagged_mask
from src.models.evaluate.fairness_report import _fold_pooled_flagged_mask, build_fairness_report


def test_fold_pooled_flagged_mask_differs_from_naive_global_ranking():
    """The whole point of `_fold_pooled_flagged_mask` (ADR-008 §1: flag
    within each fold separately, matching the real operational hit_rate_
    at_k/PAI grain) is that it must NOT equal a naive single top-k% over
    the pooled year. This fixture is built so the two rules provably pick
    different rows — a low-value fold and a high-value fold, k=20%:
    fold A's best row would never make a *global* top-2 (fold B's values
    dwarf it), but per-fold flagging must still flag fold A's own top row.
    """
    fold_a_preds = [1, 2, 3, 4, 5]
    fold_b_preds = [10, 20, 30, 40, 50]
    df = pd.DataFrame(
        {
            "pred": fold_a_preds + fold_b_preds,
            "fold_id": [1] * 5 + [2] * 5,
        }
    )

    per_fold_flagged = _fold_pooled_flagged_mask(df, k_percent=20.0)
    naive_global_flagged = flagged_mask(df["pred"].to_numpy(), k_percent=20.0)

    # Per-fold: fold A's own top row (value 5, index 4) MUST be flagged —
    # it is fold A's top-20%, regardless of fold B's larger values.
    assert per_fold_flagged[4]
    # Naive global top-20% of all 10 rows (n_flagged=2) is entirely from
    # fold B (values 50, 40) — fold A's best (5) does not make the cut.
    assert not naive_global_flagged[4]
    assert naive_global_flagged[9] and naive_global_flagged[8]  # values 50, 40

    # The two selection rules disagree on at least one row — proves this
    # fixture actually discriminates between them, not a coincidence.
    assert not np.array_equal(per_fold_flagged, naive_global_flagged)
    # Per-fold flags exactly one row per fold at this k (ceil(0.2*5)=1).
    assert per_fold_flagged.sum() == 2
    assert per_fold_flagged[4] and per_fold_flagged[9]


def _two_tract_fixture():
    """Two adjacent unit-square tracts (see test_models_fairness_spatial.py
    for the same convention) — tract A low historical crime rate, tract B
    high — spanning bins q0 (reference) and q4 once quintile-binned with
    only two groups (`crime_rate_quantile_bins` collapses to 2 labels
    when given 2 distinct values and n_bins=5, `duplicates="drop"`).
    """
    tract_geoms = {
        "06037000100": Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        "06037000200": Polygon([(1, 0), (2, 0), (2, 1), (1, 1)]),
    }
    cell_a = "cell_a"  # fully inside tract A
    cell_b = "cell_b"  # fully inside tract B
    assignment = {cell_a: "06037000100", cell_b: "06037000200"}
    overlap_shares = {cell_a: {"06037000100": 1.0}, cell_b: {"06037000200": 1.0}}
    historical_rates = {"06037000100": 0.01, "06037000200": 2.0}
    acs_df = pd.DataFrame(
        {
            "geoid": ["06037000100", "06037000200"],
            "NAME": ["Tract A", "Tract B"],
            "median_household_income": [120000.0, 50000.0],
            "poverty_below": [50.0, 400.0],
        }
    )
    return tract_geoms, assignment, overlap_shares, historical_rates, acs_df, cell_a, cell_b


def test_build_fairness_report_smoke():
    _tract_geoms, assignment, overlap_shares, historical_rates, acs_df, cell_a, cell_b = (
        _two_tract_fixture()
    )
    dates = pd.date_range("2023-01-01", periods=10, freq="D")
    rows = []
    for fold_id, chunk in enumerate([dates[:5], dates[5:]], start=1):
        for d in chunk:
            rows.append(
                {"h3_cell": cell_a, "date": d, "fold_id": fold_id, "y_true": 0, "pred": 0.01}
            )
            rows.append(
                {"h3_cell": cell_b, "date": d, "fold_id": fold_id, "y_true": 1, "pred": 2.0}
            )
    predictions = pd.DataFrame(rows)

    report = build_fairness_report(
        predictions,
        assignment,
        overlap_shares,
        historical_rates,
        acs_df,
        min_reference_rate=0.001,
        k_percents=[50.0],
    )

    assert report["lowest_risk_bin"] == "q0"
    per_bin = report["metrics_by_k_percent"]["50.0"]
    assert set(per_bin.keys()) == {"q0", "q4"}
    # cell_b (high pred, high historical rate) dominates flagging at k=50%.
    assert per_bin["q4"]["n_flagged_weighted"] > 0
    assert per_bin["q4"]["selection_rate"] == pytest.approx(1.0)
    # 2026-08-06 revision regression check: q0 (cell_a) gets ZERO flags at
    # this k — under the pre-revision bin-vs-reference-bin formula this
    # would have made DIR/excess_ratio None *everywhere* (q0 itself was
    # the reference). They must now be well-defined real numbers.
    assert per_bin["q0"]["n_flagged_weighted"] == pytest.approx(0.0)
    assert per_bin["q0"]["disparate_impact_ratio"] == pytest.approx(0.0)
    assert per_bin["q0"]["excess_ratio"] == pytest.approx(0.0)
    assert per_bin["q4"]["disparate_impact_ratio"] is not None
    assert per_bin["q4"]["excess_ratio"] is not None
    assert report["unassigned_cells"] == []
    assert "n_tracts" in report["acs_cross_tab_by_bin"]["q0"]
    assert report["spatial_assignment_method"].startswith("area-weighted fractional")

    # ADR-008 §4: no individual/cell-level phrasing in the fixed
    # limitations strings.
    for text in report["limitations"].values():
        assert "cell_a" not in text and "cell_b" not in text
        assert "this cell" not in text.lower()


def test_build_fairness_report_fractional_cell_splits_across_bins():
    """ADR-008 §5, 2026-08-06 revision (real-report finding: 84-91%
    weak-majority flagged cells triggered the ADR's own >10% revision
    threshold). A cell straddling two tracts in *different* bins must
    contribute fractionally to each bin's metrics, not fully to either —
    every number below is hand-computed from the known 60/40 split.
    """
    tract_geoms, assignment, overlap_shares, historical_rates, acs_df, cell_a, cell_b = (
        _two_tract_fixture()
    )
    # Straddles both tracts: 60% tract A (q0), 40% tract B (q4) — same
    # geometry/split as test_models_fairness_spatial.py's cell_60_40.
    cell_ab = "cell_ab"
    overlap_shares[cell_ab] = {"06037000100": 0.6, "06037000200": 0.4}
    assignment[cell_ab] = "06037000100"  # plurality winner, unused by the metrics themselves

    date_ = pd.Timestamp("2023-01-01")
    predictions = pd.DataFrame(
        [
            # cell_a: low pred, not flagged at k=50% (rank 3rd of 3).
            {"h3_cell": cell_a, "date": date_, "fold_id": 1, "y_true": 0, "pred": 0.01},
            # cell_b: highest pred, flagged, a real incident (not a false positive).
            {"h3_cell": cell_b, "date": date_, "fold_id": 1, "y_true": 1, "pred": 2.0},
            # cell_ab: 2nd-highest pred, flagged, no incident (a false positive).
            {"h3_cell": cell_ab, "date": date_, "fold_id": 1, "y_true": 0, "pred": 1.5},
        ]
    )

    report = build_fairness_report(
        predictions,
        assignment,
        overlap_shares,
        historical_rates,
        acs_df,
        min_reference_rate=0.001,
        k_percents=[50.0],  # ceil(0.5*3)=2 flagged: cell_b, cell_ab (not cell_a)
    )
    per_bin = report["metrics_by_k_percent"]["50.0"]

    # q0 (tract A): only cell_ab contributes (0.6 weight), and it's flagged.
    assert per_bin["q0"]["n_rows_weighted"] == pytest.approx(
        1.0 + 0.6
    )  # cell_a(1.0) + cell_ab(0.6)
    assert per_bin["q0"]["n_flagged_weighted"] == pytest.approx(0.6)  # only cell_ab's share
    assert per_bin["q0"]["selection_rate"] == pytest.approx(0.6 / 1.6)
    assert per_bin["q0"]["false_positive_rate"] == pytest.approx(1.0)  # cell_ab's y_true=0

    # q4 (tract B): cell_b (full weight, flagged, real incident) + cell_ab (0.4, flagged, FP).
    assert per_bin["q4"]["n_rows_weighted"] == pytest.approx(1.0 + 0.4)
    assert per_bin["q4"]["n_flagged_weighted"] == pytest.approx(1.0 + 0.4)
    assert per_bin["q4"]["selection_rate"] == pytest.approx(1.0)
    # FPR(q4) = (cell_ab's 0.4 FP weight) / (cell_b's 1.0 + cell_ab's 0.4 flagged weight)
    assert per_bin["q4"]["false_positive_rate"] == pytest.approx(0.4 / 1.4)
