"""app/lib/reports.py — §9 success-criteria computation, extracted from
app/pages/3_Model_Card.py's inline logic (Phase 7 UI/UX pass). Only the
pure computation functions are tested here (no real report files, no
Streamlit runtime) — `load_reports`/`load_json_report` are thin I/O
wrappers around already-tested-elsewhere JSON files.
"""

from __future__ import annotations

import pytest

from app.lib.reports import (
    build_criteria_frames,
    compute_category_criteria,
    primary_k_percent_bin_metric,
)


def _rows():
    lgbm_rows = [
        {
            "model": "LightGBM",
            "category": "total",
            "fold_id": i,
            "mean_poisson_deviance": 0.70,
            "pai": {"5": 5.0 + 0.1 * i},
        }
        for i in range(1, 4)
    ]
    # fold 2: LightGBM does NOT beat B3 (0.70 vs 0.60) — folds_won must be 2/3, not 3/3.
    b3_rows = [
        {"baseline": "B3", "category": "total", "fold_id": 1, "mean_poisson_deviance": 0.90},
        {"baseline": "B3", "category": "total", "fold_id": 2, "mean_poisson_deviance": 0.60},
        {"baseline": "B3", "category": "total", "fold_id": 3, "mean_poisson_deviance": 0.95},
        # A B0 row for the same folds/category — must be excluded by the
        # baseline == "B3" filter, same as Model Card's original logic.
        {"baseline": "B0", "category": "total", "fold_id": 1, "mean_poisson_deviance": 0.01},
    ]
    calibration = {
        "by_model_category": {
            "LightGBM/total": {"systematic_high_decile_bias": False},
        }
    }
    return lgbm_rows, b3_rows, calibration


def test_compute_category_criteria_counts_folds_won_and_mean_pai():
    lgbm_rows, b3_rows, calibration = _rows()
    lgbm_df, b3_df = build_criteria_frames(lgbm_rows, b3_rows)

    result = compute_category_criteria(lgbm_df, b3_df, calibration, "total")

    assert result["category_label"] == "total"
    assert result["n_folds"] == 3
    assert result["folds_won"] == 2
    assert result["mean_pai_5"] == pytest.approx(5.2)
    assert result["systematic_bias"] is False


def test_compute_category_criteria_missing_calibration_key_returns_none():
    lgbm_rows, b3_rows, calibration = _rows()
    lgbm_df, b3_df = build_criteria_frames(lgbm_rows, b3_rows)

    result = compute_category_criteria(lgbm_df, b3_df, calibration, "violent")

    assert result["systematic_bias"] is None
    assert result["n_folds"] == 0


def test_primary_k_percent_bin_metric_uses_report_own_k_not_a_hardcoded_literal():
    """Regression for the exact bug shape flagged in review: a hardcoded
    "5.0" key would silently break (KeyError or wrong bin) if the report's
    own primary_k_percent ever changes without this literal changing too.
    Uses k=10.0 here specifically so a stray "5.0" hardcoded in the
    implementation would fail this test.
    """
    fairness = {
        "primary_k_percent": 10.0,
        "metrics_by_k_percent": {
            "10.0": {"q4": {"excess_ratio": 3.9, "disparate_impact_ratio": 10.78}},
        },
    }

    assert primary_k_percent_bin_metric(fairness, "q4", "excess_ratio") == pytest.approx(3.9)
