"""src/models/evaluate/fairness_metrics.py — ADR-008 §2 metrics. Synthetic
fixtures, no real ACS/TIGER/model data (same convention as
test_models_calibration_report.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.models.evaluate.fairness_metrics import (
    LOWEST_RISK_BIN_LABEL,
    crime_rate_quantile_bins,
    disparate_impact_ratio,
    excess_ratio,
    false_positive_rate,
    flagged_mask,
    selection_rate,
)


def test_flagged_mask_reexported_from_metrics():
    # Same selection metrics.hit_rate_at_k/pai already use — ADR-008 §1:
    # the fairness audit reuses the operational top-k% point, not a
    # second rule.
    y_pred = [5, 1, 4, 2, 3]
    mask = flagged_mask(y_pred, k_percent=40)  # ceil(0.4*5) = 2
    assert mask.sum() == 2
    assert mask[0] and mask[2]  # the two largest values (5, 4)


def test_selection_rate_basic_discrete_weights():
    # bin_weight in {0,1} reproduces the pre-revision discrete definition.
    flagged = np.array([True, False, True, False])
    q0_weight = np.array([1.0, 1.0, 0.0, 0.0])
    q1_weight = np.array([0.0, 0.0, 1.0, 1.0])
    assert selection_rate(flagged, q0_weight) == pytest.approx(0.5)
    assert selection_rate(flagged, q1_weight) == pytest.approx(0.5)


def test_selection_rate_fractional_weights():
    # 2026-08-06 second revision (ADR-008 §5 fractional assignment): a
    # single flagged row split 60/40 across two bins contributes 0.6 to
    # one bin's numerator/denominator and 0.4 to the other, not 1.0 to
    # both (which would double-count it).
    flagged = np.array([True, False])
    # row 0: flagged, 60% in this bin. row 1: not flagged, 100% in this bin.
    bin_weight = np.array([0.6, 1.0])
    # numerator = 1*0.6 + 0*1.0 = 0.6; denominator = 0.6 + 1.0 = 1.6
    assert selection_rate(flagged, bin_weight) == pytest.approx(0.6 / 1.6)


def test_selection_rate_nan_when_bin_weight_all_zero():
    flagged = np.array([True, False])
    bin_weight = np.array([0.0, 0.0])
    assert np.isnan(selection_rate(flagged, bin_weight))


def test_disparate_impact_ratio_basic():
    # selection_rate=0.10 at k=5% -> lift of 2x over the 5% uniform baseline.
    assert disparate_impact_ratio(0.10, k_percent=5.0) == pytest.approx(2.0)


def test_disparate_impact_ratio_zero_is_well_defined_not_none():
    # 2026-08-06 revision: a bin that receives literally zero flags is a
    # valid, informative DIR=0.0 — no longer None (the pre-revision bug:
    # zero selection in the *reference* bin made every bin's ratio None).
    assert disparate_impact_ratio(0.0, k_percent=5.0) == pytest.approx(0.0)


def test_disparate_impact_ratio_none_when_bin_empty():
    assert disparate_impact_ratio(float("nan"), k_percent=5.0) is None


def test_excess_ratio_approx_one_when_flagging_proportional_to_risk():
    # DIR mirrors exactly this bin's crime-rate ratio to the grid mean
    # -> flagging is proportional to measured risk, not excessive.
    dir_value = 4.0
    crime_rate = 8.0
    mean_crime_rate_overall = 2.0  # ratio 4.0, same as dir_value
    result = excess_ratio(dir_value, crime_rate, mean_crime_rate_overall, min_reference_rate=0.01)
    assert result == pytest.approx(1.0)


def test_excess_ratio_above_one_when_flagging_exceeds_risk_gap():
    dir_value = 8.0
    crime_rate = 8.0
    mean_crime_rate_overall = 2.0  # crime-rate ratio 4.0, DIR is double that
    result = excess_ratio(dir_value, crime_rate, mean_crime_rate_overall, min_reference_rate=0.01)
    assert result == pytest.approx(2.0)


def test_excess_ratio_well_defined_when_dir_is_zero():
    # 2026-08-06 revision: the bin's own crime_rate is what's guarded now
    # (not a separate reference bin's rate) -> DIR=0 with a healthy
    # crime_rate still resolves to a real number, not None.
    result = excess_ratio(0.0, crime_rate=8.0, mean_crime_rate_overall=2.0, min_reference_rate=0.01)
    assert result == pytest.approx(0.0)


def test_excess_ratio_none_when_dir_undefined():
    assert excess_ratio(None, 8.0, 2.0, min_reference_rate=0.01) is None


def test_excess_ratio_none_when_this_bins_own_rate_below_floor():
    # 2026-08-06 revision: the guard now applies to *this bin's* crime_rate
    # (the numerator), not a reference bin's rate — near-zero here still
    # makes the ratio artificially unstable, guarded to None.
    result = excess_ratio(
        4.0, crime_rate=0.001, mean_crime_rate_overall=2.0, min_reference_rate=0.01
    )
    assert result is None


def test_false_positive_rate_basic_discrete_weights():
    y_true = np.array([0, 1, 0, 0])
    flagged = np.array([True, True, True, False])
    weight = np.array([1.0, 1.0, 1.0, 1.0])
    # 3 flagged, 2 of them (index 0, 2) have y_true == 0 -> FPR 2/3
    assert false_positive_rate(y_true, flagged, weight) == pytest.approx(2 / 3)


def test_false_positive_rate_fractional_weights():
    # row 0: flagged, y_true==0 (false positive), 60% weight in this bin.
    # row 1: flagged, y_true==1 (hit), 100% weight in this bin.
    y_true = np.array([0, 1])
    flagged = np.array([True, True])
    weight = np.array([0.6, 1.0])
    # flagged_weight = [0.6, 1.0], total = 1.6; fp_weight = 0.6 (row 0 only)
    assert false_positive_rate(y_true, flagged, weight) == pytest.approx(0.6 / 1.6)


def test_false_positive_rate_nan_when_nothing_flagged_in_bin():
    y_true = np.array([0, 1])
    flagged = np.array([False, False])
    weight = np.array([1.0, 1.0])
    assert np.isnan(false_positive_rate(y_true, flagged, weight))


def test_crime_rate_quantile_bins_reference_is_lowest():
    crime_rate_by_tract = {"t1": 0.0, "t2": 5.0, "t3": 10.0, "t4": 15.0, "t5": 20.0}
    bins = crime_rate_quantile_bins(crime_rate_by_tract, n_bins=5)
    assert bins["t1"] == LOWEST_RISK_BIN_LABEL
    assert bins["t5"] == "q4"


def test_crime_rate_quantile_bins_collapses_when_all_equal():
    crime_rate_by_tract = {"t1": 1.0, "t2": 1.0, "t3": 1.0}
    bins = crime_rate_quantile_bins(crime_rate_by_tract, n_bins=5)
    assert set(bins.values()) == {LOWEST_RISK_BIN_LABEL}
