"""src/models/evaluate/calibration_report.py — §9 criterion 3 pooling/
bias check. Synthetic backtest_metrics-shaped fixtures, no real data.
"""

from __future__ import annotations

from src.models.evaluate.calibration_report import build_calibration_report


def _row(model, category, fold_id, calibration):
    return {"model": model, "category": category, "fold_id": fold_id, "calibration": calibration}


def _well_calibrated_table():
    return [
        {"decile": d, "n": 100, "predicted_mean": float(d), "observed_mean": float(d)}
        for d in range(10)
    ]


def _biased_high_decile_table():
    table = [
        {"decile": d, "n": 100, "predicted_mean": float(d) + 1, "observed_mean": float(d) + 1}
        for d in range(8)
    ]
    # Decile 8/9: model badly under-predicts (observed >> predicted).
    table.append({"decile": 8, "n": 100, "predicted_mean": 9.0, "observed_mean": 15.0})
    table.append({"decile": 9, "n": 100, "predicted_mean": 10.0, "observed_mean": 18.0})
    return table


def test_build_calibration_report_groups_by_model_and_category():
    rows = [
        _row("LightGBM", "total", 1, _well_calibrated_table()),
        _row("LightGBM", "total", 2, _well_calibrated_table()),
        _row("NBGLM", "total", 1, _well_calibrated_table()),
    ]
    report = build_calibration_report(rows)

    assert set(report["by_model_category"].keys()) == {"LightGBM/total", "NBGLM/total"}
    assert report["by_model_category"]["LightGBM/total"]["n_folds_pooled"] == 2
    assert report["by_model_category"]["NBGLM/total"]["n_folds_pooled"] == 1


def test_build_calibration_report_well_calibrated_is_not_systematic_bias():
    rows = [_row("LightGBM", "total", 1, _well_calibrated_table())]
    report = build_calibration_report(rows)

    assert report["by_model_category"]["LightGBM/total"]["systematic_high_decile_bias"] is False


def test_build_calibration_report_flags_systematic_high_decile_bias():
    rows = [_row("LightGBM", "total", 1, _biased_high_decile_table())]
    report = build_calibration_report(rows)

    result = report["by_model_category"]["LightGBM/total"]
    assert result["systematic_high_decile_bias"] is True
    biases = {d["decile"]: d["relative_bias"] for d in result["high_decile_bias"]}
    assert biases[8] > 0  # under-prediction: observed > predicted
    assert biases[9] > 0


def _mildly_biased_high_decile_table():
    """Decile 9 alone, ~20% relative bias in isolation — small enough
    that diluting it with 3 well-calibrated folds (below) should pull
    the pooled bias back under the systematic-bias threshold.
    """
    table = [
        {"decile": d, "n": 100, "predicted_mean": float(d) + 1, "observed_mean": float(d) + 1}
        for d in range(9)
    ]
    table.append({"decile": 9, "n": 100, "predicted_mean": 10.0, "observed_mean": 12.0})
    return table


def test_build_calibration_report_pools_across_folds_before_bias_check():
    """A single mildly-biased fold should be smoothed out once pooled
    with otherwise well-calibrated folds — the point of pooling before
    checking, not checking each fold in isolation.
    """
    rows = [
        _row("LightGBM", "total", 1, _well_calibrated_table()),
        _row("LightGBM", "total", 2, _well_calibrated_table()),
        _row("LightGBM", "total", 3, _well_calibrated_table()),
        _row("LightGBM", "total", 4, _mildly_biased_high_decile_table()),
    ]
    report = build_calibration_report(rows)
    result = report["by_model_category"]["LightGBM/total"]
    assert result["n_folds_pooled"] == 4
    # 3 well-calibrated folds dilute the one mildly-biased fold below
    # the systematic-bias threshold.
    assert result["systematic_high_decile_bias"] is False


def test_build_calibration_report_does_not_dilute_a_strong_bias_away():
    """The opposite check: a bias strong enough (the fixture used
    elsewhere in this file) must still be flagged even diluted across 4
    folds — pooling must not be able to hide a real, large effect.
    """
    rows = [
        _row("LightGBM", "total", 1, _well_calibrated_table()),
        _row("LightGBM", "total", 2, _well_calibrated_table()),
        _row("LightGBM", "total", 3, _well_calibrated_table()),
        _row("LightGBM", "total", 4, _biased_high_decile_table()),
    ]
    report = build_calibration_report(rows)
    assert report["by_model_category"]["LightGBM/total"]["systematic_high_decile_bias"] is True
