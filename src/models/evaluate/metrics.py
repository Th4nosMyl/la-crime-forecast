"""Evaluation metrics (docs/00-problem-statement.md §8) — pure functions over
arrays of (y_true, y_pred). Every function pools whatever rows the caller
passes in (a fold's cell-day pairs, a single day, ...); the grain decision
lives in backtest.py, not here.

Statistical (prediction quality):
    mean_poisson_deviance (primary) · mae · rmse · calibration_table

Operational (§8, "η πραγματική αξία"):
    hit_rate_at_k · pai · pei

Fairness (census-tract overlay, ADR-008) is Phase 5, implemented in
`fairness_metrics.py`, not here — that module reuses this one's
`flagged_mask` as the shared top-k% operating point (§1 of ADR-008) rather
than a second, parallel selection rule.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _as_float_array(values) -> np.ndarray:
    return np.asarray(values, dtype=float)


def mean_poisson_deviance(y_true, y_pred, eps: float = 1e-9) -> float:
    """Mean unit Poisson deviance, `2 * mean(y*log(y/yhat) - (y - yhat))`
    (docs/00-problem-statement.md §8, primary metric). `y*log(y/yhat)` is
    defined as 0 at y=0 (the standard convention, `x*log(x) -> 0` as
    `x -> 0`). `y_pred` is clipped to `eps` (not 0) — a baseline predicting
    exactly 0 for a cell/day that actually had an incident is a real,
    legitimate failure mode (e.g. B1 on a cell with zero training-window
    history) and must produce a large-but-finite deviance, not a NaN/inf
    that would poison a mean ± std aggregate.
    """
    y_true_arr = _as_float_array(y_true)
    y_pred_arr = np.clip(_as_float_array(y_pred), eps, None)
    positive = y_true_arr > 0
    log_term = np.zeros_like(y_true_arr)
    log_term[positive] = y_true_arr[positive] * np.log(y_true_arr[positive] / y_pred_arr[positive])
    deviance = 2.0 * (log_term - (y_true_arr - y_pred_arr))
    return float(np.mean(deviance))


def mae(y_true, y_pred) -> float:
    """Mean absolute error (docs/00-problem-statement.md §8, secondary)."""
    return float(np.mean(np.abs(_as_float_array(y_true) - _as_float_array(y_pred))))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error (docs/00-problem-statement.md §8, secondary)."""
    return float(np.sqrt(np.mean((_as_float_array(y_true) - _as_float_array(y_pred)) ** 2)))


def calibration_table(y_true, y_pred, n_deciles: int = 10) -> pd.DataFrame:
    """Predicted vs. observed mean per predicted-value decile
    (docs/00-problem-statement.md §8: "Calibration plot: predicted vs
    observed ανά decile πρόβλεψης"). Deciles are `pd.qcut` bins of
    `y_pred` — `duplicates="drop"` because baselines like B0 predict the
    same scalar for every row, which collapses all 10 requested bin edges
    into one non-degenerate bin; that collapse is itself the calibration
    finding for a baseline with no ranking signal, not an error to hide.

    Returns columns: decile, n, predicted_mean, observed_mean.
    """
    df = pd.DataFrame({"y_true": _as_float_array(y_true), "y_pred": _as_float_array(y_pred)})
    if df["y_pred"].nunique() < 2:
        # every y_pred value identical (e.g. B0's single scalar): qcut
        # cannot form more than one bin edge, and returns all-NaN rather
        # than raising — collapse explicitly to one bin instead of
        # silently dropping every row via groupby's default NaN-drop.
        df["decile"] = 0
    else:
        df["decile"] = pd.qcut(df["y_pred"], n_deciles, labels=False, duplicates="drop")
    return (
        df.groupby("decile")
        .agg(
            n=("y_true", "size"),
            predicted_mean=("y_pred", "mean"),
            observed_mean=("y_true", "mean"),
        )
        .reset_index()
    )


def aggregate_calibration(fold_calibrations: list[list[dict]]) -> list[dict]:
    """Pools multiple folds' `calibration_table()` outputs (already
    `.to_dict(orient="records")`-shaped, e.g. from `reports/models/
    backtest_metrics.json`'s per-fold `"calibration"` field) into one
    calibration curve, weighted by each fold's per-decile `n` — needed
    for §9 criterion 3 ("δεν δείχνει συστηματική υπο/υπερ-εκτίμηση στα
    υψηλά deciles"), which is a statement about the pooled 2023 backtest,
    not any single fold in isolation.

    Assumes every fold used the same `n_deciles` (`conf/baselines.yml`'s
    `calibration_deciles`, one config value shared by every fold/
    category/model in this project — `evaluate_predictions`'s only
    caller of `calibration_table`) so decile indices align across folds
    before pooling. `pd.qcut`'s per-fold bin edges differ (each fold's
    own predicted-value distribution), so this pools *decile rank*
    across folds, not a single global threshold — the same
    approximation any pooled calibration plot across rolling-origin
    folds makes.
    """
    totals: dict[int, dict[str, float]] = {}
    for table in fold_calibrations:
        for row in table:
            decile = row["decile"]
            bucket = totals.setdefault(decile, {"n": 0.0, "pred_sum": 0.0, "obs_sum": 0.0})
            n = row["n"]
            bucket["n"] += n
            bucket["pred_sum"] += row["predicted_mean"] * n
            bucket["obs_sum"] += row["observed_mean"] * n
    return [
        {
            "decile": decile,
            "n": int(bucket["n"]),
            "predicted_mean": bucket["pred_sum"] / bucket["n"],
            "observed_mean": bucket["obs_sum"] / bucket["n"],
        }
        for decile, bucket in sorted(totals.items())
    ]


def flagged_mask(y_pred, k_percent: float) -> np.ndarray:
    """Boolean mask of the top-`k_percent`% rows by `y_pred`, descending.
    `math.ceil` (not floor/round): flagging strictly fewer than `k_percent`
    of rows would understate the area_flagged fraction in the PAI
    denominator below. Ties broken by stable sort on original row order —
    matters in practice only for baselines with a degenerate constant
    prediction (B0), where the "top k%" selection carries no signal and
    is effectively arbitrary by construction, not by an accidental
    ordering choice here.

    Public (no leading underscore): `src/models/evaluate/fairness_metrics.py`
    (ADR-008 §1) is a second real caller — the fairness audit reuses this
    exact top-k% operating point instead of a second, parallel selection
    rule (promoted only once that second caller
    existed, not preemptively).
    """
    y_pred_arr = _as_float_array(y_pred)
    n = len(y_pred_arr)
    n_flagged = math.ceil(k_percent / 100.0 * n)
    order = np.argsort(-y_pred_arr, kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[order[:n_flagged]] = True
    return mask


def hit_rate_at_k(y_true, y_pred, k_percent: float) -> float:
    """Fraction of total incidents captured by the top-k% flagged rows
    (docs/00-problem-statement.md §8). NaN if `y_true` sums to 0 (no
    incidents in this fold/category to capture — division by zero is a
    genuine "undefined", not a "0 hits").
    """
    y_true_arr = _as_float_array(y_true)
    total = y_true_arr.sum()
    if total <= 0:
        return float("nan")
    mask = flagged_mask(y_pred, k_percent)
    return float(y_true_arr[mask].sum() / total)


def pai(y_true, y_pred, k_percent: float) -> float:
    """Predictive Accuracy Index (docs/00-problem-statement.md §8):
    `(hits/total) / (area_flagged/total_area)`. `area_flagged/total_area`
    is exactly `k_percent/100` here because every row is one H3 cell-day
    at (approximately) equal cell area — flagging the top-k% of *rows*
    is the same as flagging the top-k% of *area* under that grid. NaN
    propagates from hit_rate_at_k when y_true sums to 0.
    """
    area_fraction = k_percent / 100.0
    return hit_rate_at_k(y_true, y_pred, k_percent) / area_fraction


def pei(y_true, y_pred, k_percent: float) -> float:
    """Predictive Efficiency Index (docs/00-problem-statement.md §8):
    `PAI / PAI_optimal`, where `PAI_optimal` ranks by `y_true` itself —
    the best any ranking of these exact rows could achieve at this
    `k_percent`. NaN if `PAI_optimal` is 0 or NaN (no incidents, or a
    degenerate optimal ranking) — dividing by an undefined/zero ceiling
    is undefined, not 0.
    """
    optimal = pai(y_true, y_true, k_percent)
    if not optimal or math.isnan(optimal) or optimal == 0:
        return float("nan")
    return pai(y_true, y_pred, k_percent) / optimal
