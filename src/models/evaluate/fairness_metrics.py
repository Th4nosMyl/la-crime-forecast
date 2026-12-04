"""Fairness audit metrics (docs/decisions/ADR-008-fairness-audit-methodology.md
§2) — pure functions over arrays of per-(h3_cell, date) rows, same "grain
decision lives in the caller" discipline as metrics.py.

Three metrics, each answering a different, explicitly separate question
(ADR-008 §2 — do not conflate them):
    disparate_impact_ratio  · "who is affected?" (descriptive, NOT bias evidence) —
                                bin's selection rate vs. the uniform-random
                                baseline (k%/100), same lift-over-baseline
                                shape as the project's own PAI, not
                                bin-vs-another-bin (2026-08-06 revision, see
                                below)
    excess_ratio            · "does flagging exceed what the bin's own
                                historical crime rate would predict?"
                                (the actual bias-beyond-risk question) —
                                bin's DIR vs. its own crime-rate ratio to
                                the grid-wide mean crime rate
    false_positive_rate     · "when the model flags here, how often is it
                                wrong?" (ADR-008 §2c, §8 bullet 2)

**2026-08-06 revision (real-report finding):** the original `disparate_
impact_ratio`/`excess_ratio` divided by a specific *reference bin*'s own
selection_rate/crime_rate. On the real backtest, the two lowest
historical-risk quintiles (q0, q1) had selection_rate=0.0 at every
operationally-used k (1%/5%/10%, q1 only reaching 0.62% at k=20%) — a
severely concentrated but real result, not a bug. Because every bin's
ratio shared that one bin's (possibly-zero) denominator, the primary
metric came out `None` for *every* bin at *every* k, not just the
reference bin itself — the whole audit's primary question went
unanswered exactly at its most interesting extreme. Fixed by removing
the single-bin-as-denominator dependency entirely: both metrics now
compare each bin against a fixed, grid-wide constant (uniform baseline
for DIR, grid mean crime rate for excess_ratio) instead of another bin.
Never structurally zero regardless of how concentrated the real
selection turns out to be. `LOWEST_RISK_BIN_LABEL` (renamed from
`REFERENCE_BIN_LABEL` — it no longer serves as anyone's denominator, it
is just the ordering label of the lowest-historical-risk quintile) is
kept only for descriptive/reporting purposes.

`flagged_mask` (the top-k% operating point) is imported from metrics.py,
not recomputed — same selection as the operational hit_rate_at_k/pai
metrics, not a second, parallel rule (ADR-008 §1).

**2026-08-06, second revision same day (ADR-008 §5's own revision
trigger fired):** `selection_rate`/`false_positive_rate` took a discrete
`bin_labels`/`bin_id` mask, implicitly assuming each h3 cell belongs to
exactly one bin via plurality/majority-area tract assignment. The real
report's `weak_majority_fraction_by_k_percent` came back 84-91% across
every k — ADR-008 §5 explicitly pre-committed that >10% triggers a
switch to area-weighted fractional assignment, not optional. Both
functions now take a continuous `bin_weight` array (each row's cell's
area-overlap fraction with the bin) instead of a boolean mask —
backward-compatible (0/1 weights reproduce the old discrete result
exactly), documented per-function below.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from src.models.evaluate.metrics import flagged_mask

__all__ = [
    "flagged_mask",
    "selection_rate",
    "disparate_impact_ratio",
    "excess_ratio",
    "false_positive_rate",
    "crime_rate_quantile_bins",
    "LOWEST_RISK_BIN_LABEL",
]

# ADR-008 §3 (corrected 2026-08-05 after an engineering-review arithmetic
# check): the constraining resource is distinct H3 cells per bin (the
# h3-cell-to-tract-to-bin assignment is static, not multiplied by pooled
# days), not flagged cell-days — ~1,488 cells total (measured grid)
# gives ~298/bin at 5 bins vs. ~149/bin at 10; quintiles is the more
# conservative of the two given unknown, possibly uneven real cell-per-
# tract counts. q0 is always the lowest-historical-crime-rate bin — a
# descriptive/ordering label only since the 2026-08-06 revision (module
# docstring), not a metric denominator.
_N_BINS_DEFAULT = 5
LOWEST_RISK_BIN_LABEL = "q0"


def selection_rate(flagged: np.ndarray, bin_weight: np.ndarray) -> float:
    """`Σ(flagged · bin_weight) / Σ(bin_weight)` (ADR-008 §5, 2026-08-06
    fractional-assignment revision). `bin_weight` is each row's h3 cell's
    area-overlap fraction with this bin's tracts (`fairness_report.py`'s
    `cell_bin_weights`) — a continuous value in [0, 1], not a boolean
    bin membership mask. Backward-compatible: `bin_weight ∈ {0, 1}`
    (discrete, single-tract assignment) reproduces the pre-revision
    definition exactly, since `Σ(flagged·w)/Σ(w)` over a 0/1 weight array
    is just `count(flagged & in_bin) / count(in_bin)`.

    NaN if the bin has zero total weight in this row set — "undefined",
    not "0 selected", same convention as `metrics.hit_rate_at_k`'s
    NaN-on-empty-denominator handling.
    """
    weight = np.asarray(bin_weight, dtype=float)
    total_weight = weight.sum()
    if total_weight == 0:
        return float("nan")
    return float((np.asarray(flagged, dtype=float) * weight).sum() / total_weight)


def disparate_impact_ratio(rate: float, k_percent: float) -> float | None:
    """ADR-008 §2a (2026-08-06 revision): `selection_rate(bin) / (k_percent
    / 100)` — the bin's selection rate against the uniform-random baseline
    (what every bin would get if flagging were spatially unrelated to
    bin), same lift-over-baseline shape as this project's own
    `metrics.pai`. `k_percent` is always a positive constant supplied by
    the caller (one of ADR-008 §1's fixed operating points, never 0), so
    this is never structurally undefined the way the old bin-vs-bin
    ratio was — `None` only when `rate` itself is NaN (the bin was empty
    in this row set, `selection_rate`'s own NaN convention), not when the
    bin simply received zero flags (0.0 is a valid, informative DIR).
    """
    if math.isnan(rate):
        return None
    return rate / (k_percent / 100.0)


def excess_ratio(
    dir_value: float | None,
    crime_rate: float,
    mean_crime_rate_overall: float,
    min_reference_rate: float,
) -> float | None:
    """ADR-008 §2b (2026-08-06 revision): `DIR(bin) / (crime_rate(bin) /
    mean_crime_rate_overall)` — the bin's own historical crime rate
    against the grid-wide mean (a fixed constant across every bin, not
    another bin's rate), instead of a specific reference bin's rate.
    `mean_crime_rate_overall` pools every tract's historical rate, so it
    is essentially never near zero even when an individual bin's own
    rate is (unlike the old formulation, whose denominator *was* a single
    bin's rate). `None` when `dir_value` is itself undefined, or when
    *this bin's own* `crime_rate` is below `min_reference_rate` — a
    near-zero numerator here still makes the crime-rate ratio (and hence
    excess_ratio) unstable for that specific bin, same epsilon-guard
    spirit as calibration_report.py's `_relative_bias`, just now applied
    to the bin being scored rather than a reference bin.
    """
    if dir_value is None or crime_rate <= 0 or crime_rate < min_reference_rate:
        return None
    if mean_crime_rate_overall <= 0:
        return None
    crime_rate_ratio = crime_rate / mean_crime_rate_overall
    return dir_value / crime_rate_ratio


def false_positive_rate(y_true: np.ndarray, flagged: np.ndarray, bin_weight: np.ndarray) -> float:
    """ADR-008 §2c, 2026-08-06 fractional-assignment revision: fraction of
    *flagged weight* in this bin with no actual incident that day —
    `Σ(flagged·bin_weight·[y_true==0]) / Σ(flagged·bin_weight)`. Same
    backward-compatible generalization as `selection_rate` above:
    `bin_weight ∈ {0, 1}` reproduces the pre-revision discrete definition
    exactly. NaN if nothing was flagged in this bin at this k —
    "undefined", not "0 errors".
    """
    y_true_arr = np.asarray(y_true, dtype=float)
    flagged_arr = np.asarray(flagged, dtype=float)
    weight = np.asarray(bin_weight, dtype=float)
    flagged_weight = flagged_arr * weight
    total_flagged_weight = flagged_weight.sum()
    if total_flagged_weight == 0:
        return float("nan")
    false_positive_weight = (flagged_weight * (y_true_arr == 0)).sum()
    return float(false_positive_weight / total_flagged_weight)


def crime_rate_quantile_bins(
    crime_rate_by_group: dict[str, float], n_bins: int = _N_BINS_DEFAULT
) -> dict[str, str]:
    """Assigns each group (census tract GEOID) to a quantile bin of its own
    `crime_rate_by_group` value, ascending — `"q0"` is always the
    lowest-crime-rate bin (`LOWEST_RISK_BIN_LABEL`, descriptive/ordering
    label only since the 2026-08-06 revision — no metric divides by it),
    regardless of how many distinct bins `pd.qcut` actually manages to
    form.

    `duplicates="drop"` (same handling as `metrics.calibration_table`):
    if many groups share the same crime_rate (common for tracts with 0
    historical incidents), `pd.qcut` cannot always form `n_bins` distinct
    edges — collapsing is the correct behavior (those groups genuinely
    tie), not an error to hide.
    """
    series = pd.Series(crime_rate_by_group, dtype=float)
    if series.nunique() < 2:
        labels = pd.Series(0, index=series.index)
    else:
        labels = pd.qcut(series, n_bins, labels=False, duplicates="drop")
    return {group: f"q{int(label)}" for group, label in labels.items()}
