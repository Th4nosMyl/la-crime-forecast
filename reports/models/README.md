# Phase 5 — Real backtest results (2026-08-05)

Real run against `data/warehouse.duckdb`: ADR-007 Optuna search (30/30
trials, best trial #23, `mean_poisson_deviance=0.6987`) + outer 2023
rolling-origin backtest (12 folds × 4 categories × 2 models = 96 rows,
`backtest_metrics.json`) + pooled calibration check (`calibration_summary.json`).

## docs/00-problem-statement.md §9 — four success criteria

**1. LightGBM beats B3 on mean Poisson deviance, ≥9/12 folds**

LightGBM wins in **12/12 folds** (category=total). Mean deviance across
folds: B3=0.918, LightGBM=0.709. ✅ **Passes**, well above the 9/12
threshold.

*Note (added 2026-12-02): B3 is the baseline the criterion names, not the
strongest one. By mean deviance the per-cell historical mean (B1=0.7176)
is stronger, and LightGBM beats it by about 1.2% (12/12 folds). The
original "~23% better than B3" was inflated by the metric's 1e-9 clip on
B3's zero predictions: with predictions floored at 1e-2 the gap to B3 is
5.5%. See the top-level README (Results, Known issues) and
`reports/reanalysis_2026_12/`.*

**2. PAI@5 ≥ 3.0**

Mean PAI@5 (category=total) = **5.735**, range 5.53–5.92 across folds.
✅ **Passes**, well above threshold.

**3. Calibration — no systematic under/over-estimation at high deciles**

Pooled (n-weighted across all 12 folds) predicted vs. observed at the
top 2 deciles (`calibration_summary.json`, `_SYSTEMATIC_BIAS_THRESHOLD
= 0.10`):

| model/category | decile 8 rel. bias | decile 9 rel. bias | systematic? |
|---|---|---|---|
| LightGBM/total | +1.7% | +1.0% | **No** ✅ |
| NBGLM/total | +7.3% | −44.5% | **Yes** (see anomaly below) |

✅ **Passes** for LightGBM (the model this criterion gates) — negligible
bias at both high deciles.

**4. No feature violates §4's golden rule**

Enforced structurally, not just checked post-hoc: `src/models/train/
dataset.py`'s `_allowed_feature_columns` is an explicit prefix allow-list
against `features_cell_day`'s real schema, asserted by `tests/
test_models_dataset_feature_rules.py` (every §4-banned column excluded,
every real feature family included). ✅ **Passes** — same code compiled
this report's training runs, not a separate/parallel check.

*Note (added 2026-12-02): the criterion passes with an approved
exception. `base_rate_total` and `category_entropy` are computed once over
2020-2022 rather than as of each row's date, so training rows see values
that include later data (not a leak into the 2023 test). Removing the two
columns raises deviance from 0.7089 to 0.7143 (see
`reports/reanalysis_2026_12/`).*

## Overall: v2 formally meets all four §9 criteria (LightGBM-Poisson vs B3), the fourth with the exception noted above.

## NB GLM anomaly — folds 8, 9 (category=total)

NB GLM's mean Poisson deviance spikes at fold 8 (2.989) and fold 9
(1.238), vs. ~0.71–0.76 in every other fold. Investigated with evidence,
not left as a guess (κανόνας 6):

- **`alpha` (dispersion) is not the explanation.** Folds 8/9's alpha
  (0.2872, 0.3004) sits squarely inside the normal range (0.2576–0.3004
  across all 12 folds) — not an outlier.
- **Optimizer non-convergence is not the explanation either — checked
  directly against every committed row, not a sample.** `NBGLMFit.
  converged` (from statsmodels' own `result.mle_retvals["converged"]`)
  is `False` for **all 48 of 48 NB GLM rows** in this file's
  `backtest_metrics.json` — both fold 8/9 and every ordinary-looking
  fold. Non-convergence (per BFGS's strict criterion) is the norm for
  this feature set everywhere, not a distinguishing property of the two
  anomalous folds, which falsifies the initial hypothesis outright. (The
  `converged` field was added after the first real run; the affected 48
  NB GLM rows were re-fit with the current code — same seed, same
  subsample, deterministic — and merged in, verified to match the
  original committed `nb_glm_alpha`/`mean_poisson_deviance` values
  exactly, `max_alpha_diff=0.0`/`max_deviance_diff=0.0`, before this
  claim was written. LightGBM rows were untouched.)
- **Surviving explanation: multicollinearity-driven coefficient
  instability**, already documented (`nb_glm.fit_nb_glm`'s docstring,
  2026-08-05 OOM-incident calibration): two independent 200K-row random
  subsamples of the same training window gave near-identical
  predictions/deviance in aggregate (correlation 0.988) but wildly
  unstable *individual coefficients* on the correlated lag/roll/k-ring
  family (max relative diff 84×, not converging with more data). Folds
  8/9's particular random draw is consistent with landing in a region of
  that instability that happens to hurt held-out predictions — most
  draws don't, two out of twelve did.
- **Does not affect §9**: criterion 3 is about LightGBM (the model §9
  actually gates); NB GLM is the secondary interpretable reference point
  (docs/00-problem-statement.md §7). The instability is already flagged
  as a known limitation of this GLM's feature set, not a new concern.

## Files

- `backtest_metrics.json` — 96 rows (12 folds × 4 categories × 2 models),
  same schema as `reports/baselines/backtest_metrics.json` for direct
  concatenation.
- `calibration_summary.json` — pooled per-(model, category) calibration
  curves + high-decile bias check (`src/models/evaluate/
  calibration_report.py`).
