# Re-analysis reports (2026-12)

Machine-written JSON from the scripts in
[`analysis/reanalysis_2026_12/`](../../analysis/reanalysis_2026_12/), which
also says how to run each one, how long it takes, and what it needs.

Every file has `{"meta": ..., "results": ...}`. `meta` holds the script, UTC
time, `git_sha` of `HEAD` and whether tracked files were modified, Python and
package versions (lightgbm, pandas, duckdb, numpy, h3, scikit-learn), the seed
(42) and the input files, as repo-relative names (no absolute paths).

**Provenance.** The files were generated on 2026-12-02 with `HEAD` at
`fc758d3` (the scripts themselves were added in the commit that introduces
this folder, so they are not part of that sha). Only
`docs/REVIEW.md` (a project review log, not in the public branch) differed from
`HEAD`, as recorded in each file's `modified_tracked`.

The `git_sha` values refer to the project's internal history, which is not published here; the scripts are in `analysis/reanalysis_2026_12/`.

## File ↔ script ↔ what it shows

| File | Script | Shows |
|---|---|---|
| `clip_sensitivity.json` | `clip_sensitivity.py` | Deviance vs clip `eps`; zero predictions |
| `asof_shift.json` | `asof_shift.py` | One-day as-of shift, per fold |
| `static_ablation.json` | `static_ablation.py` | LightGBM without the two static features |
| `fairness_b1.json` | `b1_fairness.py` | Fairness audit on B1 vs LightGBM control |
| `base_rate_vs_b1.json` | `base_rate_vs_b1.py` | `base_rate_total` vs B1 |
| `resolution9_cells.json` | `resolution9_cells.py` | Cells and zero share, H3 res 8 vs 9 |
| `v1_centroid_distance.json` | `v1_centroid_distance.py` | v1 distance to the area's mean coordinate |

## Number → source

| Number in the docs | File | Key (`results.` …) |
|---|---|---|
| B3 predicts exactly zero for 18.1% of cell-days | `clip_sensitivity.json` | `total/B3.pct_pred_zero` (18.07) |
| …and 0.49% of cell-days are zero with a crime | `clip_sensitivity.json` | `total/B3.pct_pred_zero_with_event` (0.486) |
| Gap to B3 is 5.5% at clip 1e-2 (22.8% at 1e-9) | `clip_sensitivity.json` | `lgbm_gain_pct_vs_baseline_by_eps.B3` (`0.01`: 5.47, `1e-09`: 22.78) |
| Gap to B1 is 1.1–1.2% at every clip value | `clip_sensitivity.json` | `lgbm_gain_pct_vs_baseline_by_eps.B1` (1.14 to 1.21) |
| B3 MAE 0.379 | `clip_sensitivity.json` | `total/B3.mae` |
| Deviance 0.7089 → 0.7094 (+0.064%) with the one-day shift | `asof_shift.json` | `mean_dev_committed`, `mean_dev_asof`; +0.064% is `mean_of_fold_delta_pct` |
| Still beats B1 in 12 of 12 folds | `asof_shift.json` | `folds_beating_b1_asof` |
| Shifted features differ from the originals only downward | `asof_shift.json` | `monotonicity_check` (168 columns, 0 violations; `*roll_std*` excluded) |
| Unpatched control refit equals committed backtest | `asof_shift.json` | `control_unpatched_vs_committed` |
| Deviance 0.7143 without the static features | `static_ablation.json` | `mean_dev_ablated` |
| Gain over B1 falls from 1.2% to 0.46% | `static_ablation.json` | `gain_vs_b1_pct_full`, `gain_vs_b1_pct_ablated` |
| Without them, beats B1 in 11 of 12 folds (fold 5 does not) | `static_ablation.json` | `folds_ablated_beats_b1`, `fold_ids_ablated_not_beating_b1` |
| `base_rate_total` correlates 0.998 with B1 | `base_rate_vs_b1.json` | `b1_train_end_2022-12-31.pearson` (0.9978) |
| …0.995 against B1 fitted to 2023-11-30 | `base_rate_vs_b1.json` | `b1_train_end_2023-11-30.pearson` (0.9946) |
| Excess ratio, top quintile, k=5: LightGBM 3.90, B1 4.12 | `fairness_b1.json` | `excess_ratio_q4_k5.lgbm_control`, `.b1` |
| Mean distance 2.53 km (median 2.23, p90 4.72); 989,349 rows, 21 areas | `v1_centroid_distance.json` | `mean_km`, `median_km`, `p90_km`, `rows`, `areas` |
| Resolution 8: 1,488 cells, 77.6% zero cell-days | `resolution9_cells.json` | `res8/strict_asof` |
| Resolution 9: 7,563 cells (7,568 with `date_occ` only), 94.2% zero | `resolution9_cells.json` | `res9/strict_asof`, `res9/date_occ_only` |

**Repeatability.** The full set was generated twice from scratch on the same
machine. Differences between the two runs are at float precision: refits
(`asof_shift`, `static_ablation`) differ by at most 1.6e-16 in deviance (the
largest relative difference in any refit-derived number is 3.5e-13);
`fairness_b1`, `base_rate_vs_b1`, `resolution9_cells` and
`v1_centroid_distance` are identical; the only difference above 1e-12 in
`clip_sensitivity` is an absolute 6e-15 in a KDE minimum prediction. The
control refits of folds 1 and 8 equal the committed backtest to 1.1e-16.

Notes on single numbers:

- **+0.064% vs +0.065%.** The docs quote +0.064%, the mean of the 12 per-fold
  relative changes (`mean_of_fold_delta_pct`, 0.0645). The relative change of
  the two means (0.708905 → 0.709366) is 0.065% (`mean_delta_pct`, 0.0650).

- **0.998 vs 0.995.** `base_rate_total` is computed over 2020–2022, so the
  matching B1 is the one fitted to the end of 2022 (0.998). B1 fitted to the
  last backtest fold's train end (2023-11-30) gives 0.995. The README sentence
  refers to the first.
- **1,488 vs 1,489 cells.** The grid keeps a cell with at least 5 in-scope
  incidents in 2020–2022. The repo's rule is strict as-of: `date_rptd` must also
  be ≤ 2022-12-31 (`warehouse/models/marts/dim_h3_cell.sql`), which gives
  1,488 and equals the panel. Counting by `date_occ` only gives 1,489: one cell
  whose train-window incidents were partly reported after 2022-12-31
  (`8829a56319fffff`: 6 incidents occurred in the window, 4 of them reported by
  2022-12-31). Both counts are in `resolution9_cells.json`.
- **`static_ablation.json`:** `n_feature_columns_ablated` (216) counts the
  allow-listed columns only: 218 with the two static ones. Four calendar
  columns are added separately (222 in the full model, 220 in the ablation).
- **Zero-B1 cell.** One grid cell (`8829a1d4adfffff`) has a B1 prediction of
  exactly 0 when B1 is fitted to the end of 2022: its 32 incidents in 2020–2022
  all fall before the effective train start (2020-12-30, ADR-006 cold start).
  It is counted in `cells_with_b1_zero` and excluded from
  `mean_abs_rel_diff_pct_excl_b1_zero`.
- The v1 input file is not committed (see the scripts README).
