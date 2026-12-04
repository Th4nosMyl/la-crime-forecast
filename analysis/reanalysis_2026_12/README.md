# Re-analysis checks (2026-12)

Scripts behind the figures in the top-level README ("Known issues and
limitations", "Results") that are not in the original backtest reports. Each
script writes exactly one JSON file into
[`reports/reanalysis_2026_12/`](../../reports/reanalysis_2026_12/), which also
holds the table "number → file → key".

Nothing here changes repo code or the warehouse. Scripts open
`data/warehouse.duckdb` read-only. Two of them apply **runtime patches** to
imported repo modules (never written to disk), described below.

## What each script checks

| Script | Checks | Runtime patch? | Time |
|---|---|---|---|
| `clip_sensitivity.py` | Mean per-fold Poisson deviance of B0–B4 and LightGBM at clip `eps` from 1e-9 to 1e-1; share of exactly-zero predictions | no | ~1 min |
| `base_rate_vs_b1.py` | Correlation of the static feature `base_rate_total` with B1 predictions | no | seconds |
| `resolution9_cells.py` | Grid size and zero share at H3 resolution 8 vs 9; why 1,488 vs 1,489 cells | no | seconds |
| `b1_fairness.py` | The ADR-008 fairness audit run on B1 predictions, next to a LightGBM control | no | seconds |
| `v1_centroid_distance.py` | v1: distance from an incident to the mean coordinate of its LAPD area | no | seconds |
| `asof_shift.py` | One-day as-of shift: features from reports known by end of *t−1*, LightGBM refit on 12 folds | **yes**: `asof_predicate` → `date_rptd <= t − 1 DAY` in `src.features.lags` and `src.features.rolling`, and the warehouse path (a copy) | ~35 min, +2.5 GB |
| `static_ablation.py` | LightGBM refit without `base_rate_total` and `category_entropy` | **yes**: `dataset._EXACT_ALLOWED_COLUMNS = set()` | ~30 min |

Times are from the run recorded in the reports (one machine, 14 GB RAM, folds
run one at a time). `asof_shift.py` has stages (`build`, `check`, `fit`,
`control`, `report`): build ~3 min, fit ~28 min, control ~4 min. The control
refits folds 1 and 8 with no patch and compares them to the committed backtest.

## How to run

From the repo root, with the project environment (`uv sync`):

```
.venv/bin/python -m analysis.reanalysis_2026_12.clip_sensitivity
.venv/bin/python -m analysis.reanalysis_2026_12.base_rate_vs_b1
.venv/bin/python -m analysis.reanalysis_2026_12.resolution9_cells
.venv/bin/python -m analysis.reanalysis_2026_12.b1_fairness
.venv/bin/python -m analysis.reanalysis_2026_12.v1_centroid_distance [path/to/LAPD-Dataset-Cleaned.csv]
for s in build check fit control report; do
  .venv/bin/python -m analysis.reanalysis_2026_12.asof_shift $s
done
.venv/bin/python -m analysis.reanalysis_2026_12.static_ablation
```

Intermediate files (the warehouse copy, per-fold metrics, B1 predictions) go to
`data/reanalysis_2026_12/`, which is gitignored.

## What you need, and the limits of reproducing

- **`data/warehouse.duckdb`** is not in the repo. It is built by the pipeline
  (`make orchestrate`, a live Socrata pull). If the API returns a different
  vintage of the data, the numbers will differ. The reports were produced from
  the warehouse used for the committed backtest (ADR-006 cutoff, registry and
  tuned parameters in `reports/models/lgbm_tuned_params.json`).
- **`v1_centroid_distance.py`** needs `reference/LAPD-Dataset-Cleaned.csv`, the
  v1 dataset. It is **not committed** (gitignored, 421 MB), so this one cannot
  be reproduced from a fresh clone. The report keeps the row and area counts so
  the input can be recognised.
- `b1_fairness.py` also needs the ACS and tract files under `data/external/`
  that the ADR-008 audit uses.
- Refits are deterministic to float precision on the same machine and package
  versions (the report metadata lists them). Other platforms may differ in the
  last digits.
- `b1_fairness.py` sorts B1 predictions into a fixed row order before the audit.
  B1 predicts one constant per cell, so the top-k% cut has ties and
  `flagged_mask` breaks them by row order, which the warehouse join does not
  fix. Without the sort, B1 audit numbers at k=5 (false-positive rate) and k=20
  moved by up to ~7e-4 (relative) between runs. The headline (excess ratio of
  the top quintile at k=5) does not change.
