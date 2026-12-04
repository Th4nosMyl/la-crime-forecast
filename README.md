# LA Crime Forecast (v2)

Urban crime risk forecasting for Los Angeles: daily crime-risk intensity per H3 grid cell (resolution 8, 1,488 cells) and per crime category (violent / property / vehicle). This is a full methodological redo of an earlier thesis project (v1, 2025). See [v1 vs v2](#v1-vs-v2-what-changed-and-why) below for what was wrong the first time and how v2 addresses it.

Worth saying up front: this is **not** a "predict the exact location of the next crime" tool. It predicts a spatial risk surface. Full framing is in [`docs/00-problem-statement.md`](docs/00-problem-statement.md).

**Status:** paused since August 2026. The results section was revised in December 2026 after a re-analysis of the evaluation (see [Known issues](#known-issues-and-limitations)).

## Results

Rolling-origin backtest on 2023, 12 monthly folds, total category. Committed metrics are in [`reports/models/README.md`](reports/models/README.md).

| Model | Mean Poisson deviance | PAI@5 | MAE |
|---|---|---|---|
| B1: per-cell historical mean | 0.7176 | 5.61 | 0.385 |
| B3: rolling 28-day mean (the baseline named in the success criteria) | 0.9181 | 5.61 | 0.379 |
| LightGBM-Poisson | **0.7089** | **5.73** | 0.386 |

**How to read this.** The strongest baseline by deviance is the simple per-cell historical mean (B1), not the rolling 28-day mean (B3) that the success criteria were written against. On MAE, B3 is best (0.379) and LightGBM is slightly worse than both B1 and B3; on PAI@5, B1 and B3 are within about 0.12–0.13 of LightGBM. LightGBM beats B1 by about **1.2%** in deviance, in 12 of 12 folds (for the violent category the gain is about 0.4%, 11 of 12 folds). This is a small, consistent gain from one test year with no confidence interval, so treat it as small rather than established.

An earlier version of this README reported "~23% better than the baseline". That number compares against B3 and is largely an artefact of the metric: B3 predicts exactly zero for 18.1% of cell-days, and the deviance function clips predictions at 1e-9, so the few rows where it predicted zero and a crime occurred are scored as huge misses. With predictions floored at 1e-2 the gap to B3 is 5.5%. The gap to B1 stays at 1.1–1.2% at every clip value.

The success criteria in `docs/00-problem-statement.md` §9 (beat B3 in ≥9/12 folds, PAI@5 ≥ 3.0, no systematic bias in the top deciles, no feature that breaks the "known at time t" rule) all formally pass, but they do not separate the model from a trivial baseline: B1, B2 and B3 also reach PAI@5 ≈ 5.61. Calibration is good for LightGBM: it under-predicts by 1.7% and 1.0% in the two highest deciles.

Comparability caveat, and it matters: the `violent` category includes non-UCR-Part-I codes: simple assault/battery (624/626) and brandish weapon (761). Don't compare the PAI/PEI/hit-rate numbers here with published predictive-policing papers, most of which use a narrower UCR Part I violent definition. A larger, denser target population inflates these metrics on its own, independent of model quality. Full rationale in [`docs/decisions/ADR-002-crime-taxonomy.md`](docs/decisions/ADR-002-crime-taxonomy.md#comparability--μην-συγκρίνεις-απευθείας-με-ucr-part-i-violent), §Comparability.

## Known issues and limitations

The figures below that are not in the original backtest reports come from the checks in [`reports/reanalysis_2026_12/`](reports/reanalysis_2026_12/) (scripts in [`analysis/reanalysis_2026_12/`](analysis/reanalysis_2026_12/)).

- **One-day as-of misalignment.** The features for day *t* include incidents reported up to and including day *t*, while the target is day *t* itself; a forecaster at the start of day *t* would not have those reports. Rebuilding the features with reports known only up to *t−1* changes mean deviance from 0.7089 to 0.7094 (+0.064%); LightGBM still beats B1 in 12 of 12 folds.
- **Two static features break the as-of rule inside the training set.** `base_rate_total` and `category_entropy` are computed once over 2020–2022. This is not a leak into the 2023 test, but training rows from earlier years see values computed with later data. Removing them raises deviance to 0.7143, and the gain over B1 falls from 1.2% to 0.46%. `base_rate_total` correlates 0.998 with B1, so the model largely starts from the per-cell mean.
- **One test year, reused.** The data stops in 2023 (see below), so 2023 is the only test year, and it was used in several reruns. There is no gap (embargo) between training and test periods, and training labels are fully matured, unlike in live use.
- **Source change in March 2024.** LAPD changed record systems; violent counts in the data fall by about 94% afterwards. Everything after 2023-12-31 is excluded (ADR-003), so nothing can be evaluated after 2023.
- **Hyperparameters were tuned on the total category only** (8 inner folds in 2022) and reused for the other categories (ADR-007).
- **The fairness audit measures concentration, not fairness.** Its bins are defined by historical crime rate. The top-5% concentration is similar for LightGBM (excess ratio 3.90) and for B1 (4.12), so it reflects where crime has historically been rather than the model.
- **The demo shows historical days only.** The production model is fitted on data up to 2023-12-31 (`PRODUCTION_TRAIN_END`, `src/models/train/publish.py:41`, used in `flows/pipeline.py:96`), and the app's `build_predict_matrix` (`src/models/train/dataset.py:175`, inner join with `panel_cell_day` at line 143) only returns days that exist in the panel, so the days shown in the app are days it was trained on (apart from the first 364 days, which are excluded from training). It does not show performance on new days.

## Quickstart

```bash
uv sync
uv run pre-commit install    # or: make setup
make orchestrate             # full pipeline: ingest -> dbt -> features -> train -> publish
make app                     # Streamlit UI: Risk Map / Cell Drill-down / Model Card
```

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/). `data/` (bronze parquet, `warehouse.duckdb`, MLflow registry) is entirely gitignored, so a fresh clone starts with none of it: `make app` on its own will fail until `make orchestrate` has populated `data/warehouse.duckdb` and registered at least one model in MLflow. `make orchestrate` needs a live Socrata API pull. The committed `reports/` metrics and fairness artifacts can be read directly, without running the pipeline.

## Architecture

```
Socrata API → bronze (raw parquet, immutable)
            → staging/intermediate (dbt views, data/warehouse.duckdb)
            → marts (dim_h3_cell, dim_date, fct_incident, panel_cell_day)
            → features (lags, rolling windows, k-ring spatial neighbors)
            → models (5 baselines + LightGBM-Poisson, tuned via Optuna)
            → reports (metrics JSON + fairness audit) + Streamlit app
```

The pipeline runs as a single Prefect flow (`make orchestrate`), triggered manually. There is no cron, since the source dataset itself is frozen (see [`ADR-009`](docs/decisions/ADR-009-orchestration-mlflow-registry.md)). Model versions live in MLflow; the app serves the latest registered version per category. Full stack and repo layout: [`docs/01-plan.md`](docs/01-plan.md).

## Methodology

Development happened in phases, each gated on an approved plan (plan-then-code) and explicit acceptance criteria; see [`docs/01-plan.md`](docs/01-plan.md). Every substantial modeling or scope decision has a written ADR under [`docs/decisions/`](docs/decisions/). Constraints that hold across every phase:

- **Temporal validation only.** Rolling-origin backtest with expanding windows; never a random or shuffled split.
- **No post-hoc features.** Nothing known only after an incident (weapon, premises, victim demographics, MO codes, case status) goes into the model.
- **No administrative-ID features.** LAPD area/district/precinct is never used as a spatial feature (proxy leakage, and it hurts transferability to other cities).
- **Baseline-first.** No model is evaluated without a comparison to the baselines in `docs/00-problem-statement.md` §6.
- **No coordinate regression.** The target is risk intensity per grid cell and day, never exact lat/lon.

## v1 vs v2: what changed and why

v1 and v2 don't solve the same problem (v1 regressed exact lat/lon coordinates and classified crime type using post-hoc features; v2 predicts risk intensity per cell and day), so no single metric puts them head to head. The table compares them mistake by mistake, from [`docs/02-postmortem-v1.md`](docs/02-postmortem-v1.md):

| # | v1 mistake | v1 result | v2 fix |
|---|---|---|---|
| 1 | Exact lat/lon as a regression target | Mean Haversine error 0.44 km, falling to 0.12 km with `lapd_area_id` as a feature. The cause of the drop is not established (an earlier explanation, that the model returned the area centroid, does not hold: the mean distance from an incident to the mean coordinate of its area's incidents is 2.53 km) | Risk intensity per H3 cell; no coordinate target |
| 2 | Crime-type classification with post-hoc features (weapon, premises, MO codes) | Macro-F1 0.56, plausible-looking only because the leakage was not severe enough to be obviously wrong | Post-hoc fields banned; "what" answered as a count per category per cell |
| 3 | SMOTEENN/undersampling to balance classes | Distorted the class prior and therefore calibration; class imbalance is signal here, not noise | No resampling; Poisson objective, built for naturally imbalanced count data |
| 4 | No baselines; models compared only to each other | No way to tell whether a metric was any good | 5 baselines, written and evaluated before any ML model |
| 5 | Global KDE computed once over the full 2020–2024 dataset, used as a feature | Leaked future crime density into every historical row | As-of features built from a reporting table (with the exception of two static features; see Known issues) |
| 6 | Space encoded as `lapd_area_id` + distance from center | Missed near-repeat victimization | H3 k-ring neighborhood features across multiple lags |
| 7 | Hyperparameter search with shuffled CV | Selected parameters overfit to a scenario that does not exist in production | Optuna with 8 custom expanding-window monthly inner folds inside the training window (2022 only) |

v2's measured result is in [Results](#results) above. Fairness-audit details and further limitations are in [`docs/model-card.md`](docs/model-card.md).
