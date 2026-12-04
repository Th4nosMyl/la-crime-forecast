# Model Card — LightGBM-Poisson (LA Crime Forecast v2)

For current numbers, use the live version of this card: `make app` → "Model Card" page (`app/pages/3_Model_Card.py`). That page reads every metric directly from the committed report artifacts (`reports/models/backtest_metrics.json`, `calibration_summary.json`, `reports/models/fairness/fairness_report.json`) and re-renders them on every run — it's the source of truth, not this document. What follows is the reference material that doesn't fit a Streamlit page: intended use, data provenance, and the caveats that have to travel with this model wherever its numbers get cited (a paper, a README, a slide) outside the app itself.

## Intended use

Predicts crime-risk intensity — a relative ranking of which grid cells/timesteps are higher-risk than others — for allocating patrol resources across a city, at the H3-cell × day granularity described in [`docs/00-problem-statement.md`](00-problem-statement.md) §1–2. It does not predict the exact location or time of a specific crime, and isn't validated for any decision more granular than "these cells warrant more attention on this day." That means: not validated for individual stop/search decisions, sentencing, or any person-level determination.

## Data provenance

Source is LAPD open-data incident reports via the Socrata API (see [`ingestion/`](../ingestion/)) — one frozen historical pull. [`ADR-003`](decisions/ADR-003-reporting-delay-and-ingestion.md) documents why the dataset is treated as static rather than continuously re-ingested, and the reporting-delay cutoff used to decide which recent days count as "usable."

Spatial scope comes from [`ADR-004`](decisions/ADR-004-la-bbox.md) (bounding box) and [`ADR-006`](decisions/ADR-006-cold-start-exclusion.md) (cold-start cell exclusion). The target taxonomy — which raw crime codes map to `violent`/`property`/`vehicle`/excluded — is defined in [`ADR-002`](decisions/ADR-002-crime-taxonomy.md), which is also where the comparability caveat below comes from.

Worth keeping in mind throughout: every incident-derived record is administrative reporting data, not a direct observation of crime occurrence. It reflects what was reported to police, not necessarily what happened. [`ADR-002` §Threats to validity](decisions/ADR-002-crime-taxonomy.md#threats-to-validity--αδικήματα-εντός-scope-με-γνωστή-υπο-αναφορά) covers the known differential under-reporting patterns (domestic violence, sexual offenses, simple assault between acquaintances) that this spatial distribution inherits.

## Comparability caveat (ADR-002) — read this before citing any PAI/PEI/hit-rate number

The `violent` category includes non-UCR-Part-I codes: simple assault/battery (**624**, **626**) and brandish weapon (**761**). Any comparison of this project's PAI/PEI/hit-rate numbers against published predictive-policing literature — which typically uses a narrower UCR Part I violent definition (homicide, rape, robbery, aggravated assault only) — is not directly comparable. A larger, denser target population (624/626 alone are >12% of the raw dataset) typically inflates these metrics regardless of model quality, because simple assault/battery incidents cluster spatially more strongly (near-repeat, same household/neighborhood) than something like robbery does. Full rationale in [`ADR-002` §Comparability](decisions/ADR-002-crime-taxonomy.md#comparability--μην-συγκρίνεις-απευθείας-με-ucr-part-i-violent) — this paragraph should never be restated more weakly than the source.

## Fairness audit

Full methodology in [`ADR-008`](decisions/ADR-008-fairness-audit-methodology.md); current numbers live on the Model Card page ("Fairness audit" section). Below is a summary of the audit's own stated limitations, carried over verbatim in meaning from `reports/models/fairness/fairness_report.json`'s `limitations` field — not paraphrased down:

- **Ecological correlation only** — every number is a tract-level (ACS vintage) correlation between algorithmic flagging and tract socioeconomic composition. None of it describes an individual person, address, or specific H3 cell's demographic identity.
- **No causal claim** — disparate impact ratio and excess ratio describe spatial association, not causation, and are not evidence that the model uses or is aware of demographic data (demographics are never a model input).
- **MAUP (modifiable areal unit problem)** — census tract boundaries are administrative, not natural; a different tract vintage or boundary definition could shift these numbers without any change in the underlying cell-level predictions.
- **Spatial assignment** — H3-to-tract assignment is area-weighted fractional; a cell overlapping multiple tracts contributes proportionally to each tract's bin.

## Known limitations (same text as the live Model Card page)

- **`y_violent` includes non-UCR-Part-I codes** (simple assault/battery 624/626, brandish weapon 761) — see `docs/decisions/ADR-002-crime-taxonomy.md`. Any PAI/PEI/hit-rate comparison against published predictive-policing literature must state this definitional difference explicitly; a larger, denser target population typically inflates these metrics regardless of model quality.
- **Historical-fit framing (ADR-009):** this app serves predictions from the production fit (`train_end=2023-12-31`), a fit window no backtest fold ever directly evaluated — the §9 numbers above describe the same tuned hyperparameters evaluated on 12 different (earlier) fit windows, not a fresh held-out evaluation of this exact production model.
- **Static cell features** (`base_rate_total`, `category_entropy`) are computed once over a fixed 2020-01-01..2022-12-31 window, not as of each row's date. This is not a leak into the 2023 test, but training rows see values computed with later data. Removing the two columns raises mean deviance from 0.7089 to 0.7143, and the gain over the per-cell mean baseline (B1) falls from 1.2% to 0.46% (see the top-level README, Known issues).
- **One-day as-of misalignment.** The features for day *t* include incidents reported up to and including day *t*, while the target is day *t* itself. Rebuilding the features with reports known only up to *t−1* changes mean deviance from 0.7089 to 0.7094 (+0.064%); LightGBM still beats the per-cell mean baseline (B1) in 12 of 12 folds. See the top-level README, Known issues.
- **One test year, reused.** The data stops in 2023, so 2023 is the only test year and it was used in several reruns. There is no gap (embargo) between training and test periods, and the training labels are fully matured, unlike in live use. The 12 folds are consecutive months of that year, not independent trials, and there is no confidence interval.
- **No demographic or administrative-ID features** ("Τι ΔΕΝ κάνουμε"): no lat/lon regression target, no `lapd_area_id`/district/precinct, no weapon/premises/victim-demographic/MO/status codes. This is a deliberate scope boundary, not an oversight.

## Success criteria and results

See [`docs/00-problem-statement.md`](00-problem-statement.md) §9 for the four success criteria this model is gated on, and the top-level [`README.md`](../README.md#results) for the current comparison, which includes B1, the strongest baseline by deviance, and the Known issues. The live Model Card page stays the authoritative source for exact current numbers.
