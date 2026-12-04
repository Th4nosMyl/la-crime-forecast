"""Streamlit entry point (Phase 7, docs/01-plan.md; UI/UX passes). Landing
page only — the three required pages (risk map, cell drill-down, model
card) live in app/pages/ as Streamlit's native multipage convention. This
file does not count as a fourth page (01-plan.md's "τρεις σελίδες, τίποτα
παραπάνω" is unchanged): it is the pre-existing entry point, now written
as an "elevator pitch" landing rather than a bare navigation stub.

The FAQ section below lives here rather than as its own page for the same
reason: it is orientation content, the same category as "What this is"/
"How it works" already on this page, not a functional surface with its
own controls or data — adding it does not touch the "τρεις σελίδες"
acceptance criterion. Every FAQ answer that cites a result reads it live
from `app/lib/reports.py` (same mechanism as the headline teaser below)
and points to the Model Card for the full finding — never a new,
softer-sounding restatement of an already-reported result.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Repo-root sys.path bootstrap — see app/pages/1_Risk_Map.py's identical
# block for the full rationale (streamlit run / IDE run button only put
# this script's own directory on sys.path, not the repo root).
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "pyproject.toml").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from app.lib.reports import (  # noqa: E402
    build_criteria_frames,
    compute_category_criteria,
    load_reports,
    primary_k_percent_bin_metric,
)

st.set_page_config(page_title="LA Crime Risk Forecast", page_icon="🗺️", layout="wide")

st.title("LA Crime Risk Forecast")
st.caption(
    "Grid × time crime risk forecasting for LA — a from-scratch v2 rebuild "
    "of a prior thesis project."
)

st.markdown(
    "**In one sentence:** this project looks at where and when crime has "
    "happened in LA before, and tries to guess which small map areas are "
    "more likely to see it next — like a weather forecast, but for crime "
    "risk instead of rain."
)

st.header("What this is")
st.markdown(
    """
This project predicts **risk intensity per H3 grid cell, per day** — it does
**not** predict an exact address, coordinate, or individual event. That is a
deliberate scope boundary, not a limitation of the modeling: predicting exact
locations from historical counts is both statistically unjustifiable and the
kind of over-claiming this project's methodology postmortem
(`docs/02-postmortem-v1.md`) explicitly rejects.

Everything shown in this app comes from **historical dates already in the
warehouse**, not real time — see the scope note at the bottom of this page.
"""
)

st.header("How it works")
st.markdown(
    """
1. **Ingest** — LAPD incident data pulled from the Socrata API into an
   immutable bronze parquet layer.
2. **Warehouse** — dbt models (staging → intermediate → marts) build a
   DuckDB warehouse: an H3 grid × calendar panel with explicit zero-days,
   not just reported incidents.
3. **Features** — lags, rolling windows, k-ring spatial neighbors, and
   Fourier seasonality terms, every one of them **as-of correct**: a
   feature for day *t* only ever uses data knowable by day *t* (verified
   feature-by-feature, `docs/decisions/` ADRs).
4. **Models** — five baselines (`docs/00-problem-statement.md` §7) plus a
   LightGBM-Poisson model, Optuna-tuned, evaluated with 12-fold rolling-
   origin backtesting — never a random/shuffled split.
5. **Registry** — the tuned production fit is logged and registered in
   MLflow.
6. **This app** — serves predictions straight from that **registered**
   MLflow model, and reuses the exact same as-of feature module the
   training pipeline uses (`docs/decisions/
   ADR-010-streamlit-serving-path.md`) — training and serving compute
   bit-for-bit identical feature vectors for the same (cell, date), not
   two parallel implementations that could quietly drift apart.
"""
)

st.header("Headline result")
_reports = load_reports()
_lgbm_df, _b3_df = build_criteria_frames(_reports["lgbm_rows"], _reports["b3_rows"])
_criteria = compute_category_criteria(_lgbm_df, _b3_df, _reports["calibration"], "total")

st.markdown(
    f"""
On the 2023 rolling-origin backtest (category = total), LightGBM-Poisson beats
the declared baseline (B3, a rolling 28-day mean) in
**{_criteria["folds_won"]}/{_criteria["n_folds"]} folds**, with a mean PAI@5 of
**{_criteria["mean_pai_5"]:.2f}** (flagging the
top 5% of cells captures ~{_criteria["mean_pai_5"]:.1f}x more incidents than
flagging 5% at random). B3 is not the strongest baseline: the per-cell
historical mean (B1) is stronger by deviance, and LightGBM's edge over it is
small (see the README and the Model Card).

**This is not the whole picture.** The same model also shows strong flagging
concentration in the highest-historical-risk quintile of census tracts, and
the violent-crime target includes some non-UCR-Part-I offense codes — both
reported as-is, unresolved, on the **Model Card** page. Read that before
drawing conclusions from the number above alone.
"""
)

st.header("FAQ")
_excess_ratio_q4 = primary_k_percent_bin_metric(_reports["fairness"], "q4", "excess_ratio")
_dir_q4 = primary_k_percent_bin_metric(_reports["fairness"], "q4", "disparate_impact_ratio")

with st.expander("What real problem does this solve, and for whom?"):
    st.markdown(
        """
Crime isn't spread evenly across a city or across time — some areas and
periods see more of it than others. This project turns that pattern into a
per-cell, per-day risk estimate that could support resource-allocation or
urban-planning research. It is a research/portfolio demo, not an
operational tool built for or evaluated in a real deployment — see "Is
this ready for real use today?" below.
"""
    )

with st.expander('What does "better than baseline" actually mean here — is that cherry-picked?'):
    st.markdown(
        """
The comparison rule was declared **before** any model was trained
(`docs/00-problem-statement.md` §9: beat the declared baseline, B3, in ≥9/12
backtest folds, PAI@5 ≥3.0), and it is evaluated the same way across all 4
target categories × 12 folds. But the declared baseline is not the strongest
one: the per-cell historical mean (B1) scores better on deviance, and
LightGBM's gain over it is small. That gain is measured on one test year
(2023) with no confidence interval, and the 12 folds are consecutive months,
not independent experiments. Beating B3 in 12/12 folds is true, but it says
little about model quality. See the README (Results, Known issues) and the
**Model Card** for the per-category breakdown.
"""
    )

with st.expander("Why should I trust these results — how was data leakage/overfitting avoided?"):
    st.markdown(
        """
Two structural rules, applied everywhere, not just claimed: (1) every
model is evaluated with **rolling-origin backtesting** — train on the
past, test on a later period, repeated across 12 folds — never a random
or shuffled split, which would let the model "see the future" during
evaluation. (2) every feature is checked against *"was this value actually
knowable at prediction time?"* — an explicit allow-list
(`src/models/train/dataset.py`) that a test asserts against. That allow-list
controls which columns are used, not when their values were computed, and two
documented exceptions remain: the two
static cell features, and a one-day as-of misalignment (see the **Model Card**,
Known limitations). The project-wide rules are listed under *Methodology* in the
README.
"""
    )

with st.expander("Is this ready for real use today? If not, what's missing?"):
    st.markdown(
        """
No. Beyond the modeling limitations listed on the **Model Card** (the
production fit's train/serve framing, the violent-crime taxonomy caveat,
the static-cell features computed over the whole training window, the
one-day as-of misalignment, one reused test year, no demographic/
administrative-ID features by design), nothing here has been evaluated on
live data, and this is a single-machine research demo: no live data
ingestion (the source dataset is intentionally frozen, `docs/decisions/
ADR-003-reporting-delay-and-ingestion.md`), no authentication, no
monitoring or drift detection, no scaled deployment story. Those are
engineering gaps that come with the demo scope, not modeling findings.
"""
    )

with st.expander("What would you change if you did this again, or do next?"):
    st.markdown(
        """
The project is paused (no commits since August 2026); the documentation
phase (`docs/01-plan.md` Phase 8) is done. This project's ADRs each carry their own
"Επανεξέταση αν:"
(revision-trigger) sections for the specific conditions that would reopen
a decision — e.g. ADR-010's model-version-selection approach would need
revisiting if a second registration flow (A/B or shadow deployment) is
ever introduced. Those triggers are the honest answer to "what's next",
not a wishlist invented for this FAQ. If the evaluation were redone: fix the
success criterion on a validation period before touching the test year, check
every baseline against degenerate (zero) predictions and a second metric, and
compute the static cell features as of each training row's date.
"""
    )

with st.expander(
    "The fairness finding (flagging concentration) — isn't that a problem? How is it handled?"
):
    st.markdown(
        f"""
It's a real, **unresolved** finding — this project does not claim to have
fixed it. At the report's primary flagging threshold, the model flags
cells in the highest-historical-risk quintile of census tracts roughly
**{_excess_ratio_q4:.1f}x** more than that quintile's own historical risk
share alone would justify (excess ratio; disparate impact ratio
{_dir_q4:.1f}x versus a uniform-random baseline), and flags the two
lowest-risk quintiles almost never. Running the same audit on the per-cell
historical mean baseline (B1) gives a similar or slightly higher excess ratio
(README, Known issues), so the concentration mostly reflects where crime has
historically been rather than something the model adds. Whether that concentration is an
acceptable tradeoff for a specific deployment is a **policy question this
project does not answer**. See the **Model Card**'s fairness audit for the
full per-quintile numbers and its stated limitations (ecological
correlation only, no causal claim, MAUP) — this summary doesn't soften any
of it.
"""
    )

st.header("How to use this app")
st.markdown(
    """
- **Risk Map** — pick a date and category, see predicted risk per cell on a
  map, and try different top-k% flagging thresholds against that day's
  actual outcome.
- **Cell Drill-down** — pick one cell, see its history, its prediction for a
  chosen date, and which features drove that specific prediction (SHAP).
- **Model Card** — the full picture: backtest metrics, calibration,
  fairness audit findings, and known limitations, unedited.
"""
)

st.caption(
    "Scope note: every date in this app is historical, inside the project's "
    "frozen, fixed usable-data range (`docs/decisions/"
    "ADR-003-reporting-delay-and-ingestion.md`) — this is a research/portfolio "
    "demo, not a real-time prediction service."
)
