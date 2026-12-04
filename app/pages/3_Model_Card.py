"""Model card (Phase 7, docs/01-plan.md): metrics, limitations, fairness
audit, ethical warnings.

Every number here is read from already-committed report artifacts
(`reports/baselines/backtest_metrics.json`, `reports/models/
backtest_metrics.json`, `calibration_summary.json`,
`reports/models/fairness/fairness_report.json`) — this page never
re-runs a backtest or re-fits a model, and never edits the fairness
findings' wording.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Repo-root sys.path bootstrap — see app/pages/1_Risk_Map.py's identical
# block for the full rationale (streamlit run / IDE run button only put
# this script's own directory on sys.path, not the repo root).
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "pyproject.toml").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from app.lib.glossary import render_glossary_expander  # noqa: E402
from app.lib.reports import (  # noqa: E402
    build_criteria_frames,
    compute_category_criteria,
    load_reports,
)

st.set_page_config(page_title="Model Card", page_icon="📋", layout="wide")
st.title("Model Card — LightGBM-Poisson")

st.markdown(
    "This page is the honest report card: how well the model actually did "
    "in tests, where it might be unfair, and what it still can't do — not "
    "just the good parts."
)
st.info(
    "A model card documents what a model does, how it was evaluated, and "
    "where it falls short — so a reader who has never seen this project's "
    "code can still judge whether these results are trustworthy for a given "
    "use. Every number and finding below is read as-is from already-"
    "committed report files; this page does not re-run any evaluation."
)

_reports = load_reports()
lgbm_rows, b3_rows = _reports["lgbm_rows"], _reports["b3_rows"]
calibration, fairness = _reports["calibration"], _reports["fairness"]

st.header("docs/00-problem-statement.md §9 — success criteria")
render_glossary_expander(["PAI (Predictive Accuracy Index)"], title="What is PAI?")

lgbm_df, b3_df = build_criteria_frames(lgbm_rows, b3_rows)

for category_label in sorted(lgbm_df["category"].unique()):
    criteria = compute_category_criteria(lgbm_df, b3_df, calibration, category_label)
    folds_won, n_folds = criteria["folds_won"], criteria["n_folds"]
    mean_pai_5 = criteria["mean_pai_5"]
    systematic_bias = criteria["systematic_bias"]

    with st.expander(f"category = {category_label}", expanded=(category_label == "total")):
        c1, c2, c3 = st.columns(3)
        c1.metric("LightGBM beats B3", f"{folds_won}/{n_folds} folds", help="Required: ≥9/12")
        c2.metric("Mean PAI@5", f"{mean_pai_5:.2f}", help="Required: ≥3.0")
        c3.metric(
            "Systematic high-decile bias",
            "No" if systematic_bias is False else ("Yes" if systematic_bias else "n/a"),
        )

st.caption(
    "Feature-rule compliance (§9 criterion 4): the allow-list in "
    "`src/models/train/dataset.py` (`_allowed_feature_columns`, asserted by "
    "`tests/test_models_dataset_feature_rules.py`) controls which columns are "
    "used, not when their values were computed; two documented exceptions "
    "(the static cell features and a one-day as-of misalignment) are listed "
    "under Known limitations below. This page does not re-check it at "
    "runtime. B3 is the baseline named in the "
    "criteria; the per-cell historical mean (B1) is stronger by deviance "
    "(see the top-level README, Results)."
)

st.header("Fairness audit (ADR-008)")
st.caption(
    f"Top-{fairness['primary_k_percent']:.0f}% flagged cells vs. census-tract "
    "socioeconomic profile, area-weighted fractional h3↔tract assignment "
    f"({fairness['spatial_assignment_method']})."
)

render_glossary_expander(
    ["Disparate Impact Ratio (DIR)", "Excess ratio", "False Positive Rate (FPR) parity"],
    title="What do DIR / excess ratio / FPR mean?",
)

k_key = f"{fairness['primary_k_percent']:.1f}"
metrics_by_bin = fairness["metrics_by_k_percent"][k_key]
fairness_table = pd.DataFrame(metrics_by_bin).T[
    [
        "historical_crime_rate",
        "selection_rate",
        "disparate_impact_ratio",
        "excess_ratio",
        "false_positive_rate",
    ]
]
st.dataframe(
    fairness_table,
    column_config={
        "historical_crime_rate": st.column_config.NumberColumn(
            "Historical crime rate (this group)",
            help=(
                "Average incidents per cell per day historically, for "
                "census tracts in this risk quintile."
            ),
            format="%.3f",
        ),
        "selection_rate": st.column_config.NumberColumn(
            "Share of this group flagged",
            help=("Of all cells in this quintile, the fraction flagged as top-risk by the model."),
            format="percent",
        ),
        "disparate_impact_ratio": st.column_config.NumberColumn(
            "Flagged vs. random baseline (DIR)",
            help=(
                "How much more/less often this group is flagged than a "
                "uniform-random baseline. 1.0 = same as random."
            ),
            format="%.2f",
        ),
        "excess_ratio": st.column_config.NumberColumn(
            "Flagged vs. this group's own risk",
            help=(
                "DIR normalized by this group's own historical risk. 1.0 = "
                "flagged proportionally to its own risk."
            ),
            format="%.2f",
        ),
        "false_positive_rate": st.column_config.NumberColumn(
            "False-positive rate",
            help=(
                "Of flagged cells in this quintile, the fraction with no actual incident that day."
            ),
            format="percent",
        ),
    },
)

st.markdown(
    '**Finding, reported as-is (not evaluated as "good" or "bad", '
    "** flagging concentrates strongly in the "
    f"highest-historical-risk quintile — excess_ratio="
    f"{metrics_by_bin['q4']['excess_ratio']:.2f} (flags that quintile "
    f"~{metrics_by_bin['q4']['excess_ratio']:.1f}x more than its own "
    "historical risk share alone would justify), "
    f"disparate_impact_ratio={metrics_by_bin['q4']['disparate_impact_ratio']:.2f}. "
    "The two lowest quintiles are nearly invisible in flagging at this k%. "
    "Whether this concentration is an acceptable deployment tradeoff is an "
    "open policy question, not a modeling one — this report does not answer it."
)

st.subheader("Limitations (ADR-008, verbatim)")
for key, text in fairness["limitations"].items():
    st.markdown(f"- **{key}**: {text}")

st.header("Known limitations")
st.markdown(
    """
- **`y_violent` includes non-UCR-Part-I codes** (simple assault/battery 624/626, brandish weapon
  761) — see `docs/decisions/ADR-002-crime-taxonomy.md`. Any PAI/PEI/hit-rate comparison against
  published predictive-policing literature must state this definitional difference explicitly; a
  larger, denser target population typically inflates these metrics regardless of model quality.
- **Historical-fit framing (ADR-009):** this app serves predictions from the production fit
  (`train_end=2023-12-31`), a fit window no backtest fold ever directly evaluated — the §9 numbers
  above describe the same tuned hyperparameters evaluated on 12 different (earlier) fit windows,
  not a fresh held-out evaluation of this exact production model.
- **Static cell features** (`base_rate_total`, `category_entropy`) are computed once over a fixed
  2020-01-01..2022-12-31 window, not as of each row's date. This is not a leak into the 2023 test,
  but training rows see values computed with later data. Removing the two columns raises mean
  deviance from 0.7089 to 0.7143, and the gain over the per-cell mean baseline (B1) falls from
  1.2% to 0.46% (see the top-level README, Known issues).
- **One-day as-of misalignment.** The features for day *t* include incidents reported up to and
  including day *t*, while the target is day *t* itself. Rebuilding the features with reports
  known only up to *t−1* changes mean deviance from 0.7089 to 0.7094 (+0.064%); LightGBM still
  beats the per-cell mean baseline (B1) in 12 of 12 folds. See the top-level README, Known issues.
- **One test year, reused.** The data stops in 2023, so 2023 is the only test year and it was used
  in several reruns. There is no gap (embargo) between training and test periods, and the training
  labels are fully matured, unlike in live use. The 12 folds are consecutive months of that year,
  not independent trials, and there is no confidence interval.
- **No demographic or administrative-ID features** ("Τι ΔΕΝ κάνουμε"): no lat/lon
  regression target, no `lapd_area_id`/district/precinct, no
  weapon/premises/victim-demographic/MO/status codes. This is a deliberate scope boundary, not an
  oversight.
"""
)
