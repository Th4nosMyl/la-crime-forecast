"""Shared, cached report loading + §9 success-criteria computation
(docs/00-problem-statement.md §9), used by both `app/Home.py`'s headline
teaser and `app/pages/3_Model_Card.py`'s per-category breakdown — a
second real caller (Home.py) now exists for logic that used to live only
inline in Model Card, so it is extracted here rather than duplicated.

`build_criteria_frames`/`compute_category_criteria` are a straight
extraction of Model Card's pre-existing computation, not a
reimplementation: same variable names, same filter/merge steps, same
column names — verified against `reports/models/backtest_metrics.json`
and `reports/baselines/backtest_metrics.json`'s real schemas
(`model`/`category`/`fold_id`/`mean_poisson_deviance`/`pai` on the
former, `baseline`/`category`/`fold_id`/`mean_poisson_deviance` on the
latter).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.common.config import REPO_ROOT

REPORTS_MODELS_DIR = REPO_ROOT / "reports" / "models"
REPORTS_BASELINES_DIR = REPO_ROOT / "reports" / "baselines"


@st.cache_data
def load_json_report(path: Path) -> dict | list:
    with open(path) as f:
        return json.load(f)


def load_reports() -> dict:
    """Every already-committed report artifact the model card / headline
    teaser read from — no backtest/fairness audit re-run here."""
    return {
        "lgbm_rows": load_json_report(REPORTS_MODELS_DIR / "backtest_metrics.json"),
        "b3_rows": load_json_report(REPORTS_BASELINES_DIR / "backtest_metrics.json"),
        "calibration": load_json_report(REPORTS_MODELS_DIR / "calibration_summary.json"),
        "fairness": load_json_report(REPORTS_MODELS_DIR / "fairness" / "fairness_report.json"),
    }


def build_criteria_frames(
    lgbm_rows: list[dict], b3_rows: list[dict]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    lgbm_df = pd.DataFrame(lgbm_rows)
    b3_df = pd.DataFrame(b3_rows)
    b3_df = b3_df[b3_df["baseline"] == "B3"]
    return lgbm_df, b3_df


def compute_category_criteria(
    lgbm_df: pd.DataFrame, b3_df: pd.DataFrame, calibration: dict, category_label: str
) -> dict:
    """§9 criteria 1/2/3 for one category: LightGBM-vs-B3 folds won
    (criterion 1, required ≥9/12), mean PAI@5 (criterion 2, required
    ≥3.0), systematic high-decile calibration bias (criterion 3).
    Criterion 4 (feature-rule compliance) is not computed here — it is
    enforced structurally by `src/models/train/dataset.py`'s allow-list
    and asserted by `tests/test_models_dataset_feature_rules.py`, not a
    per-category runtime number.
    """
    lgbm_cat = lgbm_df[(lgbm_df["model"] == "LightGBM") & (lgbm_df["category"] == category_label)]
    b3_cat = b3_df[b3_df["category"] == category_label]
    merged = lgbm_cat.merge(b3_cat, on="fold_id", suffixes=("_lgbm", "_b3"))
    folds_won = int(
        (merged["mean_poisson_deviance_lgbm"] < merged["mean_poisson_deviance_b3"]).sum()
    )
    mean_pai_5 = lgbm_cat["pai"].apply(lambda d: d["5"]).mean()
    bias_key = f"LightGBM/{category_label}"
    systematic_bias = (
        calibration["by_model_category"].get(bias_key, {}).get("systematic_high_decile_bias")
    )
    return {
        "category_label": category_label,
        "folds_won": folds_won,
        "n_folds": len(merged),
        "mean_pai_5": mean_pai_5,
        "systematic_bias": systematic_bias,
    }


def primary_k_percent_bin_metric(fairness: dict, bin_label: str, metric: str) -> float:
    """One fairness metric (e.g. `"excess_ratio"`) for one bin (e.g.
    `"q4"`), at the report's own `primary_k_percent` — never a hardcoded
    k% literal, same `f"{...:.1f}"` key-formatting `3_Model_Card.py`
    already uses for its own `k_key`. A future change to
    `primary_k_percent` inside the committed report is picked up
    automatically instead of silently mismatching a stale literal here.
    """
    k_key = f"{fairness['primary_k_percent']:.1f}"
    return fairness["metrics_by_k_percent"][k_key][bin_label][metric]
