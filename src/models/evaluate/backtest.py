"""Rolling-origin backtest harness (docs/00-problem-statement.md §5,
docs/01-plan.md Phase 4) — fold generation, the ADR-006 cold-start anchor,
and the per-fold evaluation loop tying baselines (src/models/baselines/)
to metrics (src/models/evaluate/metrics.py).

Baseline modules import `effective_train_start()` from here; this module
only imports baseline modules lazily, inside `run_backtest()`/
`run_covid_ablation()`, to avoid a circular import at module load time
(effective_train_start/Fold/generate_folds are defined before those
imports run, so the lazy import always finds a fully-usable module).
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import pandas as pd

from src.common.config import REPO_ROOT, load_config
from src.common.io import open_warehouse_connection
from src.models.evaluate import metrics as m

# ADR-006: the first 364 calendar days of the train window (2020-01-01 ->
# 2020-12-30) are excluded from every training set, Phase 4 and 5 alike,
# same boundary everywhere (docs/decisions/ADR-006-cold-start-exclusion.md).
# The fixed-denominator mechanism in src/features/lags.py/rolling.py has
# structurally incomplete history in this window — not leakage, a bias.
_COLD_START_FLOOR = date(2020, 12, 30)

# Public (no leading underscore): src/models/train/dataset.py (Phase 5)
# imports this directly, same mapping every baseline's evaluate_predictions
# call already uses — one dict, not a second copy that could drift.
TARGET_COLUMN = {
    "violent": "y_violent",
    "property": "y_property",
    "vehicle": "y_vehicle",
    None: "y_total",
}
# Public (no leading underscore, promoted from _CATEGORIES in Phase 6):
# src/models/train/publish.py and flows/pipeline.py (ADR-009) import this
# directly — the modeled categories are a modeling decision, not something
# conf/orchestration.yml should re-declare as a second, driftable list.
CATEGORIES: list[str | None] = [None, "violent", "property", "vehicle"]


def effective_train_start(config_train_start: date) -> date:
    """ADR-006 anchor: the earliest date any baseline may read as training
    data. `max`, not the floor alone — a configured train_start already
    after the cold-start floor (e.g. the COVID-ablation "without_2020"
    variant, conf/baselines.yml's covid_ablation.without_2020_start =
    2021-01-01) passes through unchanged; ADR-006 only ever pulls the
    floor forward from an earlier configured start, never pushes it back.
    """
    return max(config_train_start, _COLD_START_FLOOR)


@dataclass(frozen=True)
class Fold:
    """One rolling-origin backtest fold (docs/00-problem-statement.md §5).
    `train_start` is the *configured* start, carried through unchanged so
    the same Fold objects serve both the "with 2020" and "without 2020"
    COVID-ablation runs (docs/01-plan.md Phase 4) — each baseline applies
    `effective_train_start()` itself at prediction time, this dataclass
    does not pre-apply it.
    """

    fold_id: int
    train_start: date
    train_end: date
    eval_start: date
    eval_end: date


def _month_sequence(start_year: int, start_month: int, end_year: int, end_month: int):
    """Every (year, month) pair from (start_year, start_month) to
    (end_year, end_month) inclusive, in order. Private helper for
    `generate_folds`'s `month_range` path — not exported, no other
    caller needs raw month enumeration.
    """
    year, month = start_year, start_month
    while (year, month) <= (end_year, end_month):
        yield year, month
        month += 1
        if month > 12:
            month = 1
            year += 1


def generate_folds(
    train_start: date,
    backtest_year: int | None = None,
    month_range: tuple[int, int, int, int] | None = None,
) -> list[Fold]:
    """Monthly expanding-window folds (docs/00-problem-statement.md §5:
    "Fold k: εκπαίδευση μέχρι το τέλος του μήνα k-1, αξιολόγηση στον μήνα
    k"). `train_start` is identical across every fold — only `train_end`
    grows (expanding, not sliding).

    Exactly one of the following must be given:
    - `backtest_year`: the original Phase 4 path — 12 folds (`fold_id`
      1-12), one per calendar month of that year. Fold 1's `train_end` is
      Dec 31 of the year before. Unchanged behavior/signature position
      from Phase 4 (`evaluate_predictions`'s only caller passes this
      positionally) — every existing call site keeps working as-is.
    - `month_range`: `(start_year, start_month, end_year, end_month)`,
      inclusive on both ends — generalization added for ADR-007's Optuna
      inner-CV folds (2021-01..2022-12, distinct from the Phase 4
      2023 backtest), so the tuning objective reuses this exact fold
      mechanism instead of a second, parallel one (ADR-007 §"Objective
      συνάρτηση"). `fold_id` is 1-based, sequential over the given range,
      not tied to calendar month number.
    """
    if (backtest_year is None) == (month_range is None):
        raise ValueError("exactly one of backtest_year or month_range must be given")

    if backtest_year is not None:
        months = [(backtest_year, k) for k in range(1, 13)]
    else:
        months = list(_month_sequence(*month_range))

    folds = []
    for fold_id, (year, month) in enumerate(months, start=1):
        eval_start = date(year, month, 1)
        train_end = eval_start - timedelta(days=1)
        eval_end = date(year, month, calendar.monthrange(year, month)[1])
        folds.append(Fold(fold_id, train_start, train_end, eval_start, eval_end))
    return folds


def merge_predictions_with_actuals(
    conn: duckdb.DuckDBPyConnection,
    pred_df: pd.DataFrame,
    category: str | None,
    eval_start: date,
    eval_end: date,
) -> pd.DataFrame:
    """Merges a baseline/model's `(h3_cell, date, pred)` predictions for
    one fold against the actual `panel_cell_day` target. Returns the
    merged `(h3_cell, date, y_true, pred)` row-level frame —
    `evaluate_predictions` below is this module's original caller
    (pools it into aggregate metrics and discards the frame);
    `fairness_predictions.py` (ADR-008 §1) is the second real caller,
    needing the row-level frame itself, not just pooled metrics — the
    extraction (2026-08-05) is that second-caller reuse, not a
    speculative split.

    `pred_df` must have exactly one row per (h3_cell, date) covering the
    full grid over [eval_start, eval_end] — `validate="one_to_one"` turns
    a baseline that silently dropped or duplicated a cell/date into a
    loud merge error instead of a quietly wrong metric.
    """
    target_col = TARGET_COLUMN[category]
    actual = conn.execute(
        f"SELECT h3_cell, date, {target_col} AS y_true FROM panel_cell_day "
        "WHERE date BETWEEN ? AND ?",
        [eval_start, eval_end],
    ).fetchdf()

    merged = actual.merge(pred_df, on=["h3_cell", "date"], how="left", validate="one_to_one")
    if merged["pred"].isna().any():
        missing = int(merged["pred"].isna().sum())
        raise ValueError(f"{missing} (h3_cell, date) rows have no prediction in this fold")
    return merged


def evaluate_predictions(
    conn: duckdb.DuckDBPyConnection,
    pred_df: pd.DataFrame,
    category: str | None,
    eval_start: date,
    eval_end: date,
    k_percents: list[float],
    calibration_deciles: int,
) -> dict:
    """Computes every docs/00-problem-statement.md §8 metric over the
    pooled (cell, date) rows of one fold — one row per H3 cell-day pair;
    `k_percent` selects among *all* of them jointly (not per-day), the
    pooled-fold grain implied by "εντός κάθε fold" (§5). The merge itself
    is `merge_predictions_with_actuals` above (unchanged behavior — same
    merge, same validation, just now a named, independently reusable
    step instead of inlined here).
    """
    merged = merge_predictions_with_actuals(conn, pred_df, category, eval_start, eval_end)
    y_true = merged["y_true"].to_numpy()
    y_pred = merged["pred"].to_numpy()

    result: dict = {
        "n_rows": int(len(merged)),
        "mean_poisson_deviance": m.mean_poisson_deviance(y_true, y_pred),
        "mae": m.mae(y_true, y_pred),
        "rmse": m.rmse(y_true, y_pred),
        "hit_rate_at_k": {},
        "pai": {},
        "pei": {},
    }
    for k in k_percents:
        result["hit_rate_at_k"][str(k)] = m.hit_rate_at_k(y_true, y_pred, k)
        result["pai"][str(k)] = m.pai(y_true, y_pred, k)
        result["pei"][str(k)] = m.pei(y_true, y_pred, k)
    result["calibration"] = m.calibration_table(y_true, y_pred, calibration_deciles).to_dict(
        orient="records"
    )
    return result


def run_backtest(
    conn: duckdb.DuckDBPyConnection,
    folds: list[Fold],
    k_percents: list[float],
    calibration_deciles: int,
    kde_window_days: int,
    kde_bandwidth_method: str,
    categories: list[str | None] = CATEGORIES,
) -> list[dict]:
    """B0-B4, every category, every fold — recomputed from scratch inside
    each fold (docs/00-problem-statement.md §5: "Όλα τα rolling/lag
    features υπολογίζονται εντός κάθε fold, ποτέ σε ολόκληρο το dataset
    πριν το split"), no value ever carried across a fold boundary.
    """
    from src.models.baselines import (
        b0_global_mean,
        b1_historical_mean,
        b2_historical_mean_dow,
        b3_rolling_mean,
        b4_kde_hotspot,
    )

    results = []
    for fold in folds:
        for category in categories:
            b0_pred = b0_global_mean.predict_b0(
                conn, fold.train_start, fold.train_end, fold.eval_start, fold.eval_end, category
            )
            b1_pred = b1_historical_mean.predict_b1(
                conn, fold.train_start, fold.train_end, fold.eval_start, fold.eval_end, category
            )
            b2_pred = b2_historical_mean_dow.predict_b2(
                conn, fold.train_start, fold.train_end, fold.eval_start, fold.eval_end, category
            )
            b3_pred = b3_rolling_mean.predict_b3(conn, fold.eval_start, fold.eval_end, category)
            b4_pred, b4_fit = b4_kde_hotspot.predict_b4(
                conn,
                fold.train_start,
                fold.train_end,
                fold.eval_start,
                fold.eval_end,
                category,
                window_days=kde_window_days,
                bandwidth_method=kde_bandwidth_method,
            )

            predictions = [
                ("B0", b0_pred, {}),
                ("B1", b1_pred, {}),
                ("B2", b2_pred, {}),
                ("B3", b3_pred, {}),
                (
                    "B4",
                    b4_pred,
                    {
                        "kde_bandwidth_radians": b4_fit.bandwidth_radians,
                        "kde_bandwidth_km": b4_fit.bandwidth_km,
                        "kde_n_incidents": b4_fit.n_incidents,
                        "kde_window_start": str(b4_fit.window_start),
                    },
                ),
            ]
            for baseline_id, pred_df, extra in predictions:
                metrics_result = evaluate_predictions(
                    conn,
                    pred_df,
                    category,
                    fold.eval_start,
                    fold.eval_end,
                    k_percents,
                    calibration_deciles,
                )
                results.append(
                    {
                        "baseline": baseline_id,
                        "category": category or "total",
                        "fold_id": fold.fold_id,
                        "train_start": str(fold.train_start),
                        "train_end": str(fold.train_end),
                        "eval_start": str(fold.eval_start),
                        "eval_end": str(fold.eval_end),
                        **extra,
                        **metrics_result,
                    }
                )
    return results


def run_covid_ablation(
    conn: duckdb.DuckDBPyConnection,
    folds: list[Fold],
    with_2020_start: date,
    without_2020_start: date,
    k_percents: list[float],
    calibration_deciles: int,
    categories: list[str | None] = CATEGORIES,
) -> list[dict]:
    """B1-B3, twice each, same 2023 folds (ADR-003, docs/01-plan.md Phase
    4, binding): `with_2020_start` (full train window) vs.
    `without_2020_start` (2020 excluded). Only `train_start` differs
    between the two variants — `train_end` is still each fold's own
    expanding boundary. B3 does not depend on train_start (it is exempt
    from effective_train_start(), src/models/baselines/b3_rolling_mean.py)
    so its two variant results are identical by construction — included
    anyway for a complete with/without-2020 table (docs/01-plan.md Phase
    4 acceptance: "B1-B3 with/without-2020 ablation σε ξεχωριστό πίνακα").
    """
    from src.models.baselines import b1_historical_mean, b2_historical_mean_dow, b3_rolling_mean

    variants = {"with_2020": with_2020_start, "without_2020": without_2020_start}
    results = []
    for variant_name, train_start in variants.items():
        for fold in folds:
            for category in categories:
                b1_pred = b1_historical_mean.predict_b1(
                    conn, train_start, fold.train_end, fold.eval_start, fold.eval_end, category
                )
                b2_pred = b2_historical_mean_dow.predict_b2(
                    conn, train_start, fold.train_end, fold.eval_start, fold.eval_end, category
                )
                b3_pred = b3_rolling_mean.predict_b3(conn, fold.eval_start, fold.eval_end, category)
                for baseline_id, pred_df in [("B1", b1_pred), ("B2", b2_pred), ("B3", b3_pred)]:
                    metrics_result = evaluate_predictions(
                        conn,
                        pred_df,
                        category,
                        fold.eval_start,
                        fold.eval_end,
                        k_percents,
                        calibration_deciles,
                    )
                    results.append(
                        {
                            "variant": variant_name,
                            "baseline": baseline_id,
                            "category": category or "total",
                            "fold_id": fold.fold_id,
                            "train_start": str(train_start),
                            "train_end": str(fold.train_end),
                            "eval_start": str(fold.eval_start),
                            "eval_end": str(fold.eval_end),
                            **metrics_result,
                        }
                    )
    return results


def main() -> None:
    config = load_config("baselines")
    conn = open_warehouse_connection(read_only=True)
    try:
        train_start = date.fromisoformat(config["train_start"])
        folds = generate_folds(train_start, config["backtest_year"])
        k_percents = config["hit_rate_k_percents"]
        calibration_deciles = config["calibration_deciles"]

        backtest_results = run_backtest(
            conn,
            folds,
            k_percents,
            calibration_deciles,
            config["kde"]["window_days"],
            config["kde"]["bandwidth_method"],
        )
        ablation_results = run_covid_ablation(
            conn,
            folds,
            date.fromisoformat(config["covid_ablation"]["with_2020_start"]),
            date.fromisoformat(config["covid_ablation"]["without_2020_start"]),
            k_percents,
            calibration_deciles,
        )
    finally:
        conn.close()

    reports_dir = REPO_ROOT / "reports" / "baselines"
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "backtest_metrics.json").open("w") as f:
        json.dump(backtest_results, f, indent=2, default=str)
    with (reports_dir / "covid_ablation.json").open("w") as f:
        json.dump(ablation_results, f, indent=2, default=str)


if __name__ == "__main__":
    main()
