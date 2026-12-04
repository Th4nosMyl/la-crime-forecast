"""§9 criterion 3 ("το calibration plot δεν δείχνει συστηματική υπο/
υπερ-εκτίμηση στα υψηλά deciles") — pools the per-fold calibration
tables already embedded in `reports/models/backtest_metrics.json`
(`evaluate_predictions`'s `"calibration"` field, one table per (model,
category, fold) row) into one calibration curve per (model, category),
via `evaluate/metrics.py`'s `aggregate_calibration`, and writes
`reports/models/calibration_summary.json`.

No backtest re-run needed: the per-fold calibration tables were already
computed and saved during the real `model_backtest.main()` run — this
module only pools what already exists on disk.
"""

from __future__ import annotations

import json

from src.common.config import REPO_ROOT
from src.models.evaluate.metrics import aggregate_calibration

# §9 criterion 3 names "υψηλά deciles" (high deciles) without a further
# numeric definition — the top 2 deciles (80th-100th percentile of
# predicted risk, deciles 8-9 of a 0-indexed 10-decile table) is the
# natural reading: "high" relative to the full predicted-risk
# distribution, not just the single highest bin.
_HIGH_DECILE_COUNT = 2

# A pooled fold has thousands of rows per decile (§9's real backtest:
# ~46K rows/fold / 10 deciles ~= 4.6K), so even a small, real predictive
# signal produces a nonzero relative bias — this threshold distinguishes
# "systematic" (the wording in §9) from statistical noise, not from a
# rigorous significance test (no such test is specified in the problem
# statement; a fixed threshold is the simplest defensible choice that
# doesn't require guessing a noise model for pooled Poisson-distributed
# counts).
_SYSTEMATIC_BIAS_THRESHOLD = 0.10


def _relative_bias(predicted_mean: float, observed_mean: float) -> float:
    """(observed - predicted) / predicted — positive means the model
    under-predicts (observed risk higher than predicted), negative means
    over-prediction. `predicted_mean` is never exactly 0 in a real
    high-decile bin (these are the highest-predicted-risk rows), so no
    epsilon guard is needed here (unlike `mean_poisson_deviance`, which
    must handle `y_pred==0` at low deciles too).
    """
    return (observed_mean - predicted_mean) / predicted_mean


def build_calibration_report(backtest_metrics: list[dict]) -> dict:
    """Groups `backtest_metrics` (the already-loaded contents of
    `reports/models/backtest_metrics.json`) by (model, category), pools
    each group's per-fold calibration tables, and computes the §9
    criterion 3 high-decile bias check for each.
    """
    groups: dict[tuple[str, str], list[list[dict]]] = {}
    for row in backtest_metrics:
        key = (row["model"], row["category"])
        groups.setdefault(key, []).append(row["calibration"])

    report: dict = {"by_model_category": {}}
    for (model, category), fold_tables in sorted(groups.items()):
        pooled = aggregate_calibration(fold_tables)
        high_deciles = pooled[-_HIGH_DECILE_COUNT:]
        high_decile_biases = [
            {
                "decile": d["decile"],
                "predicted_mean": d["predicted_mean"],
                "observed_mean": d["observed_mean"],
                "relative_bias": _relative_bias(d["predicted_mean"], d["observed_mean"]),
            }
            for d in high_deciles
        ]
        systematic = any(
            abs(d["relative_bias"]) > _SYSTEMATIC_BIAS_THRESHOLD for d in high_decile_biases
        )
        report["by_model_category"][f"{model}/{category}"] = {
            "n_folds_pooled": len(fold_tables),
            "pooled_calibration": pooled,
            "high_decile_bias": high_decile_biases,
            "systematic_high_decile_bias": systematic,
        }
    return report


def main() -> None:
    reports_dir = REPO_ROOT / "reports" / "models"
    with (reports_dir / "backtest_metrics.json").open() as f:
        backtest_metrics = json.load(f)

    report = build_calibration_report(backtest_metrics)

    with (reports_dir / "calibration_summary.json").open("w") as f:
        json.dump(report, f, indent=2)
    print(f"wrote {reports_dir / 'calibration_summary.json'}")

    lgbm_total = report["by_model_category"].get("LightGBM/total")
    if lgbm_total is not None:
        verdict = "FAILS" if lgbm_total["systematic_high_decile_bias"] else "passes"
        print(f"§9 criterion 3 (LightGBM/total, primary gating case): {verdict}")


if __name__ == "__main__":
    main()
