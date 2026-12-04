"""Correlation of the static feature ``base_rate_total`` with B1 predictions.

``base_rate_total`` is one value per cell (computed once over 2020-2022).
B1 is the per-cell historical mean fitted on a given train window. Two
windows are reported: train end 2022-12-31 (the window the feature uses) and
2023-11-30 (the last backtest fold). Read-only.
Run: ``python -m analysis.reanalysis_2026_12.base_rate_vs_b1``
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from analysis.reanalysis_2026_12._common import write_report


def main() -> None:
    from src.common.io import open_warehouse_connection
    from src.models.baselines.b1_historical_mean import fit_b1

    conn = open_warehouse_connection(read_only=True)
    try:
        br = (
            conn.execute("select distinct h3_cell, base_rate_total from features_cell_day")
            .fetchdf()
            .set_index("h3_cell")["base_rate_total"]
        )
        results = {}
        for train_end in (date(2022, 12, 31), date(2023, 11, 30)):
            b = fit_b1(conn, date(2020, 1, 1), train_end, None).set_index("h3_cell")["pred"]
            j = pd.concat([br, b], axis=1, keys=["br", "b1"]).dropna()
            nz = j[j.b1 > 0]
            results[f"b1_train_end_{train_end.isoformat()}"] = {
                "n_cells": int(len(j)),
                "pearson": float(j.br.corr(j.b1)),
                "spearman": float(j.br.corr(j.b1, method="spearman")),
                "cells_with_b1_zero": int((j.b1 == 0).sum()),
                "mean_abs_rel_diff_pct_excl_b1_zero": float(
                    np.mean(abs(nz.br - nz.b1) / nz.b1) * 100
                ),
            }
    finally:
        conn.close()
    write_report(
        "base_rate_vs_b1",
        "analysis/reanalysis_2026_12/base_rate_vs_b1.py",
        ["data/warehouse.duckdb (read-only)"],
        results,
        "Pearson/Spearman correlation between base_rate_total and B1 per-cell predictions.",
    )


if __name__ == "__main__":
    main()
