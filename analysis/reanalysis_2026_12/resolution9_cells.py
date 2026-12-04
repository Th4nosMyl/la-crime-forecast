"""Cell count and daily-zero share at H3 resolution 8 vs 9.

Resolution 8 is reported with both grid-membership rules: strict as-of (the
repo's rule, ``date_rptd <= 2022-12-31`` as well as ``date_occ`` in the train
window; 1,488 cells) and ``date_occ`` only (1,489 cells; the extra cell is
documented in ``warehouse/models/marts/dim_h3_cell.sql``). Resolution 9 is
computed with the same two rules. Read-only.
Run: ``python -m analysis.reanalysis_2026_12.resolution9_cells``
"""

from __future__ import annotations

from datetime import date

import h3
import pandas as pd

from analysis.reanalysis_2026_12._common import write_report

TRAIN = (pd.Timestamp("2020-01-01"), pd.Timestamp("2022-12-31"))
N_DAYS = (date(2023, 12, 31) - date(2020, 1, 1)).days + 1


def main() -> None:
    from src.common.io import open_warehouse_connection

    conn = open_warehouse_connection(read_only=True)
    try:
        inc = conn.execute(
            "select lat, lon, h3_cell, date_occ, date_rptd from fct_incident"
        ).fetchdf()
        panel_cells = {
            r[0] for r in conn.execute("select distinct h3_cell from panel_cell_day").fetchall()
        }
    finally:
        conn.close()
    inc["c9"] = [h3.latlng_to_cell(a, b, 9) for a, b in zip(inc.lat, inc.lon, strict=True)]
    in_train = (inc.date_occ >= TRAIN[0]) & (inc.date_occ <= TRAIN[1])
    strict = in_train & (inc.date_rptd <= TRAIN[1])
    results: dict[str, dict] = {"panel_cell_day_distinct_cells": {"n_cells": len(panel_cells)}}
    for res, col in ((8, "h3_cell"), (9, "c9")):
        for rule, mask in (("strict_asof", strict), ("date_occ_only", in_train)):
            counts = inc[mask].groupby(col).size()
            keep = set(counts[counts >= 5].index)
            nz = inc[inc[col].isin(keep)].groupby([col, "date_occ"]).ngroups
            n = len(keep)
            results[f"res{res}/{rule}"] = {
                "n_cells": n,
                "cell_days": n * N_DAYS,
                "cell_days_with_incident": int(nz),
                "zero_share_pct": float(100 * (1 - nz / (n * N_DAYS))),
            }
    results["note_res8_difference"] = (
        "res8/strict_asof equals the panel (1,488); res8/date_occ_only has one extra cell whose "
        "incidents in the train window were only partly reported by 2022-12-31 (4 of 6)."
    )
    results["n_days"] = N_DAYS
    write_report(
        "resolution9_cells",
        "analysis/reanalysis_2026_12/resolution9_cells.py",
        ["data/warehouse.duckdb (read-only): fct_incident, panel_cell_day"],
        results,
        "Grid size and share of zero cell-days at H3 resolution 8 vs 9.",
    )


if __name__ == "__main__":
    main()
