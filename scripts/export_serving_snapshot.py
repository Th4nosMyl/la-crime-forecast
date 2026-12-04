"""Exports the slim parquet snapshot the deployed Streamlit app serves from.

Streamlit Cloud only gets what's in git — `data/warehouse.duckdb` (2.4GB)
is gitignored and never exists on a fresh clone, so `app/lib/data.py`'s
`get_connection()` falls back to these parquet files when the full
warehouse is absent (see that module's docstring). This script produces
the three tables that fallback needs.

The app touches exactly three of the warehouse's tables — traced by
grepping every SQL query under `app/`, `src/serving/`, and
`src/models/train/dataset.py`'s `_select_rows` (what `build_predict_matrix`
/`predict_for_date`/`feature_vector_for_cell` all funnel through):
`panel_cell_day`, `features_cell_day`, and `dim_date` (the calendar join
`_select_rows` does for `_CALENDAR_COLUMNS` — easy to miss since it's a
plain `JOIN`, not a feature column, but the fallback breaks without it).

`panel_cell_day` and `dim_date` are exported in full (3.8MB and a few
hundred KB respectively — full history costs nothing). `features_cell_day`
is filtered to a recent date window: full history is 485MB, well over
GitHub's 100MB hard file limit, and the user's decision was to trim to a
recent window and commit directly to git rather than pull in Git LFS or
external storage for a "git clone, it just works" deploy story.
"""

from __future__ import annotations

import sys
from pathlib import Path

import duckdb

from src.common.config import REPO_ROOT
from src.common.io import open_warehouse_connection

SERVING_DIR = REPO_ROOT / "data" / "serving"

# Recent-window cutoff for features_cell_day. Not a config value: this is
# a one-off export knob tuned to stay under GitHub's 100MB file limit, not
# a business parameter anything else in the repo reads.
FEATURES_WINDOW_START = "2023-06-01"


def export(conn: duckdb.DuckDBPyConnection) -> None:
    SERVING_DIR.mkdir(parents=True, exist_ok=True)

    conn.execute(
        f"""
        COPY (SELECT * FROM panel_cell_day)
        TO '{SERVING_DIR / "panel_cell_day.parquet"}' (FORMAT PARQUET)
        """
    )
    conn.execute(
        f"""
        COPY (SELECT * FROM dim_date)
        TO '{SERVING_DIR / "dim_date.parquet"}' (FORMAT PARQUET)
        """
    )
    conn.execute(
        f"""
        COPY (SELECT * FROM features_cell_day WHERE date >= '{FEATURES_WINDOW_START}')
        TO '{SERVING_DIR / "features_cell_day.parquet"}' (FORMAT PARQUET)
        """
    )


def report(path: Path) -> None:
    size_mb = path.stat().st_size / (1024 * 1024)
    print(f"{path.name}: {size_mb:.1f} MB")


def main() -> int:
    conn = open_warehouse_connection(read_only=True)
    try:
        export(conn)
    finally:
        conn.close()

    for name in ("panel_cell_day.parquet", "dim_date.parquet", "features_cell_day.parquet"):
        report(SERVING_DIR / name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
