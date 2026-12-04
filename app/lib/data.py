"""Cached warehouse connection, registered-model loads, and date-range
lookups shared by every page. `get_max_available_date` is what enforces
ADR-010's "live = historical date within the usable range" scope on the
risk-map date picker — it queries `MAX(panel_cell_day.date)` itself
rather than hardcoding the ADR-003 usable-data-cutoff literal a second
time.
"""

from __future__ import annotations

from datetime import date

import duckdb
import lightgbm as lgb
import streamlit as st

from src.common.config import REPO_ROOT, load_config
from src.common.io import open_warehouse_connection
from src.serving.registry import load_latest_model

_SERVING_DIR = REPO_ROOT / "data" / "serving"

# CATEGORIES (src.models.evaluate.backtest) uses None for the total
# category — not a valid st.selectbox option label, so the UI works in
# these string labels and maps back to the None/str category via
# CATEGORY_BY_LABEL.
CATEGORY_LABELS = ["total", "violent", "property", "vehicle"]
CATEGORY_BY_LABEL: dict[str, str | None] = {
    "total": None,
    "violent": "violent",
    "property": "property",
    "vehicle": "vehicle",
}


@st.cache_resource
def get_connection() -> duckdb.DuckDBPyConnection:
    """One read-only connection per Streamlit process, reused across
    reruns.

    Local dev, full pipeline run (`data/warehouse.duckdb` present):
    `open_warehouse_connection` (src/common/io.py) — same helper every
    other read path in this repo uses, unchanged, not a second connection
    mechanism.

    Deployed app (no full warehouse — it's gitignored, 2.4GB, and a fresh
    `git clone` on Streamlit Cloud never has it): falls back to an
    in-memory connection with views over the slim parquet snapshot in
    `data/serving/` (`scripts/export_serving_snapshot.py`). The view names
    match the real table names exactly (`panel_cell_day`,
    `features_cell_day`, `dim_date`), so every query written against the
    warehouse — `src/models/train/dataset.py`'s `_select_rows` included —
    runs unchanged; it has no way to tell a view from a table. This
    fallback is app-only: `open_warehouse_connection` itself is untouched
    and still requires the full warehouse, as it must for every real
    pipeline caller (src/features/build.py, asof.py, lags.py, rolling.py,
    kring.py, static_cell.py) — those should fail loudly on a missing
    warehouse, never silently run against a partial snapshot.
    """
    warehouse_path = REPO_ROOT / load_config("base")["warehouse_path"]
    if warehouse_path.exists():
        return open_warehouse_connection(read_only=True)

    conn = duckdb.connect(":memory:")
    for table in ("panel_cell_day", "features_cell_day", "dim_date"):
        parquet_path = _SERVING_DIR / f"{table}.parquet"
        conn.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{parquet_path}')")
    return conn


@st.cache_resource
def get_model(category_label: str) -> lgb.LGBMRegressor:
    """Registered model for a UI category label, cached per label so
    switching categories in the UI doesn't reload from MLflow every
    rerun."""
    return load_latest_model(CATEGORY_BY_LABEL[category_label])


@st.cache_data
def get_available_date_range() -> tuple[date, date]:
    """(min, max) date the app can actually predict for — the
    *intersection* of `panel_cell_day`'s and `features_cell_day`'s date
    ranges, not just `panel_cell_day`'s alone.

    Against the full `data/warehouse.duckdb` both tables cover the same
    full history, so the intersection equals `panel_cell_day`'s own
    range — no behavior change for local dev. Against the slim serving
    snapshot (`get_connection`'s fallback), `features_cell_day.parquet`
    is windowed to a recent range (`scripts/export_serving_snapshot.py`'s
    `FEATURES_WINDOW_START`) while `panel_cell_day.parquet` keeps full
    history — offering a date the picker has but `features_cell_day`
    doesn't produces an empty `X` in `predict_for_date` -> `_select_rows`,
    which crashes `model.predict` with "Input data must be 2 dimensional
    and non empty" (lightgbm/basic.py). Intersecting here means the
    picker can never offer such a date, regardless of what either
    table's actual window is now or later — no cutoff date hardcoded.
    """
    conn = get_connection()
    # Two scalar subqueries, not a `FROM panel_cell_day p, features_cell_day
    # f` cross join: MIN/MAX per table don't depend on the join at all, and
    # a real cross join here would be a ~2.17M x ~318K row product before
    # any engine optimization has a chance to avoid materializing it.
    row = conn.execute(
        """
        SELECT
            GREATEST(
                (SELECT MIN(date) FROM panel_cell_day),
                (SELECT MIN(date) FROM features_cell_day)
            ),
            LEAST(
                (SELECT MAX(date) FROM panel_cell_day),
                (SELECT MAX(date) FROM features_cell_day)
            )
        """
    ).fetchone()
    return row[0], row[1]
