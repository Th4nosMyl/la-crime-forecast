"""Serving-time prediction (docs/01-plan.md Phase 7, ADR-003 §A4 part 2,
ADR-010).

`predict_for_date` calls `src.models.train.dataset.build_predict_matrix`
directly — the exact same function `src/models/evaluate/model_backtest.py`'s
2023 backtest already uses to build its evaluation matrix. No second,
serving-side as-of feature computation exists anywhere in this module:
the training and serving paths converge on one function, so they cannot
drift apart the way two independent implementations of the same as-of
join could.

`build_predict_matrix` inner-joins against `panel_cell_day` (via its
shared `_select_rows` query), so this can only ever predict for a
`(h3_cell, date)` that already has a known target — i.e. a historical
date within the warehouse's usable range, never a genuinely future one.
`app/pages/1_Risk_Map.py`'s date picker enforces this by querying
`MAX(panel_cell_day.date)` itself rather than hardcoding the ADR-003
usable-data-cutoff literal a second time.
"""

from __future__ import annotations

from datetime import date

import duckdb
import lightgbm as lgb
import pandas as pd

from src.models.train.dataset import build_predict_matrix


def predict_for_date(
    conn: duckdb.DuckDBPyConnection,
    model: lgb.LGBMRegressor,
    category: str | None,
    target_date: date,
) -> pd.DataFrame:
    """Predictions for every grid cell on `target_date`
    (`h3_cell`, `date`, `pred`), for the given `category`
    (`None` -> total, else "violent"/"property"/"vehicle" — same mapping
    every other Phase 5/6 caller uses).
    """
    ids, X = build_predict_matrix(conn, target_date, target_date, category)
    preds = model.predict(X)
    return ids.assign(pred=preds)


def feature_vector_for_cell(
    conn: duckdb.DuckDBPyConnection,
    category: str | None,
    target_date: date,
    h3_cell: str,
) -> pd.DataFrame:
    """The single-row `X` for `(h3_cell, target_date)` — same
    `build_predict_matrix` call `predict_for_date` uses, filtered to one
    cell. `app/pages/2_Cell_Drilldown.py`'s SHAP explanation input: no
    second as-of query, just a filter on the one shared serving query.
    """
    ids, X = build_predict_matrix(conn, target_date, target_date, category)
    mask = ids["h3_cell"] == h3_cell
    return X.loc[mask]
