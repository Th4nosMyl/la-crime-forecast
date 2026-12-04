"""Phase 5 dataset assembly (docs/01-plan.md Phase 5) for LightGBM-Poisson
and NB GLM training.

Train/serve consistency, part 1 (ADR-003 §A4, docs/01-plan.md Phase 5):
this module writes **no** as-of feature-computation logic of its own. The
one as-of mechanism is `src/features/build.py` (ADR-003 §A1) — it already
materialized `features_cell_day` with every lag/rolling/k-ring/Fourier/
static-cell column, each row already point-in-time correct for its own
`date`. This module only *selects* rows from that table (plus a plain,
non-as-of join to `dim_date` for calendar facts, see
`_CALENDAR_COLUMNS` below) and applies the one ADR-006 cold-start anchor
(`effective_train_start`, imported from `src.models.evaluate.backtest` —
not re-implemented, same function Phase 4's B0/B1/B2/B4 already use).
Phase 7's serving path is expected to reuse the same `src/features/`
sub-functions (they already take an open `conn` + cutoff) for on-demand,
single-date computation — no redesign needed here; this is deferred,
not decided now.

Feature-rule compliance (docs/00-problem-statement.md §4, §9 criterion 4):
`_allowed_feature_columns` is an explicit allow-list by column-name
prefix, checked against `information_schema.columns`, not a hand-written
literal list that could silently drift from `features_cell_day`'s actual
schema. Any column that doesn't match an allowed prefix/exact name is
excluded from X — `tests/test_models_dataset_feature_rules.py` asserts
this holds against the real `conf/features.yml`-driven schema.

Static cell features (`base_rate_total`, `category_entropy`,
`src/features/static_cell.py`) reviewed and approved as-is for Phase 5
reuse ("static_cell fold-global aggregate" finding): both are computed
once over the *entire* static
train window (`conf/features.yml`'s `static_train_window_start/end`,
2020-01-01..2022-12-31), not per-row as-of.
- In the 2023 backtest, this is not a leak: the static window (<=
  2022-12-31) is strictly before every backtest fold's train/eval range.
- Within the training set itself, an early training row (e.g. March 2021)
  does draw on a `base_rate_total`/`category_entropy` that includes its
  own future within that same static window — a mild self-referential
  effect, quantitatively negligible (one day's contribution to a 731+ day
  window is ~0.1%) and qualitatively different from leakage that changes
  a conclusion. Approved as-is, not reopened here.
- `base_rate_total` and `category_entropy` share the exact same windowed
  CTE (`static_cell.py`'s `windowed`) and the same
  `(static_train_window_start, static_train_window_end)` bounds.
  `base_rate_total` divides the window total by `n_days` (a window-length
  scalar, same fixed-denominator mechanism as `rolling.py`/Phase 4's
  baselines) because it is a *rate*. `category_entropy` needs no such
  divisor: it is built from `share = category_n / total_n`, a proportion
  computed within that same window, already scale-invariant with respect
  to the window's length — there is no separate per-day or per-row
  denominator anywhere in its computation.
"""

from __future__ import annotations

from datetime import date

import duckdb
import pandas as pd

from src.common.config import load_config
from src.models.evaluate.backtest import TARGET_COLUMN, effective_train_start

# Plain calendar facts (docs/00-problem-statement.md §4: "day_of_week,
# month, ..., is_weekend, is_us_holiday") live on `dim_date`, not on
# `features_cell_day` (src/features/build.py never joins them in — it
# only cross-joins dim_date for the grid's `date` column). Deterministic,
# known arbitrarily far in advance for any date — no as-of concern, plain
# join, not routed through asof_predicate().
_CALENDAR_COLUMNS = ("day_of_week", "month", "is_weekend", "is_us_holiday")

_IDENTIFIER_COLUMNS = {"h3_cell", "date"}
_EXACT_ALLOWED_COLUMNS = {"base_rate_total", "category_entropy"}


def _allowed_feature_columns(conn: duckdb.DuckDBPyConnection) -> list[str]:
    """`features_cell_day` columns allowed as model features, by explicit
    prefix allow-list rather than a hand-maintained literal column list
    (docs/00-problem-statement.md §4, §9 criterion 4). k-ring prefixes are
    derived from `conf/features.yml`'s `kring_k_values`, not hardcoded, so
    a future config change can't silently fall outside the allow-list.
    """
    features_config = load_config("features")
    kring_prefixes = tuple(f"kring{k}_" for k in features_config["kring_k_values"])
    allowed_prefixes = ("lag_", "roll_", "fourier_") + kring_prefixes

    columns = [
        row[0]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'features_cell_day'"
        ).fetchall()
    ]
    return [
        c
        for c in columns
        if c not in _IDENTIFIER_COLUMNS
        and (c.startswith(allowed_prefixes) or c in _EXACT_ALLOWED_COLUMNS)
    ]


def _select_rows(
    conn: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    category: str | None,
) -> pd.DataFrame:
    """One row per (h3_cell, date) in [start, end]: identifiers
    (`h3_cell`, `date`), every allowed feature column, calendar columns,
    and the target column (`y`) — the one query both `build_train_matrix`
    (training rows, ADR-006 cold-start clamp applied by its caller) and
    `build_predict_matrix` (prediction rows, no clamp) select from. Same
    SQL either way; the two public functions differ only in *which*
    `[start, end]` they pass in and *which* columns they keep afterward
    — not in a second, parallel query.
    """
    target_col = TARGET_COLUMN[category]
    feature_cols = _allowed_feature_columns(conn)

    # CAST(... AS FLOAT): features_cell_day's columns are DOUBLE
    # (float64); every allowed feature is a lag/rolling/k-ring count,
    # rate, entropy, or Fourier term — none needs double precision, and
    # float32 halves DuckDB's own JOIN/SORT buffer footprint here, not
    # just the final pandas object (measured on data/warehouse.duckdb,
    # 2026-08-04: fold 12's — the largest ADR-006 training window,
    # ~1.59M rows — LightGBM fit peaked at >13GB uncapped/OOM-killed in
    # float64, 6.35GB in float32; see model_backtest.py's memory-safety
    # docstring for the full incident). Calendar/identifier/target
    # columns are untouched — they are small (4 int/bool columns + 2
    # identifiers + 1 target vs. ~218 feature columns) and not the
    # memory driver.
    feature_select = ", ".join(f"CAST(f.{c} AS FLOAT) AS {c}" for c in feature_cols)
    calendar_select = ", ".join(f"d.{c}" for c in _CALENDAR_COLUMNS)

    query = f"""
        SELECT
            f.h3_cell,
            f.date,
            {feature_select},
            {calendar_select},
            p.{target_col} AS y
        FROM features_cell_day f
        JOIN dim_date d ON d.date = f.date
        JOIN panel_cell_day p ON p.h3_cell = f.h3_cell AND p.date = f.date
        WHERE f.date BETWEEN ? AND ?
        ORDER BY f.h3_cell, f.date
    """
    return conn.execute(query, [start, end]).fetchdf()


def build_train_matrix(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    category: str | None,
) -> tuple[pd.DataFrame, pd.Series]:
    """One (X, y) pair for the ADR-006-adjusted window
    [effective_train_start(train_start), train_end], for one target
    category (None -> y_total, "violent"/"property"/"vehicle" ->
    y_<category> — same mapping `evaluate/backtest.py` already uses, not
    re-declared here).

    `X` excludes `h3_cell`/`date` (identifiers, not features) and every
    column outside `_allowed_feature_columns`'s allow-list. `y` is the
    target column from `panel_cell_day` (the one source of truth for
    targets, same table every baseline/backtest already reads from), not
    `features_cell_day` — that table has no target columns.
    """
    effective_start = effective_train_start(train_start)
    df = _select_rows(conn, effective_start, train_end, category)
    y = df.pop("y")
    X = df.drop(columns=["h3_cell", "date"])
    return X, y


def build_predict_matrix(
    conn: duckdb.DuckDBPyConnection,
    start: date,
    end: date,
    category: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(ids, X) for prediction over [start, end] — e.g. `model_backtest.
    py`'s outer 2023 backtest fold eval windows. Same `_select_rows` query
    as `build_train_matrix`, but: (1) no `effective_train_start` clamp —
    ADR-006's cold-start floor only bounds *training* windows; a
    prediction/eval window (always within the 2023 backtest, years past
    the floor) is never affected by it, so applying the clamp here would
    just be a no-op wrapped around the real intent, not a safety net; (2)
    `h3_cell`/`date` are kept (as `ids`), not dropped — `model_backtest.
    py` needs them to build the `(h3_cell, date, pred)` DataFrame
    `evaluate/backtest.py`'s `evaluate_predictions` requires. The target
    column is dropped here (not returned): prediction input never needs
    the label — `evaluate_predictions` re-reads the true value from
    `panel_cell_day` itself for scoring, independently of this function.
    """
    df = _select_rows(conn, start, end, category)
    df = df.drop(columns=["y"])
    ids = df[["h3_cell", "date"]]
    X = df.drop(columns=["h3_cell", "date"])
    return ids, X
