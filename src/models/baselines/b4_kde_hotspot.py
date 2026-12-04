"""B4 — KDE hotspot map from the last 90 days (docs/00-problem-statement.md
§6: "ο τυπικός ανταγωνιστής στη βιβλιογραφία"). Incident-level lat/lon
(`fct_incident`), not H3 cell centroids (round 18, non-blocking item #4,
confirmed): H3 centroids would throw away exactly
the sub-cell spatial resolution a KDE hotspot map exists to capture.

haversine metric, radians (round 18 #4): LA's bbox sits at latitude ~34°,
where a degree of longitude is ~17% shorter than a degree of latitude
(`cos(34°) ≈ 0.83`) — fitting sklearn's default euclidean metric on raw
(lat, lon) degrees would anisotropically distort hotspot shape east-west
vs. north-south. `sklearn.neighbors.KernelDensity(metric="haversine")`
takes `(lat, lon)` in radians, in that column order, and its `bandwidth`
is in the same unit (radians of great-circle angle) — km conversion
happens only for the reproducibility audit trail (`B4Fit.bandwidth_km`
below), never fed back into sklearn.

Bandwidth: Scott's rule (round 18, blocking #3, resolved),
computed fresh per fold from the fitting window's own incident cloud —
never fixed or cross-validated (YAGNI: no evidence yet that a fixed or
CV-tuned bandwidth would matter for a baseline). Scott's rule is normally
stated for a scalar bandwidth on a 1D sample; sklearn's haversine KDE also
takes one scalar (not a 2x2 covariance matrix), so the 2D (lat, lon
radians) sample is reduced to one sigma by averaging the two axis standard
deviations (round 18, non-blocking item b) —
`sigma = mean(std(lat_rad, ddof=1), std(lon_rad, ddof=1))`,
`bandwidth = n ** (-1/6) * sigma`.

`effective_train_start()` call (round 18, non-blocking item a): deliberate
single-mechanism-pattern defense-in-depth, not copy-paste residue — every
baseline that reads outside `features_cell_day` funnels its earliest
allowed date through the same ADR-006 function, so a future change to the
cold-start boundary has one call site per baseline to update, not four
independently-reasoned ones. Inside the 2023 rolling-origin backtest this
call is always a no-op: `cutoff - window_days` is always more than two
years after `2020-12-30` (the effective_train_start floor) for every fold
in `docs/00-problem-statement.md`'s 12-fold 2023 backtest — it only has
effect for a hypothetical fold whose cutoff falls inside 2021.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

from src.features.asof import asof_predicate
from src.models.evaluate.backtest import effective_train_start

_EARTH_RADIUS_KM = 6371.0088

_CATEGORY_COLUMN_FILTER = {
    None: "",
    "violent": "AND category = ?",
    "property": "AND category = ?",
    "vehicle": "AND category = ?",
}


@dataclass(frozen=True)
class B4Fit:
    """Reproducibility audit trail for one fold's KDE fit
    (docs/01-plan.md Phase 4 acceptance: "bandwidth audit trail")."""

    bandwidth_radians: float
    bandwidth_km: float
    n_incidents: int
    window_start: date
    cutoff: date


def _scott_bandwidth(lat_rad: np.ndarray, lon_rad: np.ndarray) -> float:
    """See module docstring for the formula and its derivation from the
    2D (lat, lon radians) sample."""
    n = len(lat_rad)
    sigma = float(np.mean([np.std(lat_rad, ddof=1), np.std(lon_rad, ddof=1)]))
    return n ** (-1.0 / 6.0) * sigma


def fit_b4(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    cutoff: date,
    category: str | None = None,
    window_days: int = 90,
    bandwidth_method: str = "scott",
) -> tuple[pd.DataFrame, B4Fit]:
    """Fits a KDE on the as-of-known incident cloud in
    `[max(cutoff - window_days + 1, effective_train_start(train_start)), cutoff]`,
    evaluates it at every `dim_h3_cell` centroid, and rescales to expected
    daily counts (density-weighted redistribution of the window's own
    average daily total — engineering judgment, not specified by
    docs/00-problem-statement.md §6 beyond "KDE hotspot map": the KDE
    gives a spatial density, not a count scale, so the window's realized
    average daily incident count is redistributed across cells by
    relative density instead of introducing an unrelated free parameter).
    That average is `n / actual_window_days`, where `actual_window_days`
    is the real length of `[window_start, cutoff]` — not the configured
    `window_days` — because `effective_train_start()` can clamp
    `window_start` forward (ADR-006), shrinking the real window below
    `window_days`. Dividing by the configured length in that case would
    be the same fixed-denominator bug fixed in B0 (`828c74b`): silently
    understating the average by counting cold-start days that contributed
    no incidents by construction, not by genuine absence of crime.

    Returns (predictions with columns h3_cell/pred, B4Fit metadata).
    """
    if bandwidth_method != "scott":
        raise NotImplementedError(f"bandwidth_method={bandwidth_method!r} not implemented")

    window_start = max(cutoff - timedelta(days=window_days - 1), effective_train_start(train_start))

    category_filter = _CATEGORY_COLUMN_FILTER[category]
    params: list[object] = [window_start, cutoff, cutoff]
    if category is not None:
        params.append(category)

    incidents = conn.execute(
        f"""
        SELECT lat, lon
        FROM fct_incident
        WHERE date_occ BETWEEN ? AND ?
          AND {asof_predicate("?")}
          {category_filter}
        """,
        params,
    ).fetchdf()

    grid = conn.execute(
        "SELECT h3_index AS h3_cell, centroid_lat, centroid_lon FROM dim_h3_cell"
    ).fetchdf()

    n = len(incidents)
    if n == 0:
        grid["pred"] = 0.0
        meta = B4Fit(
            bandwidth_radians=float("nan"),
            bandwidth_km=float("nan"),
            n_incidents=0,
            window_start=window_start,
            cutoff=cutoff,
        )
        return grid[["h3_cell", "pred"]], meta

    lat_rad = np.radians(incidents["lat"].to_numpy())
    lon_rad = np.radians(incidents["lon"].to_numpy())
    bandwidth = _scott_bandwidth(lat_rad, lon_rad)

    kde = KernelDensity(bandwidth=bandwidth, metric="haversine", kernel="gaussian")
    kde.fit(np.column_stack([lat_rad, lon_rad]))

    grid_rad = np.column_stack(
        [np.radians(grid["centroid_lat"].to_numpy()), np.radians(grid["centroid_lon"].to_numpy())]
    )
    density = np.exp(kde.score_samples(grid_rad))
    density_sum = density.sum()
    weights = (
        density / density_sum if density_sum > 0 else np.full(len(density), 1.0 / len(density))
    )

    # actual_window_days, not the configured window_days: window_start
    # can be clamped forward of cutoff - window_days + 1 by
    # effective_train_start() (ADR-006), which would shrink the real
    # window below the configured length — see module docstring.
    actual_window_days = (cutoff - window_start).days + 1
    avg_daily_total = n / actual_window_days
    grid = grid.copy()
    grid["pred"] = weights * avg_daily_total

    meta = B4Fit(
        bandwidth_radians=bandwidth,
        bandwidth_km=bandwidth * _EARTH_RADIUS_KM,
        n_incidents=n,
        window_start=window_start,
        cutoff=cutoff,
    )
    return grid[["h3_cell", "pred"]], meta


def predict_b4(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    eval_start: date,
    eval_end: date,
    category: str | None = None,
    window_days: int = 90,
    bandwidth_method: str = "scott",
) -> tuple[pd.DataFrame, B4Fit]:
    """Fits once at `cutoff = train_end` (one fit per fold, not per eval
    day — matches B0/B1/B2's "recompute per fold" cost, round 18) and
    broadcasts the resulting per-cell prediction over every
    date in `[eval_start, eval_end]` — the shape
    src/models/evaluate/backtest.py's `evaluate_predictions` expects.

    Returns (predictions with columns h3_cell/date/pred, B4Fit metadata).
    """
    per_cell, meta = fit_b4(conn, train_start, train_end, category, window_days, bandwidth_method)
    dates = conn.execute(
        "SELECT date FROM dim_date WHERE date BETWEEN ? AND ?",
        [eval_start, eval_end],
    ).fetchdf()
    return per_cell.merge(dates, how="cross"), meta
