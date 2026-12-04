"""Fairness audit report (docs/decisions/ADR-008-fairness-audit-
methodology.md) — orchestration only. Every metric/spatial primitive is
reused from `fairness_metrics.py`/`fairness_spatial.py`, not
reimplemented here: `flagged_mask`, `disparate_impact_ratio`,
`excess_ratio`, `false_positive_rate`, `crime_rate_quantile_bins`,
`assign_h3_to_tract`, `weak_majority_fraction`, `h3_cell_to_polygon`.

Inputs, all already-produced static/one-time artifacts (ADR-008 §Δεδομένα,
no re-fetch/re-run here):
    reports/models/fairness/lgbm_total_predictions.parquet  (fairness_predictions.py)
    data/external/acs_tiger/acs_la_county_2023.parquet      (fairness_data.py)
    data/external/acs_tiger/tiger_tracts_la_county_2023.geojson

Output: reports/models/fairness/fairness_report.json.
"""

from __future__ import annotations

import json
from datetime import date

import duckdb
import numpy as np
import pandas as pd
from shapely.geometry import shape

from src.common.config import REPO_ROOT, load_config
from src.common.io import open_warehouse_connection
from src.models.evaluate.backtest import effective_train_start
from src.models.evaluate.fairness_metrics import (
    LOWEST_RISK_BIN_LABEL,
    crime_rate_quantile_bins,
    disparate_impact_ratio,
    excess_ratio,
    false_positive_rate,
    flagged_mask,
    selection_rate,
)
from src.models.evaluate.fairness_spatial import (
    assign_h3_to_tract,
    h3_cell_to_polygon,
    weak_majority_fraction,
)

_ACS_TIGER_DIR = REPO_ROOT / "data" / "external" / "acs_tiger"
_PREDICTIONS_PATH = REPO_ROOT / "reports" / "models" / "fairness" / "lgbm_total_predictions.parquet"
_OUTPUT_PATH = REPO_ROOT / "reports" / "models" / "fairness" / "fairness_report.json"

_K_PERCENTS = [1.0, 5.0, 10.0, 20.0]
_PRIMARY_K = 5.0

# ADR-008 §5 default, same threshold `fairness_spatial.py` defaults to.
# 2026-08-06 revision: no longer a validity gate (the fractional
# assignment below doesn't lose boundary-cell information the way
# plurality did) — kept only for the historical/comparative statistic,
# `historical_plurality_weak_majority_fraction_by_k_percent`.
_WEAK_MAJORITY_THRESHOLD = 0.66

# Historical crime-rate window for tract binning (ADR-008 §3): the
# *training* window the real backtest's last fold (fold 12) actually
# used — effective_train_start(train_start) (ADR-006-clamped, 2020-12-30)
# through 2022-12-31 — deliberately the model's own largest real training
# window, not the 2023 eval year the flagged predictions come from (using
# 2023 here would make the audit partly self-referential: "does flagging
# exceed the same year's own risk"). This is a different, narrower window
# than `static_cell.py`'s `base_rate_total` (2020-01-01, unclamped) —
# that feature intentionally maximizes sample size for a *model input*;
# this audit intentionally uses the *exact* window the evaluated model
# was trained on, so "risk the model learned" and "risk this audit
# compares against" are the same window. Not an inconsistency, a
# different use with a different correct choice.
_HISTORICAL_END = date(2022, 12, 31)

# ADR-008 review round: calibrated against the real historical_rates
# distribution (data/warehouse.duckdb + the real ACS/TIGER artifact,
# 2026-08-06), not guessed. Measured: 854 LA County tracts touch the H3
# grid, the smallest individual tract rate anywhere in the whole grid is
# 0.0041 incidents/cell/day (no exact-zero tracts at all — every assigned
# tract has some incident history in this window), grid-wide mean 0.478.
# `excess_ratio`'s instability concern (ADR-008 engineering review) never
# actually bites on this real data — this floor is a defensive guard for
# a *future* rerun/vintage where a bin's own rate could be much lower
# (e.g. a smaller/rural grid dominated by near-empty tracts), not a value
# chosen to change today's numbers. 0.001 incidents/cell/day is ~4x below
# the smallest tract rate observed anywhere — roughly "under 1 incident
# every 3 years, averaged per cell" if it ever occurred, too sparse to
# trust as a rate numerator regardless of dataset. 2026-08-06 revision
# (fairness_metrics.py module docstring): this guard now applies to
# *each bin's own* crime_rate, not a single reference bin's rate — same
# floor value, different (more robust) role.
_MIN_REFERENCE_RATE = 0.001


def load_tract_geometries(geojson_path=None) -> dict[str, object]:
    """Parses the TIGERweb GeoJSON (fairness_data.py's `fetch_tiger_
    tracts_geojson` output) into `{GEOID: shapely.Polygon}`."""
    path = geojson_path or (_ACS_TIGER_DIR / "tiger_tracts_la_county_2023.geojson")
    with open(path) as f:
        geojson = json.load(f)
    return {
        feature["properties"]["GEOID"]: shape(feature["geometry"])
        for feature in geojson["features"]
    }


def load_acs_data(parquet_path=None) -> pd.DataFrame:
    """Reads fairness_data.py's already sentinel-cleaned ACS parquet."""
    path = parquet_path or (_ACS_TIGER_DIR / "acs_la_county_2023.parquet")
    return pd.read_parquet(path)


def historical_crime_rate_by_tract(
    conn: duckdb.DuckDBPyConnection,
    overlap_shares: dict[str, dict[str, float]],
    train_start: date,
) -> dict[str, float]:
    """ADR-008 §3, 2026-08-06 fractional-assignment revision: mean
    incidents/cell/day per tract, over [effective_train_start(train_start),
    _HISTORICAL_END] — fixed-window aggregate straight from `panel_
    cell_day` (a plain date-range query, not the row-level as-of
    `features_cell_day` module — same pattern as the B0-B2 baselines/
    `static_cell.py`'s fixed-window aggregates, not a per-row leakage-
    sensitive computation).

    Takes `overlap_shares` (not the old discrete `assignment`) — each
    cell's own daily_rate is distributed across every tract it overlaps,
    weighted by area fraction, and each tract's rate is the resulting
    **weighted mean** over its contributing cells:
    `Σ(weight·daily_rate) / Σ(weight)`. Same weight array drives both the
    numerator and the denominator (a plain weighted average) — using a
    weighted numerator against an unweighted cell-count denominator would
    silently bias the result, the easy mistake this generalization must
    avoid (engineering review requirement). Consistent with the same
    fractional policy `cell_bin_weights` applies to bin membership below
    — a discrete `assignment`-based tract rate next to fractional bin
    membership would have been two different policies in the same
    pipeline.
    """
    window_start = effective_train_start(train_start)
    per_cell = conn.execute(
        "SELECT h3_cell, avg(y_total) AS daily_rate FROM panel_cell_day "
        "WHERE date BETWEEN ? AND ? GROUP BY h3_cell",
        [window_start, _HISTORICAL_END],
    ).fetchdf()

    long_rows = [
        {"h3_cell": cell, "tract": tract, "weight": weight}
        for cell, shares in overlap_shares.items()
        for tract, weight in shares.items()
    ]
    long_df = pd.DataFrame(long_rows).merge(per_cell, on="h3_cell", how="inner")
    long_df["weighted_rate"] = long_df["weight"] * long_df["daily_rate"]
    grouped = long_df.groupby("tract").agg(
        weighted_sum=("weighted_rate", "sum"), weight_sum=("weight", "sum")
    )
    return (grouped["weighted_sum"] / grouped["weight_sum"]).to_dict()


def cell_bin_weights(
    overlap_shares: dict[str, dict[str, float]], tract_bins: dict[str, str]
) -> dict[str, dict[str, float]]:
    """ADR-008 §5, 2026-08-06 fractional-assignment revision: each h3
    cell's area-overlap weight (`overlap_shares`) summed by the *bin* its
    overlapping tracts belong to (`tract_bins`, from `crime_rate_
    quantile_bins`) — a cell touching two tracts that happen to share a
    bin contributes their weights summed to that one bin, not two
    separate entries (no double counting). A tract absent from
    `tract_bins` (should not happen — `tract_bins` is built from the same
    `overlap_shares`-derived `historical_rates`, §Δεδομένα — but guarded
    defensively) is silently skipped, same "cell not fully explained by
    known tracts" handling as the existing partial-coverage case (main()
    docstring / ADR-008 §5).
    """
    result: dict[str, dict[str, float]] = {}
    for cell, shares in overlap_shares.items():
        weights: dict[str, float] = {}
        for tract, weight in shares.items():
            bin_id = tract_bins.get(tract)
            if bin_id is None:
                continue
            weights[bin_id] = weights.get(bin_id, 0.0) + weight
        if weights:
            result[cell] = weights
    return result


def _fold_pooled_flagged_mask(df: pd.DataFrame, k_percent: float) -> np.ndarray:
    """`flagged_mask` applied **within each fold separately** (same grain
    `backtest.py`'s real hit_rate_at_k/PAI use — "εντός κάθε fold", not a
    single global top-k% over the pooled year), then the per-fold boolean
    arrays are concatenated back in `df`'s original row order. A global
    ranking across all 12 folds' pooled rows would be a *different*
    selection rule than the one the model was actually operationally
    evaluated under — ADR-008 §1 requires the audit to flag "the same set
    of predictions" as the real backtest, not a re-ranked one.
    """
    mask = np.zeros(len(df), dtype=bool)
    for _fold_id, group in df.groupby("fold_id"):
        mask[group.index.to_numpy()] = flagged_mask(group["pred"].to_numpy(), k_percent)
    return mask


def build_fairness_report(
    predictions: pd.DataFrame,
    assignment: dict[str, str],
    overlap_shares: dict[str, dict[str, float]],
    historical_rates: dict[str, float],
    acs_df: pd.DataFrame,
    min_reference_rate: float = _MIN_REFERENCE_RATE,
    k_percents: list[float] = _K_PERCENTS,
) -> dict:
    """`predictions`: (h3_cell, date, fold_id, y_true, pred) rows
    (`fairness_predictions.py`'s output shape). Returns the full report
    dict — `main()` is the only caller that writes it to disk.
    """
    tract_bins = crime_rate_quantile_bins(historical_rates)
    bin_ids = sorted(set(tract_bins.values()))

    # ADR-008 §5, 2026-08-06: fractional bin weight per cell, replacing
    # the discrete single-tract `df["bin"]` column — a cell can (and
    # usually does, on this real grid: mean ~4 tracts touched/cell)
    # contribute partial weight to more than one bin.
    weights_by_cell = cell_bin_weights(overlap_shares, tract_bins)
    unassigned_cells = sorted(
        c for c in predictions["h3_cell"].unique() if c not in weights_by_cell
    )
    bin_weight_df = (
        pd.DataFrame.from_dict(weights_by_cell, orient="index").reindex(columns=bin_ids).fillna(0.0)
    )
    bin_weight_df.index.name = "h3_cell"

    df = predictions.copy().reset_index(drop=True)
    df = df.merge(bin_weight_df, on="h3_cell", how="left")
    df[bin_ids] = df[bin_ids].fillna(0.0)  # cells with no tract overlap at all -> zero weight

    # ACS cross-tab, tract-level aggregates only (ADR-008 §4 rule 1) —
    # descriptive, not part of the DIR/excess_ratio/FPR computation.
    # Tracts themselves stay discrete members of exactly one bin
    # (crime_rate_quantile_bins bins tracts, not cells) — only cell-level
    # bin membership is fractional, so this cross-tab is unaffected by
    # the 2026-08-06 revision.
    acs_by_tract = acs_df.set_index("geoid")
    acs_numeric_cols = [c for c in acs_by_tract.columns if c != "NAME"]
    acs_cross_tab: dict[str, dict] = {}
    for bin_id in bin_ids:
        tracts_in_bin = [t for t, b in tract_bins.items() if b == bin_id]
        rows = acs_by_tract.loc[acs_by_tract.index.isin(tracts_in_bin), acs_numeric_cols]
        acs_cross_tab[bin_id] = {
            "n_tracts": len(tracts_in_bin),
            "mean": rows.mean(numeric_only=True).round(2).to_dict(),
        }

    # bin-level historical rate = mean over that bin's tracts (same
    # aggregation level as the ACS cross-tab above), not one
    # representative tract. Grid-wide mean pools every tract touched by
    # the grid (not a mean-of-bin-means — avoids implicitly reweighting
    # unevenly-sized bins), the fixed baseline `excess_ratio` now compares
    # each bin against (2026-08-06 revision, fairness_metrics.py).
    bin_historical_rate = {
        b: float(np.mean([historical_rates[t] for t in tract_bins if tract_bins[t] == b]))
        for b in bin_ids
    }
    mean_crime_rate_overall = float(np.mean(list(historical_rates.values())))

    metrics_by_k: dict[str, dict] = {}
    historical_plurality_weak_majority_by_k: dict[str, float] = {}
    for k in k_percents:
        flagged = _fold_pooled_flagged_mask(df, k)
        y_true = df["y_true"].to_numpy()

        per_bin = {}
        for bin_id in bin_ids:
            bin_weight = df[bin_id].to_numpy()
            sel_rate = selection_rate(flagged, bin_weight)
            dir_value = disparate_impact_ratio(sel_rate, k_percent=k)
            per_bin[bin_id] = {
                # Weighted, not exact counts, since the 2026-08-06
                # fractional revision — a cell split across bins
                # contributes fractionally to each, not a full unit to
                # every bin it touches.
                "n_rows_weighted": float(bin_weight.sum()),
                "n_flagged_weighted": float((flagged * bin_weight).sum()),
                "selection_rate": sel_rate,
                "historical_crime_rate": bin_historical_rate[bin_id],
                "disparate_impact_ratio": dir_value,
                "excess_ratio": excess_ratio(
                    dir_value,
                    bin_historical_rate[bin_id],
                    mean_crime_rate_overall,
                    min_reference_rate,
                ),
                "false_positive_rate": false_positive_rate(y_true, flagged, bin_weight),
            }
        metrics_by_k[str(k)] = per_bin

        # ADR-008 §5, 2026-08-06 revision: this was the plurality-
        # assignment validity gate — now that binning is fractional
        # (weighted across every overlapping tract, not collapsed to one
        # "winner"), no information is discarded at boundary cells, so
        # this number can no longer invalidate the metrics above the way
        # it did pre-revision (it is in fact what *triggered* the
        # revision: 84-91% across every k on the real grid). Kept only as
        # a historical/comparative statistic — "what plurality assignment
        # would have looked like" — scoped to flagged cells at this k,
        # same as before.
        flagged_cells = set(df.loc[flagged, "h3_cell"].unique())
        flagged_assignment = {c: assignment[c] for c in flagged_cells if c in assignment}
        historical_plurality_weak_majority_by_k[str(k)] = weak_majority_fraction(
            flagged_assignment, overlap_shares, threshold=_WEAK_MAJORITY_THRESHOLD
        )

    return {
        "lowest_risk_bin": LOWEST_RISK_BIN_LABEL,
        "n_bins": len(bin_ids),
        "primary_k_percent": _PRIMARY_K,
        "mean_crime_rate_overall": mean_crime_rate_overall,
        "min_reference_rate": min_reference_rate,
        "spatial_assignment_method": "area-weighted fractional (ADR-008 §5, 2026-08-06 revision)",
        "historical_plurality_weak_majority_threshold": _WEAK_MAJORITY_THRESHOLD,
        "unassigned_cells": unassigned_cells,
        "acs_cross_tab_by_bin": acs_cross_tab,
        "metrics_by_k_percent": metrics_by_k,
        "historical_plurality_weak_majority_fraction_by_k_percent": (
            historical_plurality_weak_majority_by_k
        ),
        "limitations": {
            "ecological_correlation_only": (
                "Every number in this report is a tract-level (ACS-vintage) "
                "correlation between algorithmic flagging and tract socioeconomic "
                "composition. None of it describes, or should be read as describing, "
                "an individual person, address, or specific h3 cell's demographic "
                "identity — ACS/tract data is a collective statistic assigned to a "
                "geographic area, not to any cell or row in the predictions table."
            ),
            "no_causal_claim": (
                "Disparate impact ratio and excess ratio describe spatial "
                "association, not causation, and are not evidence that the model "
                "uses or is aware of demographic data (demographics are never a "
                "model input, ADR-008 §Δεδομένα)."
            ),
            "maup": (
                "Census tract boundaries are administrative, not natural — the "
                "tract-level aggregation step (not the underlying h3-cell-level "
                "predictions) is subject to the modifiable areal unit problem; a "
                "different tract vintage or boundary definition could shift these "
                "numbers without any change in the underlying predictions."
            ),
            "spatial_assignment": (
                "h3-to-tract assignment is area-weighted fractional (ADR-008 §5, "
                "2026-08-06 revision) — a cell overlapping multiple tracts "
                "contributes proportionally to each tract's bin, not entirely to "
                "one 'winning' tract. historical_plurality_weak_majority_fraction_"
                "by_k_percent is a historical/comparative statistic only (what the "
                "earlier plurality-assignment method would have looked like) — it "
                "is not a validity gate on the metrics in this report, since "
                "fractional assignment does not discard any boundary-cell "
                "information the way plurality assignment did."
            ),
        },
    }


def main() -> None:
    baselines_config = load_config("baselines")
    train_start = date.fromisoformat(baselines_config["train_start"])

    predictions = pd.read_parquet(_PREDICTIONS_PATH)
    tract_geoms = load_tract_geometries()
    acs_df = load_acs_data()

    cell_ids = predictions["h3_cell"].unique().tolist()
    cell_polygons = {c: h3_cell_to_polygon(c) for c in cell_ids}
    assignment, overlap_shares = assign_h3_to_tract(cell_polygons, tract_geoms)

    conn = open_warehouse_connection(read_only=True)
    try:
        historical_rates = historical_crime_rate_by_tract(conn, overlap_shares, train_start)
    finally:
        conn.close()

    report = build_fairness_report(
        predictions, assignment, overlap_shares, historical_rates, acs_df, _MIN_REFERENCE_RATE
    )

    _OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _OUTPUT_PATH.open("w") as f:
        json.dump(report, f, indent=2, default=str)
    print(f"wrote {_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
