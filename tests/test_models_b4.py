"""src/models/baselines/b4_kde_hotspot.py"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.models.baselines.b4_kde_hotspot import fit_b4
from tests._baseline_fixtures import CELLS, make_conn


def test_fit_b4_returns_positive_bandwidth_and_full_grid():
    start = date(2021, 1, 1)
    cutoff = date(2021, 3, 1)
    incidents = [
        (
            f"dr{i}",
            cutoff - timedelta(days=i % 80),
            cutoff - timedelta(days=i % 80),
            34.05,
            -118.25,
            "cell_0",
            "violent",
        )
        for i in range(20)
    ]
    conn = make_conn(start, cutoff + timedelta(days=1), [], incident_rows=incidents)
    df, meta = fit_b4(conn, start, cutoff, category="violent", window_days=90)
    assert len(df) == len(CELLS)
    assert meta.n_incidents == 20
    assert meta.bandwidth_radians > 0
    assert meta.bandwidth_km > 0
    assert (df["pred"] >= 0).all()
    conn.close()


def test_fit_b4_zero_incidents_returns_zero_predictions():
    start = date(2021, 1, 1)
    cutoff = date(2021, 3, 1)
    conn = make_conn(start, cutoff + timedelta(days=1), [])
    df, meta = fit_b4(conn, start, cutoff, category="violent", window_days=90)
    assert meta.n_incidents == 0
    assert (df["pred"] == 0.0).all()
    conn.close()


def test_fit_b4_uses_actual_window_days_when_cold_start_clamps():
    # train_start already after the ADR-006 floor (2020-12-30), but close
    # enough to cutoff that effective_train_start() clamps window_start
    # forward of cutoff - window_days + 1: actual window is 15 days, not
    # the configured window_days=90. Fixed-denominator bug (same category
    # as the B0 bug fixed in 828c74b): dividing by 90 instead of 15 would
    # understate avg_daily_total by 6x.
    train_start = date(2021, 1, 1)
    cutoff = date(2021, 1, 15)
    incidents = [
        (
            f"dr{i}",
            cutoff - timedelta(days=i),
            cutoff - timedelta(days=i),
            34.05,
            -118.25,
            "cell_0",
            "violent",
        )
        for i in range(10)  # one per day, days [2021-01-06, 2021-01-15]
    ]
    conn = make_conn(date(2020, 1, 1), cutoff + timedelta(days=1), [], incident_rows=incidents)
    df, meta = fit_b4(conn, train_start, cutoff, category="violent", window_days=90)

    actual_window_days = (cutoff - train_start).days + 1  # window_start clamps to train_start
    assert actual_window_days == 15
    assert meta.window_start == train_start
    # KDE weights sum to 1 across the grid, so the predicted total across
    # every cell must equal avg_daily_total exactly.
    assert df["pred"].sum() == pytest.approx(10 / actual_window_days)
    conn.close()


def test_fit_b4_rejects_unknown_bandwidth_method():
    start = date(2021, 1, 1)
    cutoff = date(2021, 3, 1)
    conn = make_conn(start, cutoff + timedelta(days=1), [])
    with pytest.raises(NotImplementedError):
        fit_b4(conn, start, cutoff, category="violent", bandwidth_method="silverman")
    conn.close()
