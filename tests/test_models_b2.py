"""src/models/baselines/b2_historical_mean_dow.py"""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from src.models.baselines.b2_historical_mean_dow import fit_b2, predict_b2
from tests._baseline_fixtures import CELLS, make_conn


def test_b2_dow_specific_denominator():
    # 14-day window = exactly 2 of each day_of_week. Two incidents on two
    # different Mondays (n=4 total on Mondays) -> per-Monday mean = 4/2=2.0.
    # A single shared n_days (B0/B1's scalar) would be wrong here
    # specifically because the grouping key is calendar-structured
    # (round 18).
    start = date(2021, 1, 4)  # a Monday
    end = start + timedelta(days=13)  # 14 days -> 2 full weeks
    monday_1 = start
    monday_2 = start + timedelta(days=7)
    triangle = [
        ("cell_0", monday_1, monday_1, "violent", 3),
        ("cell_0", monday_2, monday_2, "violent", 1),
    ]
    conn = make_conn(start, end, triangle)
    result = fit_b2(conn, start, end, category="violent")
    monday_iso = 1  # isodow: 1=Monday
    row = result[(result["h3_cell"] == "cell_0") & (result["day_of_week"] == monday_iso)]
    assert row["pred"].iloc[0] == pytest.approx(4 / 2)
    conn.close()


def test_predict_b2_covers_full_grid_x_dates():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    eval_start, eval_end = date(2021, 1, 8), date(2021, 1, 10)
    conn = make_conn(start, end, [])
    df = predict_b2(conn, start, end, eval_start, eval_end, category="violent")
    assert len(df) == len(CELLS) * 3
    conn.close()
