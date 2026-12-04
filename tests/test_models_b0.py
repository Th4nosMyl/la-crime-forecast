"""src/models/baselines/b0_global_mean.py"""

from __future__ import annotations

from datetime import date

import pytest

from src.models.baselines.b0_global_mean import fit_b0, predict_b0
from tests._baseline_fixtures import CELLS, make_conn


def test_b0_applies_cold_start_floor():
    # train_start before the floor (ADR-006, 2020-12-30), train_end just
    # after it: effective window is [2020-12-30, 2021-01-05], only n=5 in
    # that window counts even though there is earlier data in the triangle.
    triangle = [
        ("cell_0", date(2020, 1, 1), date(2020, 1, 1), "violent", 100),  # excluded by cold start
        ("cell_0", date(2020, 12, 30), date(2020, 12, 30), "violent", 3),
        ("cell_0", date(2021, 1, 5), date(2021, 1, 5), "violent", 2),
    ]
    conn = make_conn(date(2020, 1, 1), date(2021, 1, 10), triangle)
    scalar = fit_b0(conn, date(2020, 1, 1), date(2021, 1, 5), category="violent")
    n_days = (date(2021, 1, 5) - date(2020, 12, 30)).days + 1
    # fixture grid has len(CELLS)=2 cells (tests/_baseline_fixtures.py) —
    # the scalar is per-(cell, day), pooled total divided by n_days*n_cells.
    assert scalar == pytest.approx(5 / (n_days * len(CELLS)))
    conn.close()


def test_b0_fixed_denominator_zero_days_fixture():
    # 10-day window, incidents on only 3 of them: AVG(n) over triangle
    # rows would give 6/3=2.0; the correct fixed-denominator mean divides
    # by the full n_days*n_cells instead (round 18).
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    triangle = [
        ("cell_0", date(2021, 1, 1), date(2021, 1, 1), "violent", 2),
        ("cell_0", date(2021, 1, 4), date(2021, 1, 4), "violent", 3),
        ("cell_0", date(2021, 1, 9), date(2021, 1, 9), "violent", 1),
    ]
    conn = make_conn(start, end, triangle)
    scalar = fit_b0(conn, start, end, category="violent")
    assert scalar == pytest.approx(6 / (10 * len(CELLS)))
    conn.close()


def test_predict_b0_covers_full_grid_x_dates():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    eval_start, eval_end = date(2021, 1, 8), date(2021, 1, 10)
    conn = make_conn(start, end, [])
    df = predict_b0(conn, start, end, eval_start, eval_end, category="violent")
    assert len(df) == len(CELLS) * 3
    assert set(df["h3_cell"]) == set(CELLS)
    conn.close()


def test_b0_empty_effective_window_raises():
    # train_end before the cold-start floor -> effective window is empty.
    conn = make_conn(date(2020, 1, 1), date(2020, 6, 1), [])
    with pytest.raises(ValueError, match="empty effective train window"):
        fit_b0(conn, date(2020, 1, 1), date(2020, 3, 1), category="violent")
    conn.close()
