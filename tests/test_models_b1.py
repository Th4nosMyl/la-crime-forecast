"""src/models/baselines/b1_historical_mean.py"""

from __future__ import annotations

from datetime import date

import pytest

from src.models.baselines.b1_historical_mean import fit_b1, predict_b1
from tests._baseline_fixtures import CELLS, make_conn


def test_b1_fixed_denominator_per_cell_zero_days_fixture():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    triangle = [
        ("cell_0", date(2021, 1, 1), date(2021, 1, 1), "violent", 2),
        ("cell_0", date(2021, 1, 4), date(2021, 1, 4), "violent", 3),
        # cell_1 has zero incidents in the whole window -> must appear
        # with pred=0.0, not be absent from the result.
    ]
    conn = make_conn(start, end, triangle)
    result = fit_b1(conn, start, end, category="violent").set_index("h3_cell")
    assert result.loc["cell_0", "pred"] == pytest.approx(5 / 10)
    assert result.loc["cell_1", "pred"] == pytest.approx(0.0)
    conn.close()


def test_b1_ignores_not_yet_reported_incidents():
    # ADR-003 §A1 as-of correctness.
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    triangle = [
        ("cell_0", date(2021, 1, 5), date(2021, 1, 5), "violent", 2),
        # reported after train_end -> must not count as-of train_end.
        ("cell_0", date(2021, 1, 6), date(2021, 1, 20), "violent", 99),
    ]
    conn = make_conn(start, date(2021, 1, 25), triangle)
    result = fit_b1(conn, start, end, category="violent").set_index("h3_cell")
    assert result.loc["cell_0", "pred"] == pytest.approx(2 / 10)
    conn.close()


def test_predict_b1_covers_full_grid_x_dates():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    eval_start, eval_end = date(2021, 1, 8), date(2021, 1, 10)
    conn = make_conn(start, end, [])
    df = predict_b1(conn, start, end, eval_start, eval_end, category="violent")
    assert len(df) == len(CELLS) * 3
    conn.close()
