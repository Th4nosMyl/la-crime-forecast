"""src/models/baselines/b3_rolling_mean.py"""

from __future__ import annotations

from datetime import date

import pandas as pd

from src.models.baselines.b3_rolling_mean import predict_b3
from tests._baseline_fixtures import make_conn


def test_predict_b3_reads_rolling_feature_column():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    features = pd.DataFrame(
        {
            "h3_cell": ["cell_0", "cell_1", "cell_0", "cell_1"],
            "date": [
                date(2021, 1, 8),
                date(2021, 1, 8),
                date(2021, 1, 9),
                date(2021, 1, 9),
            ],
            "roll_mean_28_violent": [1.5, 2.5, 1.6, 2.6],
        }
    )
    conn = make_conn(start, end, [], feature_rows=features)
    df = predict_b3(conn, date(2021, 1, 8), date(2021, 1, 9), category="violent")
    assert set(df["pred"]) == {1.5, 2.5, 1.6, 2.6}
    conn.close()


def test_predict_b3_category_none_reads_total_column():
    start, end = date(2021, 1, 1), date(2021, 1, 10)
    features = pd.DataFrame(
        {
            "h3_cell": ["cell_0"],
            "date": [date(2021, 1, 8)],
            "roll_mean_28_total": [4.2],
        }
    )
    conn = make_conn(start, end, [], feature_rows=features)
    df = predict_b3(conn, date(2021, 1, 8), date(2021, 1, 8), category=None)
    assert df["pred"].iloc[0] == 4.2
    conn.close()
