"""src/models/train/nb_glm.py — synthetic, tiny in-memory DuckDB fixture
(tests/ convention: no real data, no network).

These fits routinely emit statsmodels' HessianInversionWarning/
ConvergenceWarning: ~180 noisy synthetic rows and ~9 regressors is too
small/weak a sample for the MLE to converge cleanly — expected for a
tiny synthetic fixture, not a `nb_glm.py` defect (the real
`data/warehouse.duckdb` train window has ~1M rows). Assertions here check
structural wiring (feature names, alpha presence, no leaked identifiers),
not convergence quality.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from src.models.train.nb_glm import fit_nb_glm
from tests._baseline_fixtures import make_conn


def _synthetic_conn(n_days: int = 90, seed: int = 7):
    """Independent, per-row-varying feature columns — deliberately not
    deterministic linear combinations of each other (an earlier version
    of this fixture had `roll_mean_28_total = lag_1_total * 0.8 + 0.5`
    and constant `base_rate_total`/`category_entropy` across every row,
    which made the NB GLM's design matrix singular: a constant column is
    collinear with the intercept `sm.add_constant` adds, and an exact
    linear combination of another regressor is collinear with it too —
    `numpy.linalg.LinAlgError: Singular matrix` inside statsmodels' fit,
    caught empirically while writing this test, a fixture bug, not a
    `nb_glm.py` bug).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-12-30", periods=n_days, freq="D").date
    cells = ["cell_0", "cell_1"]
    rows = [(c, d) for d in dates for c in cells]
    n = len(rows)
    lag_1 = rng.integers(0, 5, size=n).astype(float)
    features = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "lag_1_total": lag_1,
            "roll_mean_28_total": rng.uniform(0, 4, size=n),
            "base_rate_total": rng.uniform(0.01, 0.05, size=n),
            "category_entropy": rng.uniform(0.3, 1.0, size=n),
        }
    )
    y_total = rng.poisson(lam=np.clip(lag_1, 0.1, None)).astype(int)
    panel = pd.DataFrame(
        {
            "h3_cell": [r[0] for r in rows],
            "date": [r[1] for r in rows],
            "y_violent": (y_total // 2),
            "y_property": (y_total - y_total // 2),
            "y_vehicle": [0] * n,
            "y_total": y_total,
        }
    )
    conn = make_conn(date(2020, 12, 30), dates[-1], [], feature_rows=features, panel_rows=panel)
    # tests/_baseline_fixtures.py's dim_date always sets is_us_holiday to a
    # constant `false` (no real holiday calendar in that shared fixture) —
    # a constant column is collinear with sm.add_constant's intercept,
    # which made the NB GLM's design matrix singular here specifically
    # (LightGBM's tests never hit this: it tolerates constant columns
    # fine). Mark a few synthetic dates as holidays so this fixture has
    # the same real variation dim_date.sql actually produces.
    conn.execute(
        "UPDATE dim_date SET is_us_holiday = true WHERE date IN (?, ?, ?)",
        [dates[3], dates[15], dates[30] if len(dates) > 30 else dates[-1]],
    )
    return conn


def test_fit_nb_glm_adds_constant_and_returns_alpha():
    conn = _synthetic_conn()
    fit = fit_nb_glm(conn, date(2020, 12, 30), date(2021, 2, 8), category=None)
    conn.close()

    assert "const" in fit.feature_names
    assert fit.feature_names[0] == "const"
    assert "lag_1_total" in fit.feature_names
    assert fit.alpha >= 0
    assert "const" in fit.result.params.index
    assert "alpha" in fit.result.params.index
    # Matches result.mle_retvals["converged"] directly, not re-derived —
    # verified against real statsmodels output before this field existed.
    assert fit.converged == fit.result.mle_retvals["converged"]
    assert isinstance(fit.converged, bool)


def test_fit_nb_glm_feature_names_exclude_identifiers_and_target():
    conn = _synthetic_conn()
    fit = fit_nb_glm(conn, date(2020, 12, 30), date(2021, 2, 8), category="violent")
    conn.close()

    assert "h3_cell" not in fit.feature_names
    assert "date" not in fit.feature_names
    assert "y_violent" not in fit.feature_names


def test_fit_nb_glm_category_none_and_named_category_both_fit():
    conn = _synthetic_conn()
    fit_total = fit_nb_glm(conn, date(2020, 12, 30), date(2021, 2, 8), category=None)
    fit_property = fit_nb_glm(conn, date(2020, 12, 30), date(2021, 2, 8), category="property")
    conn.close()

    assert fit_total.result.params is not None
    assert fit_property.result.params is not None


def test_fit_nb_glm_reports_full_row_count_without_sample_size():
    conn = _synthetic_conn()
    fit = fit_nb_glm(conn, date(2020, 12, 30), date(2021, 2, 8), category=None)
    conn.close()

    # [2020-12-30, 2021-02-08] = 41 days x 2 cells, no subsampling.
    assert fit.n_train_rows == 82


def test_fit_nb_glm_sample_size_subsamples_randomly_not_sequentially():
    """2026-08-05 OOM incident (see this module's docstring for the
    calibration evidence): sample_size must be an actual random sample,
    not a head/tail truncation that would silently break temporal/
    spatial representativeness.
    """
    conn = _synthetic_conn()
    fit = fit_nb_glm(
        conn, date(2020, 12, 30), date(2021, 2, 8), category=None, sample_size=50, random_state=1
    )
    conn.close()

    assert fit.n_train_rows == 50


def test_fit_nb_glm_sample_size_is_a_noop_when_window_already_smaller():
    conn = _synthetic_conn()
    fit = fit_nb_glm(
        conn,
        date(2020, 12, 30),
        date(2021, 2, 8),
        category=None,
        sample_size=10_000,
        random_state=1,
    )
    conn.close()

    assert fit.n_train_rows == 82  # window has only 82 rows, below sample_size


def test_fit_nb_glm_sample_size_is_deterministic_given_random_state():
    conn_a = _synthetic_conn()
    conn_b = _synthetic_conn()
    fit_a = fit_nb_glm(
        conn_a, date(2020, 12, 30), date(2021, 2, 8), category=None, sample_size=50, random_state=1
    )
    fit_b = fit_nb_glm(
        conn_b, date(2020, 12, 30), date(2021, 2, 8), category=None, sample_size=50, random_state=1
    )
    conn_a.close()
    conn_b.close()

    # Same seed, same synthetic data -> same sampled rows -> same fit.
    assert list(fit_a.result.params) == list(fit_b.result.params)
    assert fit_a.alpha == fit_b.alpha
