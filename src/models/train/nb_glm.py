"""Negative Binomial GLM (docs/00-problem-statement.md §7 — "ερμηνεύσιμο
σημείο αναφοράς, ελέγχει αν το boosting προσθέτει πραγματική αξία πάνω
από γραμμική δομή"). NB2 parametrization, `statsmodels`' MLE jointly
estimates the dispersion `alpha` alongside the linear coefficients — no
hyperparameter search: ADR-007 (docs/decisions/ADR-007-optuna-search-
space.md) is scoped to LightGBM only ("Το NB GLM δεν έχει hyperparameter
search"), a single fit per (train window, category), same dataset
assembly (`src.models.train.dataset.build_train_matrix`) as
`lgbm_poisson.py` — no separate as-of/cold-start logic here either.

The estimated `alpha` is deliberately surfaced on `NBGLMFit`, not just an
internal fitting detail: it is the evidence for/against the "Tweedie out
of scope" call — `alpha` close to 0
means the data is close to equidispersed (Poisson was already adequate,
Tweedie unnecessary); `alpha` clearly above 0 is quantitative
overdispersion evidence worth reporting alongside the LightGBM-Poisson
vs B3 comparison in `model_backtest.py`'s eventual report.

⚠️ Interpretation caveat (review finding, not yet actionable — no
interpretation/reporting code exists yet to fix): `dataset.py`'s
`_CALENDAR_COLUMNS` passes `day_of_week` (0-6) and `month` (1-12) into
`X` as raw integers, shared unchanged between this module and
`lgbm_poisson.py`. LightGBM (split-based) tolerates that fine; a log-
linear NB GLM (`log(μ) = Xβ`) does not — a single coefficient on
`day_of_week` silently assumes a monotonic, linear-in-day-index effect
(e.g. "Sunday (6) has 6x Monday (1)'s effect"), which is arbitrary for a
cyclical variable. `fourier_weekly_sin_1`/`fourier_annual_cos_3` already
exist on the allow-list specifically for GLM-compatible cyclical
encoding — the raw `day_of_week`/`month` columns were plausibly meant
for tree models only. Does not affect §9's actual gating metrics (mean
Poisson deviance, PAI@5) and does not block this module's fit. **Must be
addressed (drop raw day_of_week/month from this GLM's `X`, or otherwise
recode) before any section that reports/interprets NB GLM coefficients
by name is written** — reading `result.params["day_of_week"]` at face
value today would be a misleading, GLM-consequential misstatement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial, NegativeBinomialResults

from src.models.train.dataset import build_train_matrix


@dataclass(frozen=True)
class NBGLMFit:
    """Audit trail, same spirit as Phase 4's B4Fit (bandwidth/n_incidents/
    window per fold) — `result` is the full statsmodels fit (coefficients,
    standard errors, everything needed for interpretation), `alpha` and
    `feature_names` are pulled out explicitly since they are the two
    things every caller of this function actually needs without digging
    into statsmodels internals.
    """

    result: NegativeBinomialResults
    alpha: float
    feature_names: list[str]
    # Actual row count used for this fit, post-subsampling if any
    # (fit_nb_glm's sample_size docstring) — machine-visible so
    # model_backtest.py's report can state the LightGBM/NB GLM training
    # asymmetry explicitly per-fold, not just in a docstring.
    n_train_rows: int
    # statsmodels' own optimizer convergence flag (`result.mle_retvals
    # ["converged"]`, verified directly against a real fit — not
    # documentation). Surfaced explicitly so an unusual per-fold deviance
    # can be attributed to non-convergence with evidence, not a guess —
    # review finding: `alpha` alone does not reliably signal a bad fit
    # (an unstable coefficient set on the correlated lag/roll/k-ring
    # feature family, see fit_nb_glm's docstring, can produce a poor
    # out-of-sample fit on a particular random subsample while alpha
    # itself stays in a perfectly ordinary range).
    converged: bool


def fit_nb_glm(
    conn: duckdb.DuckDBPyConnection,
    train_start: date,
    train_end: date,
    category: str | None,
    sample_size: int | None = None,
    random_state: int | None = None,
) -> NBGLMFit:
    """One MLE fit over [effective_train_start(train_start), train_end]
    (ADR-006, applied inside `build_train_matrix` — not reapplied here).

    `sample_size`/`random_state` (evidence-based subsampling, 2026-08-05
    real-data OOM incident — see `src/models/evaluate/model_backtest.py`'s
    `run_model_backtest_isolated` docstring for the full incident):
    statsmodels' `NegativeBinomial` MLE on the full ~1.59M-row largest
    outer-backtest training window (fold 12) exceeded a 13GB cap and was
    OOM-killed within ~13s — an internal statsmodels memory cost (n x k
    temporaries during gradient/Hessian evaluation across ~218 features),
    not a `dataset.py` or DuckDB issue; float32 features (dataset.py's
    own memory fix) did not help this specific step, since `.astype(
    float)` below upcasts back to float64 regardless.

    Calibrated directly on `data/warehouse.duckdb` (fold 12's real
    training window, 2026-08-05, not guessed): two independent random
    samples of `n=200_000` gave near-identical **predictions/deviance**
    (correlation 0.988, mean Poisson deviance 0.7324 vs 0.7325 — ~0.01%
    difference) despite wildly unstable **individual coefficients** on
    the correlated lag/roll/k-ring feature family (max relative diff 84x
    at n=200,000, vs 276x at n=100,000 — improving with more data, but
    not converging) — a textbook multicollinearity signature: unstable
    coefficients, stable predictions. `n=200,000` is therefore
    evidence-based for the prediction/deviance use docs/00-problem-
    statement.md §9's comparison actually needs, **not** for reading
    individual coefficient values by name — that instability is a
    structural property of this GLM's (highly correlated,
    tree-model-oriented) feature set, not a sample-size problem that
    more data would resolve, layered on top of the day_of_week/month
    interpretation caveat in this module's docstring above.

    Sampling is a **random** `X.sample(n=sample_size, random_state=
    random_state)` on the already as-of-correct/cold-start-clamped
    training rows — never a sequential head/tail truncation, which would
    silently break the temporal/spatial representativeness of the
    window. `sample_size=None` (the default) disables subsampling
    entirely — every existing caller/test that doesn't pass it keeps
    fitting on the full window unchanged. When given, sampling is a
    no-op if the window already has fewer rows than `sample_size`.

    `random_state` should be the one shared `conf/base.yml` seed
    (`load_config("base")["random_seed"]`) — same seed source as every
    other seeded randomness in this project (ADR-007's `TPESampler`,
    etc., κανόνας 7). Read by the caller, not by this function: `fit_nb_
    glm` stays a pure function of its arguments, no hidden config read.

    ⚠️ Report-writing note (not yet actionable — no report exists yet):
    NB GLM trains on a `sample_size`-row subsample while LightGBM
    (`lgbm_poisson.fit_final`) trains on the full window — an explicit,
    intentional asymmetry, not an oversight. Both models still evaluate
    on the identical, full eval window (`build_predict_matrix`), so
    `evaluate_predictions`' metrics remain fairly comparable. **Any §9
    comparison table/report MUST state this asymmetry explicitly** — an
    "NB GLM underperforms LightGBM" finding could otherwise be
    misattributed to model structure/capacity instead of training
    sample size.

    `sm.add_constant(X, has_constant="add")` before fit: statsmodels'
    `NegativeBinomial` does not add an intercept automatically (unlike
    e.g. R's `glm`) — omitting it would misspecify the model (a blocking
    finding from Phase 5 planning review on this exact point).
    `has_constant="add"` is explicit, not the default "skip": the
    allow-listed feature columns from `build_train_matrix` never include
    a pre-existing constant column, so there is nothing for `sm.
    add_constant` to (correctly) skip — "add" makes that assumption an
    explicit contract instead of a silent default.

    `X`/`y` are passed as pandas objects, not `.to_numpy()`: statsmodels
    is pandas-aware and keeps `X`'s column names as `exog_names`
    (verified directly — `result.params.index` mirrors `X_with_const.
    columns` exactly, `"alpha"` appended as the last entry by
    `loglike_method="nb2"`), which is what makes `feature_names` below
    meaningful instead of positional (`x1`, `x2`, ...).

    `.astype(float)` on `X_with_const`: `build_train_matrix`'s calendar
    columns (`is_weekend`/`is_us_holiday`, from `dim_date`) are `bool`,
    mixed with the rest's `float`/`int` — a plain pandas DataFrame with
    mixed dtypes converts to a numpy `object` array under the hood, which
    statsmodels' endog/exog handling rejects outright (`ValueError:
    Pandas data cast to numpy dtype of object`, caught empirically while
    writing this module, not from documentation). LightGBM (`lgbm_
    poisson.py`) never hit this — it accepts a mixed-dtype DataFrame
    directly — so this is specific to the statsmodels path, not a
    `dataset.py` bug.
    """
    X, y = build_train_matrix(conn, train_start, train_end, category)
    if sample_size is not None and len(X) > sample_size:
        sampled_index = X.sample(n=sample_size, random_state=random_state).index
        X = X.loc[sampled_index]
        y = y.loc[sampled_index]
    X_with_const = sm.add_constant(X, has_constant="add").astype(float)

    model = NegativeBinomial(y, X_with_const, loglike_method="nb2")
    result = model.fit(disp=False)

    return NBGLMFit(
        result=result,
        alpha=float(result.params["alpha"]),
        feature_names=list(X_with_const.columns),
        n_train_rows=len(X_with_const),
        converged=bool(result.mle_retvals.get("converged", False)),
    )


def predict_nb_glm(fit: NBGLMFit, X: pd.DataFrame) -> np.ndarray:
    """Predicted mean count for new rows (e.g. `model_backtest.py`'s
    `build_predict_matrix`-built eval-window `X`), given a fitted
    `NBGLMFit`.

    Applies the exact same `sm.add_constant(X, has_constant="add").
    astype(float)` transform `fit_nb_glm` used at training time — kept
    here, not duplicated in `model_backtest.py`, so the two can never
    drift apart (same reuse-not-duplicate concern as ADR-007's
    `_FIXED_PARAMS` review finding in `lgbm_poisson.py`). `X`'s columns
    are identical in name/order to what `fit_nb_glm` was called with
    (both go through `dataset._select_rows`'s same `_allowed_feature_
    columns()`/`_CALENDAR_COLUMNS` for the same `category`), so `sm.
    add_constant` always prepends `"const"` first, same position as at
    fit time — `fit.result.predict` does not require the caller to
    re-align columns by name.

    `.result.predict(...)` already returns the predicted **mean count**
    (verified directly — not the linear predictor `Xβ`, no manual
    `np.exp` needed here), same scale as `y`/LightGBM's `.predict()`
    output, so `evaluate_predictions` can score both models' predictions
    with the same metrics without a model-specific transform.
    """
    X_with_const = sm.add_constant(X, has_constant="add").astype(float)
    return fit.result.predict(X_with_const).to_numpy()
