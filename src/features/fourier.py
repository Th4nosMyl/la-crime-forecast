"""Fourier terms (docs/00-problem-statement.md §4: "Fourier terms για
περιόδους 7 και 365.25 (2-3 harmonics έκαστη)"). Explicitly not part of
dim_date (decided during that model's Phase 2 round) — computed here from
`date` instead.

Phase variable: a continuous day count (ordinal days since a fixed epoch),
not `day_of_year`. `day_of_year` resets to 1 every January 1st, and since
365 (or 366, leap years) is not a multiple of 7, that reset shifts the
weekly cycle's phase at every year boundary — two different days of the
week can land on the same day_of_year-derived angle, and the same day of
the week gets a different angle in different years (round 16 code review:
verified 2020-12-30 (Wed) and 2021-01-01 (Fri) produced an identical
sin value under the old day_of_year-based implementation). A continuous
day count has no such reset, so the 7-day cycle stays aligned to the
actual day of the week across every year boundary in the dataset. Used for
both periods (not only the weekly one) — one phase variable, not a
special case per period.

Known-at-t: every value here is a deterministic function
of the calendar date alone — day count, sin, cos. No as-of filtering
applies (src/features/asof.py is not used in this module): a future
calendar date's Fourier value is exactly as computable today as the
current date's, so there is nothing that could leak from "not yet known"
data. This is the one Phase 3 feature family exempt from the as-of
mechanism, and it is exempt for a structural reason (no data dependency at
all), not a scope shortcut.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.config import load_config


def build_fourier_features(
    dates: pd.Series,
    periods: dict[str, float] | None = None,
    harmonics: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Fourier terms for each named period/harmonic count.

    Args:
        dates: a Series of dates (dim_date.date) — the continuous day count
            is derived from these, not passed in separately, so the two
            can never desync.
        periods: {name: period_in_days}. Defaults to conf/features.yml's
            fourier_periods (weekly=7, annual=365.25).
        harmonics: {name: n_harmonics}. Defaults to conf/features.yml's
            fourier_harmonics.

    Returns columns: date, fourier_<name>_sin_<h>, fourier_<name>_cos_<h>
    for h in 1..harmonics[name], for each name in periods.
    """
    config = load_config("features")
    if periods is None:
        periods = config["fourier_periods"]
    if harmonics is None:
        harmonics = config["fourier_harmonics"]

    dates = pd.to_datetime(dates)
    # Ordinal day count (days since a fixed epoch), not day_of_year — see
    # module docstring for why day_of_year breaks the weekly cycle's phase
    # at year boundaries.
    day_count = dates.map(lambda d: d.toordinal()).to_numpy()

    result = {"date": dates}
    for name, period in periods.items():
        n_harmonics = harmonics[name]
        for h in range(1, n_harmonics + 1):
            angle = 2 * np.pi * h * day_count / period
            result[f"fourier_{name}_sin_{h}"] = np.sin(angle)
            result[f"fourier_{name}_cos_{h}"] = np.cos(angle)

    return pd.DataFrame(result)
