"""Distance from each v1 incident to the mean coordinate of its LAPD area.

Context for the dated v1 note in the v1 lessons document under ``docs/``: the v1 explanation
for the 0.12 km error ("the model reconstructs the area centroid") predicts a
small distance. Input is the v1 dataset ``reference/LAPD-Dataset-Cleaned.csv``,
which is NOT committed (gitignored, 421 MB). Nothing is imported from
``reference/``.
Run: ``python -m analysis.reanalysis_2026_12.v1_centroid_distance [csv_path]``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.reanalysis_2026_12._common import REPO, write_report

DEFAULT_CSV = REPO / "reference" / "LAPD-Dataset-Cleaned.csv"
EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km between arrays of points."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    h = (
        np.sin((p2 - p1) / 2) ** 2
        + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(h))


def main(csv: Path = DEFAULT_CSV) -> None:
    df = pd.read_csv(csv, low_memory=False)
    cols = {c.lower(): c for c in df.columns}
    lat, lon = cols["latitude"], cols["longitude"]
    area = cols.get("lapd_area_id") or cols["area"]
    d = df[[lat, lon, area]].dropna()
    d = d[(d[lat] != 0) & (d[lon] != 0)]
    cen = d.groupby(area)[[lat, lon]].transform("mean")
    km = pd.Series(haversine_km(d[lat], d[lon], cen[lat], cen[lon]))
    write_report(
        "v1_centroid_distance",
        "analysis/reanalysis_2026_12/v1_centroid_distance.py",
        [f"{csv.name} (v1 dataset, not committed)"],
        {
            "input_file": csv.name,
            "rows_in_file": int(len(df)),
            "rows": int(len(d)),
            "areas": int(d[area].nunique()),
            "mean_km": float(km.mean()),
            "median_km": float(km.median()),
            "p90_km": float(km.quantile(0.9)),
            "centroid_definition": "mean of the latitude/longitude of the area's incidents",
        },
        "Mean/median/p90 distance of a v1 incident to the mean coordinate of its LAPD area.",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CSV)
