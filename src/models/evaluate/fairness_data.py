"""One-time ACS + TIGER fetch (docs/decisions/ADR-008-fairness-audit-
methodology.md §Δεδομένα) — static external artifact for the fairness
audit, not part of `ingestion/`'s Socrata pipeline (no re-ingestion,
retention, or incremental-update logic; run manually, not from Prefect).

Two independent sources, both official Census Bureau endpoints, both
verified live (2026-08-05) before this module was written — see ADR-008
§Δεδομένα's "Δεύτερη διόρθωση" for why the original plan (cartographic
boundary files as GeoJSON) was wrong and this is the corrected source:

- ACS 5-year socioeconomic variables: `api.census.gov`'s Data API.
  Requires a free Census API key (`api.census.gov/data/key_signup.html`)
  — the Bureau now requires a key on every Data API request, verified by
  a live unauthenticated call failing with "A valid key must be included".
- TIGER tract geometries: TIGERweb's ArcGIS REST service
  (`tigerweb.geo.census.gov`), full-resolution TIGER/Line (not a
  generalized/cartographic tier — the most precise geometry available,
  which is *better* for ADR-008 §5's boundary-cell concern than any
  generalized tier would have been). No API key needed (map service, not
  the Data API). Native `f=geojson` output — `shapely.geometry.shape()`
  reads the response directly, no shapefile parser dependency.
"""

from __future__ import annotations

import json
import os

import pandas as pd
import requests

from src.common.config import REPO_ROOT

# LA County (docs/decisions/ADR-008-fairness-audit-methodology.md
# §Δεδομένα): FIPS state=06 (California), county=037 (Los Angeles).
_STATE_FIPS = "06"
_COUNTY_FIPS = "037"

# 2023: most recent ACS 5-year vintage covering the backtest evaluation
# window (ADR-008 §Δεδομένα).
_ACS_YEAR = 2023

# ADR-008 §Δεδομένα's variable list: median household income, poverty
# counts (rate is `poverty_below/poverty_universe`, not a single
# variable), race/ethnicity composition, total population (context only,
# never a denominator — ADR-008 §3).
_ACS_VARIABLES = {
    "median_household_income": "B19013_001E",
    "poverty_universe": "B17001_001E",
    "poverty_below": "B17001_002E",
    "total_population": "B01003_001E",
    "race_universe": "B03002_001E",
    "white_alone_nh": "B03002_003E",
    "black_alone_nh": "B03002_004E",
    "asian_alone_nh": "B03002_006E",
    "hispanic_or_latino": "B03002_012E",
}

_TIGERWEB_TRACTS_URL = (
    "https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/Tracts_Blocks/MapServer/4/query"
)

_OUTPUT_DIR = REPO_ROOT / "data" / "external" / "acs_tiger"


def fetch_acs_variables(api_key: str) -> pd.DataFrame:
    """One ACS Data API call, every LA County tract at once (`tract:*`) —
    `_ACS_VARIABLES.values()`'s codes plus `NAME`. Returns one row per
    tract, columns: `geoid` + the friendly names in `_ACS_VARIABLES`
    (raw ACS estimates, no derived percentages — `fairness_metrics.py`'s
    consumer computes those, this module only fetches).
    """
    codes = list(_ACS_VARIABLES.values())
    url = f"https://api.census.gov/data/{_ACS_YEAR}/acs/acs5"
    params = {
        "get": ",".join(["NAME", *codes]),
        "for": "tract:*",
        "in": f"state:{_STATE_FIPS} county:{_COUNTY_FIPS}",
        "key": api_key,
    }
    response = requests.get(url, params=params, timeout=60)
    response.raise_for_status()
    rows = response.json()
    header, *data_rows = rows

    df = pd.DataFrame(data_rows, columns=header)
    # GEOID = state + county + tract, 11-digit fixed-width (matches
    # TIGERweb's GEOID field — the join key between the two sources).
    df["geoid"] = df["state"] + df["county"] + df["tract"]
    assert (df["geoid"].str.len() == 11).all(), "GEOID must be 11-digit fixed-width"
    rename = {code: name for name, code in _ACS_VARIABLES.items()}
    df = df.rename(columns=rename)
    numeric_cols = list(_ACS_VARIABLES.keys())
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    # 2026-08-05 real-fetch incident: ACS detailed-table cells without a
    # reliable estimate are encoded as large-magnitude negative sentinels
    # (most commonly -666666666, "estimate not available" — also seen:
    # -999999999, -888888888, -555555555, -333333333, -222222222 across
    # other ACS tables), not NaN — `pd.to_numeric` parses them as valid
    # numbers and they pass through silently. 45/2,498 LA County tracts
    # had -666666666 in median_household_income on the real fetch,
    # dragging the column mean to -11.9M. None of this module's variables
    # (income, population/poverty/race counts) are ever legitimately
    # negative, so any negative value here is a sentinel, not data —
    # masked to NaN by sign rather than an exact-match list, so an
    # undocumented sentinel this list doesn't happen to name is still
    # caught.
    df[numeric_cols] = df[numeric_cols].mask(df[numeric_cols] < 0)
    return df[["geoid", "NAME", *numeric_cols]]


def fetch_tiger_tracts_geojson() -> dict:
    """One TIGERweb query, every LA County tract geometry at once —
    `maxRecordCount=100000` on this layer (verified live, 2026-08-05)
    comfortably covers LA County's ~2,346 tracts, so no pagination is
    needed. Returns the raw GeoJSON `FeatureCollection` dict as received
    — `fairness_spatial.py` consumes it via `shapely.geometry.shape()`
    per feature, not this module's job to parse geometry.
    """
    params = {
        "where": f"STATE='{_STATE_FIPS}' AND COUNTY='{_COUNTY_FIPS}'",
        "outFields": "GEOID,STATE,COUNTY,TRACT,NAME",
        "f": "geojson",
        "returnGeometry": "true",
    }
    response = requests.get(_TIGERWEB_TRACTS_URL, params=params, timeout=120)
    response.raise_for_status()
    geojson = response.json()
    if "features" not in geojson:
        raise ValueError(f"unexpected TIGERweb response shape: {list(geojson.keys())}")
    return geojson


def main() -> None:
    api_key = os.environ.get("CENSUS_API_KEY")
    if not api_key:
        raise RuntimeError(
            "CENSUS_API_KEY is not set. The Census Data API requires a free key on "
            "every request (api.census.gov/data/key_signup.html) — sign up and set "
            "CENSUS_API_KEY before running this script. TIGERweb (the geometry fetch) "
            "does not need a key, only the ACS fetch does."
        )

    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    acs_df = fetch_acs_variables(api_key)
    acs_path = _OUTPUT_DIR / f"acs_la_county_{_ACS_YEAR}.parquet"
    acs_df.to_parquet(acs_path, index=False)
    print(f"wrote {acs_path} ({len(acs_df)} tracts)")

    tiger_geojson = fetch_tiger_tracts_geojson()
    tiger_path = _OUTPUT_DIR / f"tiger_tracts_la_county_{_ACS_YEAR}.geojson"
    with tiger_path.open("w") as f:
        json.dump(tiger_geojson, f)
    print(f"wrote {tiger_path} ({len(tiger_geojson['features'])} tract geometries)")


if __name__ == "__main__":
    main()
