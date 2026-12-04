"""Risk map (Phase 7, docs/01-plan.md): H3 choropleth for a selected date
+ category, top-k% flagging slider, live hit-rate.

Predictions come from `src.serving.predict.predict_for_date`, which calls
`src.models.train.dataset.build_predict_matrix` — the same as-of module
training uses (ADR-003 §A4 part 2, ADR-010). Flagging/hit-rate reuse
`src.models.evaluate.metrics.flagged_mask`/`hit_rate_at_k` — the exact
same top-k% operating point Phase 4/5's PAI already uses, not a second,
parallel selection rule.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

# `streamlit run app/Home.py` (and an IDE "run" button on this file
# directly) only puts this script's own directory on sys.path, not the
# repo root — the `from app...`/`from src...` imports below would
# otherwise raise ModuleNotFoundError outside an explicit `PYTHONPATH=.`
# (found running `make app` in a fresh shell). Walk up from this file
# until a directory containing pyproject.toml is found, rather than a
# fixed parents[N] index, so the same block works from app/Home.py and
# app/pages/*.py despite their different depth.
for _candidate in Path(__file__).resolve().parents:
    if (_candidate / "pyproject.toml").exists():
        if str(_candidate) not in sys.path:
            sys.path.insert(0, str(_candidate))
        break

from app.lib.data import (  # noqa: E402
    CATEGORY_BY_LABEL,
    CATEGORY_LABELS,
    get_available_date_range,
    get_connection,
    get_model,
)
from app.lib.glossary import render_glossary_expander  # noqa: E402
from src.models.evaluate.backtest import TARGET_COLUMN  # noqa: E402
from src.models.evaluate.metrics import flagged_mask, hit_rate_at_k  # noqa: E402
from src.serving.predict import predict_for_date  # noqa: E402

st.set_page_config(page_title="Risk Map", page_icon="🗺️", layout="wide")
st.title("Risk Map")

st.markdown(
    "Imagine the city cut into small honeycomb pieces. Each piece gets a "
    "color based on how 'hot' (risky) it looks for the day and category you "
    "pick below."
)
st.markdown(
    """
Each hexagon below is one **H3 grid cell** — the spatial unit this project
predicts risk for, not an exact address. **Color** = predicted incident
count for the category/date you pick, darker red = higher. **Outlined**
cells are the top-k% flagged as highest-risk by the slider below. The
metrics compare that flagged set against what actually happened that day.
"""
)

min_date, max_date = get_available_date_range()
st.caption(
    f"Selectable range: {min_date.isoformat()}..{max_date.isoformat()} — the "
    "warehouse's own usable-data range (see Home page scope note), not the "
    "current calendar date."
)

col1, col2, col3 = st.columns(3)
with col1:
    category_label = st.selectbox("Category", CATEGORY_LABELS, index=0)
with col2:
    target_date = st.date_input("Date", value=max_date, min_value=min_date, max_value=max_date)
with col3:
    k_percent = st.slider(
        "Flag top k% of cells",
        min_value=1.0,
        max_value=20.0,
        value=5.0,
        step=1.0,
        help=(
            "How much of the map to mark as 'highest risk' — e.g. 5% marks "
            "the riskiest 1-in-20 cells."
        ),
    )

category = CATEGORY_BY_LABEL[category_label]
conn = get_connection()
model = get_model(category_label)

preds = predict_for_date(conn, model, category, target_date)

target_col = TARGET_COLUMN[category]
actual = conn.execute(
    f"SELECT h3_cell, {target_col} AS y_true FROM panel_cell_day WHERE date = ?",
    [target_date],
).fetchdf()

merged = preds.merge(actual, on="h3_cell", how="left")
merged["y_true"] = merged["y_true"].fillna(0.0)
merged["flagged"] = flagged_mask(merged["pred"].to_numpy(), k_percent)

rate = hit_rate_at_k(merged["y_true"].to_numpy(), merged["pred"].to_numpy(), k_percent)

metric_col1, metric_col2, metric_col3 = st.columns(3)
metric_col1.metric(
    "Cells flagged", int(merged["flagged"].sum()), help="Top-k% of cells by predicted risk."
)
metric_col2.metric(
    "Actual incidents that day",
    int(merged["y_true"].sum()),
    help="What really happened on the selected date, for the selected category.",
)
metric_col3.metric(
    f"Hit rate @ top {k_percent:.0f}%",
    "n/a (no incidents that day)" if pd.isna(rate) else f"{rate:.1%}",
    help="Of that day's actual incidents, the fraction that fell inside the flagged cells.",
)

# Simple pale-yellow -> dark-red linear gradient by normalized predicted
# intensity — flagged cells additionally get a solid outline so the
# k%-selection boundary reads clearly on the map, not just in the metrics
# above.
max_pred = merged["pred"].max()
norm = (
    (merged["pred"] / max_pred).clip(lower=0.0, upper=1.0) if max_pred > 0 else merged["pred"] * 0.0
)
merged["fill_color"] = norm.apply(lambda v: [255, int(255 * (1 - v)), int(80 * (1 - v)), 180])
merged["line_color"] = merged["flagged"].apply(lambda f: [0, 0, 0, 255] if f else [0, 0, 0, 0])

layer = pdk.Layer(
    "H3HexagonLayer",
    merged,
    get_hexagon="h3_cell",
    get_fill_color="fill_color",
    get_line_color="line_color",
    line_width_min_pixels=2,
    stroked=True,
    filled=True,
    pickable=True,
)
view_state = pdk.ViewState(latitude=34.0522, longitude=-118.2437, zoom=9)
st.pydeck_chart(
    pdk.Deck(
        layers=[layer],
        initial_view_state=view_state,
        tooltip={
            "text": "cell: {h3_cell}\npredicted: {pred}\nactual: {y_true}\nflagged: {flagged}"
        },
    )
)

render_glossary_expander(["H3 cell", "PAI (Predictive Accuracy Index)", "Hit rate @ k%"])
