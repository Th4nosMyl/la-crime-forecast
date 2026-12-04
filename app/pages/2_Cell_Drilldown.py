"""Cell drill-down (Phase 7, docs/01-plan.md): history, prediction, and
SHAP feature attribution for one selected H3 cell.

Cell selection uses a sorted `st.selectbox`, not click-on-map — a pydeck
click handler would need an extra streamlit-component dependency outside
the project's closed stack (ADR-010, "Alternatives considered").
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import shap
import streamlit as st

# Repo-root sys.path bootstrap — see app/pages/1_Risk_Map.py's identical
# block for the full rationale (streamlit run / IDE run button only put
# this script's own directory on sys.path, not the repo root).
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
from src.serving.predict import feature_vector_for_cell, predict_for_date  # noqa: E402

st.set_page_config(page_title="Cell Drill-down", page_icon="🔍", layout="wide")
st.title("Cell Drill-down")

st.markdown(
    "Pick one honeycomb piece from the map and zoom in on it: what happened "
    "there before, what the model predicts for one day, and *why* it "
    "predicted that."
)
st.markdown(
    "Pick one H3 cell and see its incident history, its prediction for a "
    "chosen date, and — below — which features pushed that specific "
    "prediction up or down."
)

min_date, max_date = get_available_date_range()

col1, col2 = st.columns(2)
with col1:
    category_label = st.selectbox("Category", CATEGORY_LABELS, index=0)
with col2:
    target_date = st.date_input("Date", value=max_date, min_value=min_date, max_value=max_date)

category = CATEGORY_BY_LABEL[category_label]
conn = get_connection()
model = get_model(category_label)

preds = predict_for_date(conn, model, category, target_date).sort_values("pred", ascending=False)
h3_cell = st.selectbox(
    "Cell (sorted by predicted risk for the date/category above)",
    preds["h3_cell"],
)

selected_pred = preds.loc[preds["h3_cell"] == h3_cell, "pred"].iloc[0]
st.metric(
    f"Predicted {category_label} count on {target_date.isoformat()}",
    f"{selected_pred:.3f}",
    help=(
        "The model's expected number of incidents in this cell on this "
        "day — a fractional number (e.g. 0.3), not a yes/no prediction, "
        "since most cells see zero incidents on most days."
    ),
)

target_col = TARGET_COLUMN[category]
history = conn.execute(
    f"SELECT date, {target_col} AS y FROM panel_cell_day WHERE h3_cell = ? ORDER BY date",
    [h3_cell],
).fetchdf()

st.subheader("History")
st.caption(
    "This cell's actual incident count over time — the ground truth the model is trained against."
)
st.line_chart(history.set_index("date")["y"])

st.subheader("SHAP feature attribution")
st.markdown(
    "Each bar below shows how much one feature pushed **this model's** "
    "prediction up or down, for **this specific cell and date**, relative to "
    "the model's average prediction. This explains what the model did, not "
    "why the real world works that way — it is a feature attribution "
    "(correlation the model learned), **not a causal claim** about crime."
)
X_row = feature_vector_for_cell(conn, category, target_date, h3_cell)
if X_row.empty:
    st.warning("No feature row available for this cell/date — cannot compute SHAP values.")
else:
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)
    contributions = (
        pd.DataFrame({"feature": X_row.columns, "shap_value": shap_values[0]})
        .assign(abs_value=lambda df: df["shap_value"].abs())
        .sort_values("abs_value", ascending=False)
        .head(20)
        .drop(columns="abs_value")
        .set_index("feature")
    )
    st.bar_chart(contributions)

render_glossary_expander(["SHAP value", "As-of / point-in-time correctness"])
