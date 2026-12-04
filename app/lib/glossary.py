"""Plain-language term definitions, shared across pages (Phase 7 UI/UX
pass) so PAI/hit-rate/DIR/etc. are worded identically everywhere instead
of three slightly different ad hoc phrasings. Definitional only — no
opinion on whether a given number is "good".
"""

from __future__ import annotations

import streamlit as st

GLOSSARY: dict[str, str] = {
    "H3 cell": (
        "A hexagonal grid cell (~the unit this whole project predicts risk "
        "for) — not an exact address or coordinate. This project deliberately "
        "predicts risk per cell-per-day, never an exact location."
    ),
    "PAI (Predictive Accuracy Index)": (
        "How much better the flagged area does at catching incidents than "
        "flagging the same fraction of area at random. PAI=1 means no better "
        "than random; PAI=5 means ~5x better than random."
    ),
    "Hit rate @ k%": (
        "Of all incidents that actually happened on the selected day, the "
        "fraction that fell inside the top-k% flagged cells."
    ),
    "Disparate Impact Ratio (DIR)": (
        "How much more (or less) often a group of cells is flagged compared "
        "to a uniform-random flagging baseline. DIR=1 means flagged at "
        "exactly the random-baseline rate."
    ),
    "Excess ratio": (
        "DIR normalized by that group's own historical crime rate — the "
        '"does flagging exceed what this group\'s own risk would justify" '
        "question, rather than raw flagging volume."
    ),
    "False Positive Rate (FPR) parity": (
        "Whether flagged-but-incident-free cells occur at a similar rate "
        "across different socioeconomic groups, or unevenly."
    ),
    "SHAP value": (
        "How much one feature pushed this model's prediction up or down for "
        "one specific cell/day, relative to the model's average prediction. "
        "It explains what the model did, not why the real world works that "
        "way — a feature attribution, not a causal claim."
    ),
    "As-of / point-in-time correctness": (
        "Every feature used for a prediction on day t is built only from "
        "data that was actually knowable by day t — no peeking at the future, "
        "even accidentally."
    ),
}


def render_glossary_expander(terms: list[str], title: str = "Glossary") -> None:
    with st.expander(title):
        for term in terms:
            st.markdown(f"**{term}** — {GLOSSARY[term]}")
