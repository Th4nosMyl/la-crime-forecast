"""UI-only helpers shared by app/Home.py and app/pages/*.py. No feature
computation, no model-fitting, no as-of logic — every real query/model
call here is a thin `st.cache_*` wrapper around `src/serving` and
`src/common` (Phase 7, docs/01-plan.md).
"""
