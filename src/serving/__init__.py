"""Phase 7 serving path (docs/01-plan.md Phase 7, ADR-003 §A4, ADR-010).

Thin wrappers over already-existing training-side modules
(`src.models.train.dataset`, MLflow registry) — no new as-of feature
logic, no new model-fitting logic. `app/` imports only from here, never
recomputes a feature or reimplements a model load itself.
"""
