.PHONY: setup test lint ingest dbt features train app orchestrate export-serving-data

setup:
	uv sync
	uv run pre-commit install

test:
	uv run pytest
	uv run ruff check .

lint:
	uv run ruff check .
	uv run ruff format --check .

ingest:
	@echo "Phase 1 not implemented yet — see docs/01-plan.md"; exit 1

dbt:
	uv run python -m warehouse.run_dbt build

features:
	@echo "Phase 3 not implemented yet — see docs/01-plan.md"; exit 1

train:
	@echo "Phase 5 not implemented yet — see docs/01-plan.md"; exit 1

# Phase 7: Streamlit app. Each entry point (app/Home.py, app/pages/*.py)
# bootstraps the repo root onto sys.path itself (see 1_Risk_Map.py's
# bootstrap block docstring) — no PYTHONPATH needed here, and the same
# `uv run streamlit run app/Home.py` also works from an IDE run
# configuration or a plain fresh-shell invocation, not just via `make`.
app:
	uv run streamlit run app/Home.py

# Phase 6: one Prefect flow run, ingest -> dbt build -> features -> retrain
# -> publish (docs/01-plan.md Phase 6 acceptance). Manually/on-demand
# triggered — no cron schedule wired (ADR-009: the source dataset is
# frozen, ADR-003).
orchestrate:
	uv run python -m flows.pipeline

# Regenerates data/serving/*.parquet from the full data/warehouse.duckdb —
# the slim snapshot the deployed app falls back to when the full warehouse
# isn't present (see app/lib/data.py's get_connection() and
# scripts/export_serving_snapshot.py). Re-run after any retrain/refresh
# that changes panel_cell_day/features_cell_day/dim_date, then commit the
# updated parquet files.
export-serving-data:
	uv run python -m scripts.export_serving_snapshot
