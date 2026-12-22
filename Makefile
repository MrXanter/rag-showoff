.PHONY: install lint format typecheck test ingest eval

install:
	uv sync

lint:
	uv run ruff check .
	uv run ruff format --check .

format:
	uv run ruff check --fix .
	uv run ruff format .

typecheck:
	uv run mypy src

test:
	uv run pytest

# Wired up in Phase 2 (ingest/build_index.py).
ingest:
	uv run python -m rag_showoff.ingest.build_index

# Wired up in Phase 4 (eval/report.py).
eval:
	uv run python -m rag_showoff.eval.report
