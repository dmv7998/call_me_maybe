ifneq ($(wildcard /goinfre),)
export UV_CACHE_DIR ?= /goinfre/$(USER)/uv-cache
export UV_PROJECT_ENVIRONMENT ?= /goinfre/$(USER)/venvs/call_me_maybe
export HF_HOME ?= /goinfre/$(USER)/huggingface
endif

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf .mypy_cache .pytest_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy . --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

test:
	uv run pytest -q

.PHONY: install run debug clean lint lint-strict test