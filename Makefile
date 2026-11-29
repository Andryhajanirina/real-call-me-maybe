# Project commands
UV ?= uv
PYTHON ?= python
APP ?= call-me-maybe
ARGS ?=

.PHONY: all install run debug test lint lint-strict clean fclean help

all: install lint test

help:
	@echo "Available targets:"
	@echo "  install     Synchronize project and development dependencies"
	@echo "  run         Run the function-calling application"
	@echo "  debug       Run the application under pdb"
	@echo "  test        Run the automated test suite"
	@echo "  lint        Run Flake8 and Mypy"
	@echo "  lint-strict Run Flake8 and strict Mypy checks"
	@echo "  clean       Remove Python and test caches"
	@echo "  fclean      Remove caches and the project virtual environment"

install:
	$(UV) sync --dev --locked

run:
	@if [ -f .env ]; then \
		$(UV) run --locked --env-file .env $(APP) $(ARGS); \
	else \
		$(UV) run --locked $(APP) $(ARGS); \
	fi

debug:
	@if [ -f .env ]; then \
		$(UV) run --locked --env-file .env $(PYTHON) -m pdb -m call_me_maybe $(ARGS); \
	else \
		$(UV) run --locked $(PYTHON) -m pdb -m call_me_maybe $(ARGS); \
	fi

test:
	$(UV) run --locked pytest -q src/call_me_maybe

lint:
	$(UV) run --locked flake8 src/call_me_maybe
	MYPYPATH=llm_sdk $(UV) run --locked mypy src/call_me_maybe --config-file mypy.ini

lint-strict:
	$(UV) run --locked flake8 src/call_me_maybe
	MYPYPATH=llm_sdk $(UV) run --locked mypy src/call_me_maybe --strict --config-file mypy.ini

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist

fclean: clean
	rm -rf .venv
