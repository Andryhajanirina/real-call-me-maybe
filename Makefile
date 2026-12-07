# Project commands
UV ?= uv
PYTHON ?= python
APP ?= call-me-maybe
ARGS ?=

GREEN       := \033[0;32m
INFO_COLOR  := \033[0;36m
INFO_BOLD   := \033[1;36m
WARN_COLOR  := \033[0;93m
WARN_BOLD   := \033[1;93m
ERROR_COLOR := \033[0;31m
ERROR_BOLD  := \033[1;31m
RESET       := \033[0m

AUTHOR=andry-ha
PROJECT_NAME=Call_Me_Maybe
PROJECT_START_DATE=2026-08-19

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
	@echo "$(WARN_COLOR)╔════════════════════════════════════════════════════════════════╗"
	@echo "$(WARN_COLOR)║                                                                ║"
	@echo "$(WARN_COLOR)║  44  44    2222    $(GREEN)Made with ♥ by $(AUTHOR) $(WARN_COLOR)                    ║"
	@echo "$(WARN_COLOR)║  44  44   22  22   Project: $(INFO_COLOR)$(PROJECT_NAME) $(WARN_COLOR)                     ║"
	@echo "$(WARN_COLOR)║  444444      22    Started in: $(INFO_COLOR)$(PROJECT_START_DATE) $(WARN_COLOR)                     ║"
	@echo "$(WARN_COLOR)║      44     22                                                 ║"
	@echo "$(WARN_COLOR)║      44   222222                                               ║"
	@echo "$(WARN_COLOR)║                                                                ║"
	@echo "$(WARN_COLOR)╚════════════════════════════════════════════════════════════════╝"
	@echo
	$(UV) sync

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
	$(UV) run --locked flake8 . --extend-exclude=.venv
	$(UV) run --locked mypy . --exclude '(^|/)\\.venv/' \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs

lint-strict:
	$(UV) run --locked flake8 . --extend-exclude=.venv
	$(UV) run --locked mypy . --strict --exclude '(^|/)\\.venv/'

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist

fclean: clean
	rm -rf .venv
