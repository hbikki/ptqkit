# Developer tasks. `make help` lists them. Run them from the environment `make install` filled,
# or name its interpreter: make check PYTHON=.venv/bin/python
PYTHON ?= python
VERSION := $(shell sed -n 's/^__version__ = "\(.*\)"/\1/p' src/ptqkit/__init__.py)
IMAGE ?= ptqkit:$(VERSION)

.PHONY: help install hooks lint format typecheck imports test coverage check build image clean

help:  ## List the tasks
	@grep -E '^[a-z]+:.*##' $(MAKEFILE_LIST) | sed 's/:.*## /\t/'

install:  ## Install ptqkit for development, with the test, lint and build tools
	$(PYTHON) -m pip install -e '.[dev]' safetensors

hooks:  ## Run the lint, type and layer checks on every `git commit` (once per clone)
	$(PYTHON) -m pre_commit install

lint:  ## Check style, complexity, docstrings, common bugs and formatting
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

format:  ## Fix what can be fixed, and format
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

typecheck:  ## Check the types of the package (mypy, strict)
	$(PYTHON) -m mypy

imports:  ## Check that each package imports only from the layers below it, and that ptq never imports torch
	$(PYTHON) -c 'from importlinter.cli import lint_imports_command; lint_imports_command()'

test:  ## Run the tests (under three minutes, no GPU, no network)
	$(PYTHON) -m pytest

coverage:  ## Run the tests and fail if too little of the package is covered (the threshold is in pyproject.toml)
	$(PYTHON) -m pytest --cov --cov-report=term-missing:skip-covered

check: lint typecheck imports coverage  ## Everything a change must pass

build:  ## Build the wheel and the source distribution into dist/
	$(PYTHON) -m build

image:  ## Build the Docker image
	docker build -t $(IMAGE) .

clean:  ## Remove build and cache directories
	rm -rf build dist htmlcov .coverage .pytest_cache .mypy_cache .ruff_cache .import_linter_cache
