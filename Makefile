# Keep the dependency versions selected by the CI test matrix.
UVRUN := uv run --active --no-sync
UVSYNC := uv sync --active --inexact

.PHONY: all help install develop develop-update
.PHONY: lint lint-fix ruff format format-fix fix typecheck
.PHONY: test test-fast coverage docs docs-preview
.PHONY: build dist release-major release-minor release-patch
.PHONY: clean clean-build clean-cache clean-test

all: help

help: Makefile
	@awk -F ':.*## ' '/^[a-z].*## / {printf "  %-16s %s\n", $$1, $$2}' $<

install: ## Install Mizani as a non-editable package
	$(UVSYNC) --no-editable --reinstall-package mizani

develop: ## Install Mizani in editable mode with development and docs tools
	$(UVSYNC) --extra all --group doc

develop-update: ## Upgrade development dependencies and pre-commit hooks
	$(UVSYNC) --extra all --group doc --upgrade
	$(UVRUN) pre-commit autoupdate

lint: ## Check for lint errors with Ruff
	$(UVRUN) ruff check . $(args)

ruff: lint ## Run the same checks as lint

lint-fix: ## Fix lint errors with Ruff
	$(UVRUN) ruff check --fix .

format: ## Check formatting with Ruff
	$(UVRUN) ruff format --check .

fix: lint-fix ## Fix lint errors and format the code
format-fix: ## Format the code with Ruff
fix format-fix:
	$(UVRUN) ruff format .

typecheck: ## Check types with Pyright
	$(UVRUN) pyright

test: ## Run all tests, including slow tests
	$(UVRUN) pytest --runslow

test-fast: ## Run all tests except slow tests
	$(UVRUN) pytest

coverage: ## Show coverage from the last test run and open the HTML report
	$(UVRUN) coverage report -m
	$(UVRUN) coverage html
	$(UVRUN) python -m webbrowser htmlcov/index.html

docs docs-preview: export GREAT_DOCS_QUARTO = q2

docs: ## Build the documentation
	$(UVRUN) great-docs build

docs-preview: ## Preview the documentation locally
	$(UVRUN) great-docs preview

dist: clean-build ## Build the source distribution and wheel
	uv build

build: dist ## Build the same packages as dist

release-major: ## Copy the major release checklist to the clipboard
release-minor: ## Copy the minor release checklist to the clipboard
release-patch: ## Copy the patch release checklist to the clipboard
release-major release-minor release-patch: release-%:
	@$(UVRUN) python tools/release-checklist.py $*

clean: clean-build clean-cache clean-test ## Run all three cleanup tasks

clean-build: ## Remove build artefacts
	rm -fr build dist mizani.egg-info

clean-cache: ## Remove Python bytecode caches
	find mizani tests tools -type d -name __pycache__ -prune -exec rm -fr {} +

clean-test: ## Remove test and coverage artefacts
	rm -fr .pytest_cache htmlcov
	rm -f .coverage .coverage.* coverage.xml
