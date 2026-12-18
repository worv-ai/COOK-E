PYTHON ?= python3
VENV ?= .venv
VENV_PYTHON := $(VENV)/bin/python
CONSTRAINTS ?=
MUJOCO_GL ?= osmesa
PYTEST_ARGS ?=

.PHONY: help setup bootstrap check test validate package verify ensure-venv

help:
	@echo "make setup      # create the local development environment"
	@echo "make check      # run static checks"
	@echo "make test       # run the unit tests with pytest (MUJOCO_GL=osmesa by default)"
	@echo "make validate   # validate repository records"
	@echo "make package    # build the Python wheel"
	@echo "make verify     # run check, test, validate, and package"
	@echo "make bootstrap  # setup and verify a clean clone"

setup:
	@$(PYTHON) -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 is required"'
	$(PYTHON) -m venv $(VENV)
	$(VENV_PYTHON) -m pip install --disable-pip-version-check $(if $(CONSTRAINTS),-c $(CONSTRAINTS)) -e '.[dev]'

bootstrap: setup verify

ensure-venv:
	@test -x "$(VENV_PYTHON)" || (echo "Run 'make setup' first." >&2; exit 2)

check: ensure-venv
	$(VENV_PYTHON) -m ruff check scripts tests

test: ensure-venv
	PYTHONPATH=.:scripts/run MUJOCO_GL=$(MUJOCO_GL) $(VENV_PYTHON) -m pytest tests -q -p no:cacheprovider --continue-on-collection-errors $(PYTEST_ARGS)

validate: ensure-venv
	$(VENV_PYTHON) scripts/tools/validate_docs.py
	$(VENV_PYTHON) scripts/tools/validate_portability.py

package: ensure-venv
	$(VENV_PYTHON) -m build

verify: check test validate package
