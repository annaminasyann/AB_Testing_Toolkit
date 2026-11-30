PYTHON ?= python

.PHONY: install lint test report clean

install:
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

test:
	$(PYTHON) -m pytest

report:
	$(PYTHON) -m abtest.report --out reports

clean:
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
