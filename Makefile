# Convenience targets. Assumes an activated virtualenv (or use .venv/bin/... explicitly).
PY ?= python
PYTEST_ARGS ?= -q

.PHONY: install install-cpu test test-fast test-gpu lint format typecheck ci synth clean

install:            ## editable install with all extras (GPU torch from PyPI/cu wheels pre-installed)
	$(PY) -m pip install -e ".[all]"

install-cpu:        ## editable install with CPU-only torch (CI / laptops)
	$(PY) -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e ".[dev,viz,monai]"

test:               ## full CPU test suite
	$(PY) -m pytest $(PYTEST_ARGS)

test-fast:          ## quick subset (no slow/gpu/external)
	$(PY) -m pytest -m "not gpu and not slow and not external" $(PYTEST_ARGS)

test-gpu:           ## tests that need a CUDA device
	$(PY) -m pytest -m gpu $(PYTEST_ARGS)

lint:               ## ruff lint + format check
	ruff check src tests
	ruff format --check src tests

format:             ## auto-format
	ruff check src tests --fix
	ruff format src tests

typecheck:          ## mypy on the package
	mypy

ci: lint typecheck test-fast

synth:              ## write a synthetic dataset manifest under the Hydra output directory
	sonovision-synth

clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
