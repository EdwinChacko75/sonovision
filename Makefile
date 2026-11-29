# Convenience targets. Assumes an activated virtualenv (or use .venv/bin/... explicitly).
PY ?= python
PYTEST_ARGS ?= -q

.PHONY: install install-cpu test test-fast test-gpu lint format typecheck ci synth clean aws-status aws-start aws-stop aws-ssh aws-upload-data aws-upload-cache aws-pull-data aws-pull-outputs sync-push sync-pull sync-push-cache sync-pull-cache sync-list view

install:            ## editable install with all extras (GPU torch from PyPI/cu wheels pre-installed)
	$(PY) -m pip install -e ".[all]"

install-cpu:        ## editable install with CPU-only torch (CI / laptops)
	$(PY) -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
	$(PY) -m pip install -e ".[dev,viz,web,monai]"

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

# Browser viewer: make view MODE=review SUBJECT=263L RUNS="compounding=outputs/run-a implicitvol=outputs/run-b"
#                 make view MODE=learn SUBJECT=263L RUNS=outputs/run-a
MODE ?= review
view:               ## serve the browser viewer for RUNS on this machine (prints the URL to open)
	@test -n "$(RUNS)" || (echo "set RUNS to one or more run directories (LABEL=path allowed)"; exit 2)
	sonovision-web $(MODE) $(RUNS) $(if $(SUBJECT),--subject $(SUBJECT),)

# --- AWS: one persistent GPU instance, stopped when idle (see scripts/aws/instance.sh) ---
aws-status:         ## our instance plus every other instance in the account
	scripts/aws/instance.sh status

aws-start:          ## resume the stopped GPU instance
	scripts/aws/instance.sh start

aws-stop:           ## stop it (no compute charge while stopped; disk and env are kept)
	scripts/aws/instance.sh stop

aws-ssh:            ## SSH into the running instance
	scripts/aws/instance.sh ssh

aws-upload-data:    ## local data/raw -> S3 (run once per new dataset)
	scripts/aws/instance.sh upload-data

aws-upload-cache:   ## local data/cache -> S3 (after building a new preprocessed cache)
	scripts/aws/instance.sh upload-cache

aws-pull-data:      ## S3 raw + cache -> local data/ (new teammate or machine)
	scripts/aws/instance.sh pull-data

aws-pull-outputs:   ## S3 outputs -> outputs/aws (everything; prefer sync-pull for one run)
	scripts/aws/instance.sh pull-outputs

# --- Run outputs and the reconstruction cache in S3 (sonovision-sync; docs/compute.md) ---
TIER ?= records
sync-push:          ## one run directory -> s3://bucket/outputs/<run>   (make sync-push RUN=outputs/x TIER=checkpoints)
	sonovision-sync push $(RUN) --tier $(TIER)

sync-pull:          ## s3://bucket/outputs/<run> -> outputs/<run>       (make sync-pull RUN=x TIER=artefacts)
	sonovision-sync pull $(RUN) --tier $(TIER)

sync-push-cache:    ## data/cache/reconstructions -> S3
	sonovision-sync push-cache

sync-pull-cache:    ## S3 -> data/cache/reconstructions
	sonovision-sync pull-cache

sync-list:          ## one level of run names in the bucket   (make sync-list PREFIX=<experiment> to look below it)
	sonovision-sync list $(PREFIX)

clean:
	rm -rf build dist .pytest_cache .mypy_cache .ruff_cache htmlcov coverage.xml
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
