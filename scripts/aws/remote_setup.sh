#!/usr/bin/env bash
# Runs ON the instance (via instance.sh bootstrap). Idempotent: safe to re-run after git pull.
set -euo pipefail
BUCKET=${BUCKET:?}
REPO=${REPO:-git@github.com:EdwinChacko75/sonovision.git}
BRANCH=${BRANCH:-main}   # feature branches run here too: BRANCH=feat/x scripts/aws/instance.sh bootstrap
cd ~
if [ ! -d sonovision ]; then
  ssh-keyscan github.com >> ~/.ssh/known_hosts 2>/dev/null
  git clone "$REPO" sonovision
fi
cd sonovision && git fetch --all --prune && git checkout "$BRANCH" && git pull --ff-only
# The Deep Learning AMI ships Python 3.10; the project needs >=3.11 (deadsnakes PPA, Ubuntu 22.04).
if ! command -v python3.12 >/dev/null; then
  sudo add-apt-repository -y ppa:deadsnakes/ppa >/dev/null
  sudo apt-get install -y -q python3.12 python3.12-venv python3.12-dev >/dev/null
fi
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null; then
  rm -rf .venv && python3.12 -m venv .venv
fi
.venv/bin/pip install -q --upgrade pip
# Pin the CUDA 12.6 wheels verified locally; the default PyPI cu13x build fails in cuDNN on this AMI.
.venv/bin/pip install -q torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -q -e ".[all]"
mkdir -p ../data/raw ../data/cache outputs
aws s3 sync "s3://$BUCKET/data/raw" ../data/raw
# Preprocessed NPZ volumes (minutes per kidney to rebuild; the loader validates them against the raw files).
aws s3 sync "s3://$BUCKET/data/cache" ../data/cache
if [ -f ../data/raw/trusted/TRUSTED_dataset_for_nsd.zip ] && [ ! -d ../data/raw/trusted/extracted ]; then
  mkdir -p ../data/raw/trusted/extracted && unzip -q ../data/raw/trusted/TRUSTED_dataset_for_nsd.zip -d ../data/raw/trusted/extracted
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "bootstrap done. push a finished run with: sonovision-sync push outputs/<run> --tier checkpoints"
