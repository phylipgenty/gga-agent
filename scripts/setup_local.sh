#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KAGGLE_DATA_DIR="${1:-${REPO_ROOT}/kaggle_data}"

echo "[setup] Installing core & dev dependencies..."
python -m pip install --upgrade pip
python -m pip install playwright==1.60.0 pillow numpy pyyaml pytest opencv-python-headless
python -m pip install -e "${REPO_ROOT}" --no-deps

echo "[setup] Installing Chromium for Playwright..."
python -m playwright install chromium

if [ -d "${KAGGLE_DATA_DIR}" ] && [ "${KAGGLE_DATA_DIR}" != "${REPO_ROOT}/kaggle_data" ]; then
  echo "[setup] Linking ${KAGGLE_DATA_DIR} -> ${REPO_ROOT}/kaggle_data"
  ln -sfn "${KAGGLE_DATA_DIR}" "${REPO_ROOT}/kaggle_data"
fi

if [ ! -f "${REPO_ROOT}/kaggle_data/gga/protocol.py" ]; then
  echo "[warn] ${REPO_ROOT}/kaggle_data/gga/protocol.py not found."
  echo "       Extract the Kaggle competition dataset into ./kaggle_data/ before running games."
else
  echo "[setup] Verified Kaggle harness at ${REPO_ROOT}/kaggle_data"
  echo "[setup] Try the smoke test:"
  echo "  PYTHONPATH=./kaggle_data GGA_HEADLESS=1 python -m gga.game --game off_line --agent src/gga_team/agent.py --minutes 1"
fi
