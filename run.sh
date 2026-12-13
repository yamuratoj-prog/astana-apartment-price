#!/usr/bin/env bash
# Same as run.ps1 for macOS / Linux:  ./run.sh   (use ./run.sh --retrain to retrain)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src"
PORT="${PORT:-8000}"

[ -x .venv/bin/python ] || python3 -m venv .venv
if [ ! -f .venv/.deps-installed ] || [ requirements.txt -nt .venv/.deps-installed ]; then
  .venv/bin/python -m pip install --disable-pip-version-check -r requirements.txt
  touch .venv/.deps-installed
fi
CSV=data/sample/apartments_synthetic.csv
[ -f "$CSV" ] || .venv/bin/python scripts/generate_synthetic_data.py
if [ "${1:-}" = "--retrain" ] || [ ! -f models/model.joblib ]; then
  .venv/bin/python -m astana_price.train --data "$CSV"
fi
echo "Open http://localhost:$PORT  (Ctrl+C to stop)"
exec .venv/bin/python -m uvicorn astana_price.api.main:app --host 127.0.0.1 --port "$PORT"
