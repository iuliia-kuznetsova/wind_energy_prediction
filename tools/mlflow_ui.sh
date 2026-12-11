#!/usr/bin/env bash
# Open the shared ladder MLflow store. Every exp_* run is under kelmarsh_wind.
# Usage: tools/mlflow_ui.sh [port]
# An experiment id from the old form is ignored. The path is quoted because it contains spaces.
set -euo pipefail
if [[ $# -gt 2 ]]; then
  echo "usage: tools/mlflow_ui.sh [port]" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PORT="5000"
if [[ $# -ge 1 && "$1" =~ ^[0-9]+$ ]]; then
  PORT="$1"
elif [[ $# -eq 2 && "$2" =~ ^[0-9]+$ ]]; then
  echo "experiment id '$1' is ignored; opening the shared kelmarsh_wind store" >&2
  PORT="$2"
elif [[ $# -eq 1 ]]; then
  echo "experiment id '$1' is ignored; opening the shared kelmarsh_wind store" >&2
fi
DB="$ROOT/experiments/mlflow/mlflow.db"
if [[ ! -f "$DB" ]]; then
  echo "no MLflow database at $DB" >&2
  exit 1
fi
PYTHON="$ROOT/.venv_wind_energy/Scripts/python.exe"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="$ROOT/.venv_wind_energy/bin/python"
fi
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python"
fi
exec "$PYTHON" -m mlflow ui --backend-store-uri "sqlite:///$DB" --port "$PORT"
