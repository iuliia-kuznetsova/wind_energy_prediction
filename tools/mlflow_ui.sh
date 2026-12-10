#!/usr/bin/env bash
# Open the MLflow UI for one experiment. The path is quoted because it contains spaces.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: tools/mlflow_ui.sh <experiment_id> [port]" >&2
  exit 2
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EXP_ID="$1"
PORT="${2:-5000}"
DB="$ROOT/experiments/$EXP_ID/mlflow_artifacts/mlflow.db"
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
