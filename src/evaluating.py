"""

Score the validation and test predictions.

Stage 1 is scored on available power versus actual power on normal rows.
Stage 2 is scored on the availability factor.
The product of the two predictions is scored against actual power on every stage 2 row
that has a measured power.

"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.logging_setup import setup_logging
from src.mlflow_tracking import log_evaluation

log = logging.getLogger("evaluating")

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    return {
        "rows": int(actual.size),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error**2))), 4),
        "bias": round(float(np.mean(error)), 4),
    }


def _pair(frame: pl.DataFrame, actual: str, predicted: str) -> dict | None:
    clean = frame.filter(pl.col(actual).is_not_null() & pl.col(predicted).is_not_null())
    if clean.height == 0:
        return None
    return regression_metrics(clean.get_column(actual).to_numpy(), clean.get_column(predicted).to_numpy())


def run() -> int:
    setup_logging("evaluating")
    report: dict = {}
    for split in ("val", "test"):
        stage1_path = RESULTS_DIR / f"stage1_{split}_predictions.parquet"
        forecast_path = RESULTS_DIR / f"forecast_{split}.parquet"
        if not stage1_path.exists() or not forecast_path.exists():
            raise FileNotFoundError(f"Missing predictions for {split}. Run src/prediction.py first.")
        stage1 = pl.read_parquet(stage1_path)
        forecast = pl.read_parquet(forecast_path)
        report[split] = {
            "stage1_power": _pair(stage1, "power_actual", "power_pred"),
            "stage2_availability_factor": _pair(forecast, "availability_factor", "availability_factor_pred"),
            "delivered_power": _pair(forecast, "power_actual", "power_pred"),
        }
        log.info("%s %s", split, report[split])
    path = RESULTS_DIR / "evaluation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log_evaluation(report, path)
    log.info("wrote %s", path.name)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
