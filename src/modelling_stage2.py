"""

Train the stage 2 availability-factor model.

The target was built from out-of-fold stage 1 predictions on the training period.
Rows with a null factor are left out of the fit. The model is written to
``models/stage2_model.joblib``.

"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage2 import STAGE2_MODEL_FEATURES
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_regressor, stage_run
from src.modelling_stage1 import fit_regressor

log = logging.getLogger("modelling_stage2")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "stage2_model.joblib"
TARGET = "availability_factor"


def run() -> int:
    setup_logging("modelling_stage2")
    train_path = PREP_DIR / "stage2_train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run src/data_splitting_stage2.py first.")
    train = pl.read_parquet(train_path)
    labelled = train.filter(pl.col(TARGET).is_not_null())
    if labelled.height == 0:
        log.error("Stage 2 training file has no availability factor")
        return 1
    log.info("fitting stage 2 model on %s labelled rows", f"{labelled.height:,}")
    model = fit_regressor(labelled, STAGE2_MODEL_FEATURES, TARGET)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": STAGE2_MODEL_FEATURES, "target": TARGET}, MODEL_PATH)
    report = {
        "algorithm": "lightgbm.LGBMRegressor",
        "n_estimators": 120,
        "training_rows": train.height,
        "labelled_rows": labelled.height,
        "model_features": STAGE2_MODEL_FEATURES,
        "model": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path = PREP_DIR / "model_report_stage2.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with stage_run("stage2"):
        log_regressor(
            model,
            {
                "training_rows": train.height,
                "labelled_rows": labelled.height,
                "n_features": len(STAGE2_MODEL_FEATURES),
            },
            report_path,
        )
    log.info("wrote %s", MODEL_PATH.name)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
