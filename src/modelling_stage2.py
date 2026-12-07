"""

Train the stage 2 availability-correction model.

The target ``availability_correction`` was built from out-of-fold stage 1
predictions on the training period and is clipped to ``[0, ratio_max]``.
Values above 1 correct stage 1 under-prediction; they are not physical
availability above 100%. ``availability_factor`` ([0, 1]) is reporting only.
Rows with a null correction are left out of the fit. The model is written to
``models/stage2_model.joblib`` and ``models/stage2_model.cbm``.

"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import joblib
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_STAGE2,
    RANDOM_STATE,
    SETTINGS,
    active_neso_features,
    require_columns,
    validate_neso_features,
)
from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage2 import stage2_model_features
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_regressor, stage_run
from src.modelling_stage1 import categorical_features, fit_regressor

log = logging.getLogger("modelling_stage2")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "stage2_model.joblib"
CBM_PATH = MODELS_DIR / "stage2_model.cbm"
TARGET = "availability_correction"


def run() -> int:
    setup_logging("modelling_stage2")
    train_path = PREP_DIR / "stage2_train.parquet"
    val_path = PREP_DIR / "stage2_val.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run src/data_splitting_stage2.py first.")
    if not val_path.exists():
        raise FileNotFoundError("Stage 2 validation file is missing; CatBoost early stopping needs it.")
    train = pl.read_parquet(train_path)
    val = pl.read_parquet(val_path)
    features = stage2_model_features()
    neso = active_neso_features()
    require_columns(train.columns, features + [TARGET], "stage2_train")
    require_columns(val.columns, features + [TARGET], "stage2_val")
    validate_neso_features(train.columns, "stage2_train")
    validate_neso_features(features, "stage 2 model feature list")
    labelled = train.filter(pl.col(TARGET).is_not_null())
    if labelled.height == 0:
        log.error("Stage 2 training file has no availability_correction")
        return 1
    log.info("stage 2 model features (%s): %s", len(features), features)
    log.info("stage 2 NESO demand features (%s): %s", len(neso), neso)
    log.info(
        "stage 2 target: %s  ratio_max=%s  (values > 1 correct stage 1 under-prediction)",
        TARGET,
        SETTINGS.ratio_max,
    )
    log.info(
        "stage 2 CatBoost loss=%s depth=%s",
        CATBOOST_PARAMS_STAGE2["loss_function"],
        CATBOOST_PARAMS_STAGE2["depth"],
    )
    log.info("fitting stage 2 model on %s labelled rows", f"{labelled.height:,}")
    started = time.perf_counter()
    model = fit_regressor(
        labelled,
        features,
        TARGET,
        monotone=None,
        eval_frame=val,
        params=CATBOOST_PARAMS_STAGE2,
    )
    elapsed = time.perf_counter() - started
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": features,
            "target": TARGET,
            "random_state": RANDOM_STATE,
            "algorithm": "catboost.CatBoostRegressor",
            "best_iteration": model.get_best_iteration(),
            "tree_count": model.tree_count_,
            "neso_features": neso,
        },
        MODEL_PATH,
    )
    model.save_model(str(CBM_PATH))
    report = {
        "algorithm": "catboost.CatBoostRegressor",
        "params": {key: CATBOOST_PARAMS_STAGE2[key] for key in CATBOOST_PARAMS_STAGE2 if key != "verbose"},
        "random_state": RANDOM_STATE,
        "training_rows": train.height,
        "labelled_rows": labelled.height,
        "validation_rows": val.height,
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "fit_seconds": round(elapsed, 1),
        "target": TARGET,
        "ratio_max": SETTINGS.ratio_max,
        "model_features": features,
        "neso_demand_features": neso,
        "cat_features": categorical_features(features),
        "note": (
            "availability_correction values above 1 correct stage 1 under-prediction; "
            "they are not physical availability above 100%."
        ),
        "model": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model_cbm": str(CBM_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path = PREP_DIR / "model_report_stage2.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with stage_run("stage2"):
        log_regressor(
            model,
            {
                "training_rows": train.height,
                "labelled_rows": labelled.height,
                "n_features": len(features),
                "n_neso_features": len(neso),
                "ratio_max": SETTINGS.ratio_max,
                "target": TARGET,
                "best_iteration": model.get_best_iteration(),
                "tree_count": model.tree_count_,
                "fit_seconds": round(elapsed, 1),
            },
            report_path,
        )
    log.info("wrote %s", MODEL_PATH.name)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
