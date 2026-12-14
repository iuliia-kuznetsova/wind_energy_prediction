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
import shutil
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
    STAGE2_BACKEND,
    lightgbm_params,
    require_columns,
)
from src.data_preprocessing import PREP_DIR
from src.features_engineering_s2 import stage2_model_features
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_regressor, stage_run
from src.modelling_s1 import _model_fit_info, categorical_features, fit_regressor

log = logging.getLogger("modelling_stage2")

from src.paths import ROOT, MODELS_DIR, REPO_ROOT
MODEL_PATH = MODELS_DIR / "stage2_model.joblib"
CBM_PATH = MODELS_DIR / "stage2_model.cbm"
TARGET = "availability_correction"


def _copy_parent_stage2_tables() -> None:
    from src.config import PARENT, STAGE2_TABLES_FROM_PARENT
    from src.utils import _check_read

    if not STAGE2_TABLES_FROM_PARENT:
        return
    if not PARENT:
        raise RuntimeError("STAGE2_TABLES_FROM_PARENT requires a parent. Stage 2 was not trained.")
    parent_prepared = REPO_ROOT / "experiments" / PARENT / "results" / "prepared"
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("stage2_train.parquet", "stage2_val.parquet", "stage2_test.parquet"):
        source = parent_prepared / name
        _check_read(source)
        shutil.copyfile(source, PREP_DIR / name)
        log.info("copied %s from %s", name, PARENT)


def run() -> int:
    setup_logging("modelling_stage2")
    _copy_parent_stage2_tables()
    if SETTINGS.gated_correction:
        from src.gated_stage2 import run as run_gated

        return run_gated()
    train_path = PREP_DIR / "stage2_train.parquet"
    val_path = PREP_DIR / "stage2_val.parquet"
    if not train_path.exists():
        raise FileNotFoundError(f"Missing {train_path}. Run src/data_splitting_stage2.py first.")
    if not val_path.exists():
        raise FileNotFoundError("Stage 2 validation file is missing; CatBoost early stopping needs it.")
    train = pl.read_parquet(train_path)
    val = pl.read_parquet(val_path)
    features = stage2_model_features()
    require_columns(train.columns, features + [TARGET], "stage2_train")
    require_columns(val.columns, features + [TARGET], "stage2_val")
    labelled = train.filter(pl.col(TARGET).is_not_null())
    if labelled.height == 0:
        log.error("Stage 2 training file has no availability_correction")
        return 1
    log.info("stage 2 model features (%s): %s", len(features), features)
    log.info(
        "stage 2 target: %s  ratio_max=%s  (values > 1 correct stage 1 under-prediction)",
        TARGET,
        SETTINGS.ratio_max,
    )
    log.info("stage 2 backend=%s", STAGE2_BACKEND)
    log.info("fitting stage 2 model on %s labelled rows", f"{labelled.height:,}")
    started = time.perf_counter()
    stage2_params = None if STAGE2_BACKEND == "lightgbm" else CATBOOST_PARAMS_STAGE2
    model = fit_regressor(
        labelled,
        features,
        TARGET,
        monotone=None,
        eval_frame=val,
        params=stage2_params,
        backend=STAGE2_BACKEND,
    )
    elapsed = time.perf_counter() - started
    info = _model_fit_info(model)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": features,
            "target": TARGET,
            "random_state": RANDOM_STATE,
            "backend": STAGE2_BACKEND,
            **info,
        },
        MODEL_PATH,
    )
    if hasattr(model, "save_model"):
        model.save_model(str(CBM_PATH))
    if STAGE2_BACKEND == "lightgbm":
        report_params = dict(lightgbm_params())
    else:
        report_params = {key: CATBOOST_PARAMS_STAGE2[key] for key in CATBOOST_PARAMS_STAGE2 if key != "verbose"}
    report = {
        "algorithm": info["algorithm"],
        "backend": STAGE2_BACKEND,
        "params": report_params,
        "random_state": RANDOM_STATE,
        "training_rows": train.height,
        "labelled_rows": labelled.height,
        "validation_rows": val.height,
        "best_iteration": info["best_iteration"],
        "tree_count": info["tree_count"],
        "fit_seconds": round(elapsed, 1),
        "target": TARGET,
        "ratio_max": SETTINGS.ratio_max,
        "model_features": features,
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
                "ratio_max": SETTINGS.ratio_max,
                "target": TARGET,
                "best_iteration": info["best_iteration"],
                "tree_count": info["tree_count"],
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
