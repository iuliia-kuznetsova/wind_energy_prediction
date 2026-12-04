"""

Train the stage 1 available-power model and impute it onto every interval.

The model is a LightGBM regressor. It is fit on normal, unconstrained training rows.
Training-period predictions are out of fold by calendar year, so a row's available power
comes from a model that did not train on that year. Validation and test predictions,
and any training-period year that is not in the training file, use the model fit on
the full stage 1 training set.

The imputed column is written to ``data/prep/power_available.parquet``.
The full-training model is written to ``models/stage1_model.joblib``.

"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import PREP_DIR, TRAIN_END
from src.features_engineering_stage1 import (
    FEATURES_PATH,
    STAGE1_MODEL_FEATURES,
    stage1_model_frame,
)
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_regressor, stage_run

log = logging.getLogger("modelling_stage1")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "stage1_model.joblib"
PREDICTIONS_PATH = PREP_DIR / "power_available.parquet"
TARGET = "power_actual"
TURBINE_LEVELS = ["1", "2", "3", "4", "5", "6"]


def model_matrix(df: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    pdf = df.select(features).to_pandas()
    if "turbine_id" in pdf.columns:
        pdf["turbine_id"] = pd.Categorical(pdf["turbine_id"].astype(str), categories=TURBINE_LEVELS)
    if "state_label_lag1" in pdf.columns:
        pdf["state_label_lag1"] = pd.Categorical(
            pdf["state_label_lag1"].astype("string"),
            categories=["normal", "stopped", "derated", "curtailed"],
        )
    return pdf


def fit_regressor(frame: pl.DataFrame, features: list[str], target: str) -> lgb.LGBMRegressor:
    trainable = frame.filter(pl.col(target).is_not_null())
    pdf = model_matrix(trainable, features)
    model = lgb.LGBMRegressor(
        n_estimators=120,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=50,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    categorical = [name for name in ("turbine_id", "state_label_lag1") if name in features]
    model.fit(pdf, trainable.get_column(target).to_numpy(), categorical_feature=categorical or "auto")
    return model


def predict_values(model: lgb.LGBMRegressor, frame: pl.DataFrame, features: list[str], upper: float | None) -> np.ndarray:
    predicted = np.maximum(model.predict(model_matrix(frame, features)), 0.0)
    if upper is not None:
        predicted = np.minimum(predicted, upper)
    return predicted


def _with_prediction(frame: pl.DataFrame, values: np.ndarray) -> pl.DataFrame:
    return frame.select("timestamp", "turbine").with_columns(pl.Series("power_available", values))


def run() -> int:
    setup_logging("modelling_stage1")
    train_path = PREP_DIR / "stage1_train.parquet"
    if not train_path.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError("Stage 1 training file or features.parquet is missing.")
    train = pl.read_parquet(train_path).with_columns(pl.col("timestamp").dt.year().alias("_year"))
    years = [int(year) for year in train.get_column("_year").unique().sort().to_list()]
    if not years:
        log.error("Stage 1 training file has no rows")
        return 1
    fold_models: dict[int, lgb.LGBMRegressor] = {}
    for year in years:
        held_in = train.filter(pl.col("_year") != year)
        if held_in.height == 0:
            continue
        log.info("fitting stage 1 fold, holding out %s (%s rows)", year, f"{held_in.height:,}")
        fold_models[year] = fit_regressor(held_in, STAGE1_MODEL_FEATURES, TARGET)
    log.info("fitting stage 1 model on the full training file (%s rows)", f"{train.height:,}")
    final_model = fit_regressor(train, STAGE1_MODEL_FEATURES, TARGET)

    full = stage1_model_frame(pl.read_parquet(FEATURES_PATH).sort(["turbine", "timestamp"]))
    pieces: list[pl.DataFrame] = []
    covered = list(fold_models)
    for year, model in fold_models.items():
        part = full.filter((pl.col("timestamp") < pl.lit(TRAIN_END)) & (pl.col("timestamp").dt.year() == year))
        if part.height == 0:
            continue
        pieces.append(_with_prediction(part, predict_values(model, part, STAGE1_MODEL_FEATURES, upper=None)))
    rest = full.filter(
        (pl.col("timestamp") >= pl.lit(TRAIN_END))
        | ((pl.col("timestamp") < pl.lit(TRAIN_END)) & ~pl.col("timestamp").dt.year().is_in(covered))
    )
    if rest.height:
        pieces.append(_with_prediction(rest, predict_values(final_model, rest, STAGE1_MODEL_FEATURES, upper=None)))
    predicted = pl.concat(pieces, how="vertical")
    duplicated = int(predicted.select(["turbine", "timestamp"]).is_duplicated().sum())
    if predicted.height != full.height or duplicated:
        raise RuntimeError("Stage 1 predictions do not cover each interval once")
    predicted = predicted.sort(["turbine", "timestamp"])
    predicted.write_parquet(PREDICTIONS_PATH)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final_model, "features": STAGE1_MODEL_FEATURES, "target": TARGET}, MODEL_PATH)
    report = {
        "algorithm": "lightgbm.LGBMRegressor",
        "n_estimators": 120,
        "training_rows": train.height,
        "out_of_fold_years": covered,
        "model_features": STAGE1_MODEL_FEATURES,
        "excluded_from_model": ["rotor_speed", "pitch_angle", "nacelle_direction_sin", "nacelle_direction_cos", "yaw_error"],
        "predictions": str(PREDICTIONS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    report_path = PREP_DIR / "model_report_stage1.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with stage_run("stage1"):
        log_regressor(
            final_model,
            {
                "training_rows": train.height,
                "prediction_rows": predicted.height,
                "out_of_fold_years": covered,
                "n_features": len(STAGE1_MODEL_FEATURES),
            },
            report_path,
        )
    log.info("wrote %s  %s rows", PREDICTIONS_PATH.name, f"{predicted.height:,}")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
