"""Residual calibration for the RMSE stage 1 available-power model.

Fits a small CatBoost residual model on training-period OOF residuals from the
existing stage 1 model, then writes calibrated available power:

    power_available_calibrated = clip(power_available_oof + residual, 0, TECH_MAX_KW)

The residual model is not a new power-curve model. It only corrects bias of the
existing RMSE stage 1 predictions, mainly in the 6–10 m/s cubic region.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_RESIDUAL,
    RANDOM_STATE,
    RESIDUAL_FEATURES,
    TECH_MAX_KW,
    require_columns,
    stage1_upper,
)
from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage1 import FEATURES_PATH, turbine_id
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import fit_regressor, model_matrix, predict_values
from src.wind_bins import season_expr, ws_bin_expr

log = logging.getLogger("calibrate_stage1")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CALIBRATOR_PATH = MODELS_DIR / "stage1_residual.joblib"
CALIBRATOR_CBM_PATH = MODELS_DIR / "stage1_residual.cbm"
POWER_AVAILABLE_PATH = PREP_DIR / "power_available.parquet"
UNCALIBRATED_PATH = PREP_DIR / "power_available_uncalibrated.parquet"
CALIBRATED_PATH = PREP_DIR / "power_available_calibrated.parquet"
REPORT_PATH = PREP_DIR / "stage1_residual_report.json"


def _with_residual_features(frame: pl.DataFrame, wind_col: str, month_col: str) -> pl.DataFrame:
    require_columns(frame.columns, [wind_col, "air_density", month_col, "turbine_id"], "residual features")
    return frame.with_columns(
        ws_bin_expr(pl.col(wind_col)).alias("ws_bin"),
        season_expr(pl.col(month_col)).alias("season"),
        pl.col(wind_col).alias("wind_speed") if wind_col != "wind_speed" else pl.col("wind_speed"),
        pl.col("turbine_id").cast(pl.Utf8),
    )


def apply_residual_calibration(frame: pl.DataFrame, payload: dict, upper: float | None = None) -> np.ndarray:
    """Add residual predictions to an existing available-power column named power_available."""
    require_columns(frame.columns, ["power_available"] + payload["features"], "residual apply")
    residual = np.asarray(
        payload["model"].predict(model_matrix(frame, payload["features"])),
        dtype=float,
    )
    calibrated = frame.get_column("power_available").to_numpy() + residual
    cap = TECH_MAX_KW if upper is None else upper
    if cap is not None:
        calibrated = np.clip(calibrated, 0.0, cap)
    else:
        calibrated = np.maximum(calibrated, 0.0)
    return calibrated


def apply_to_stage1_predictions(stage1_rows: pl.DataFrame, power_pred: np.ndarray) -> np.ndarray:
    """Calibrate stage 1 val/test predictions if a residual model is on disk."""
    if not CALIBRATOR_PATH.exists():
        return power_pred
    payload = joblib.load(CALIBRATOR_PATH)
    month_col = "month" if "month" in stage1_rows.columns else None
    if month_col is None:
        if "timestamp" not in stage1_rows.columns:
            raise RuntimeError("stage 1 predictions need month or timestamp to apply residual calibration")
        stage1_rows = stage1_rows.with_columns(pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"))
        month_col = "month"
    featured = _with_residual_features(
        stage1_rows.with_columns(
            pl.col("turbine_id").cast(pl.Utf8),
            pl.Series("power_available", power_pred),
        ),
        "wind_speed",
        month_col,
    )
    missing = [name for name in payload["features"] if name not in featured.columns]
    if missing:
        raise RuntimeError(f"Residual calibrator features missing from stage 1 rows: {missing}")
    return apply_residual_calibration(featured, payload, upper=stage1_upper())


def republish_calibrated() -> None:
    """Apply a saved residual model to uncalibrated available power. Do not refit."""
    if not CALIBRATOR_PATH.exists():
        return
    if not UNCALIBRATED_PATH.exists():
        raise FileNotFoundError(f"Missing {UNCALIBRATED_PATH}")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}")
    payload = joblib.load(CALIBRATOR_PATH)
    available = pl.read_parquet(UNCALIBRATED_PATH).with_columns(
        pl.col("power_available").clip(lower_bound=0.0, upper_bound=TECH_MAX_KW).alias("power_available"),
        pl.col("turbine").cast(pl.Utf8).alias("turbine_id"),
    )
    features = pl.read_parquet(FEATURES_PATH).select(
        "timestamp",
        "turbine",
        turbine_id(),
        pl.col("ws").alias("wind_speed"),
        "air_density",
        "month",
    )
    featured = _with_residual_features(features, "wind_speed", "month")
    published = available.select("timestamp", "turbine", "turbine_id", "power_available").join(
        featured.select("timestamp", *payload["features"]),
        on=["timestamp", "turbine_id"],
        how="left",
    )
    if published.get_column(payload["features"][0]).null_count():
        raise RuntimeError("Residual features are missing while re-applying the calibrator")
    calibrated = apply_residual_calibration(published, payload, upper=TECH_MAX_KW)
    out = published.select("timestamp", "turbine").with_columns(pl.Series("power_available", calibrated))
    out.write_parquet(POWER_AVAILABLE_PATH)
    out.write_parquet(CALIBRATED_PATH)
    log.info("re-applied residual calibrator to power_available.parquet")


def restore_uncalibrated() -> None:
    if not UNCALIBRATED_PATH.exists():
        raise FileNotFoundError(f"Missing {UNCALIBRATED_PATH}; cannot restore uncalibrated stage 1")
    shutil.copyfile(UNCALIBRATED_PATH, POWER_AVAILABLE_PATH)
    if CALIBRATOR_PATH.exists():
        CALIBRATOR_PATH.unlink()
    if CALIBRATOR_CBM_PATH.exists():
        CALIBRATOR_CBM_PATH.unlink()
    save_inference_config(stage1_calibrator=False)
    log.info("restored uncalibrated power_available.parquet")


def run() -> int:
    setup_logging("calibrate_stage1")
    train_path = PREP_DIR / "stage1_train.parquet"
    val_path = PREP_DIR / "stage1_val.parquet"
    if not POWER_AVAILABLE_PATH.exists():
        raise FileNotFoundError(f"Missing {POWER_AVAILABLE_PATH}. Run stage 1 modelling first.")
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Stage 1 train/val splits are missing.")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}")

    if not UNCALIBRATED_PATH.exists():
        shutil.copyfile(POWER_AVAILABLE_PATH, UNCALIBRATED_PATH)
        log.info("backed up uncalibrated available power to %s", UNCALIBRATED_PATH.name)

    available = pl.read_parquet(UNCALIBRATED_PATH)
    require_columns(available.columns, ["timestamp", "turbine", "power_available"], "power_available")
    available = available.with_columns(
        pl.col("power_available").clip(lower_bound=0.0, upper_bound=TECH_MAX_KW).alias("power_available"),
        pl.col("turbine").cast(pl.Utf8).alias("turbine_id"),
    )

    train = pl.read_parquet(train_path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    val = pl.read_parquet(val_path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    require_columns(train.columns, ["timestamp", "turbine_id", "power_actual", "wind_speed", "air_density"], "stage1_train")
    require_columns(val.columns, ["timestamp", "turbine_id", "power_actual", "wind_speed", "air_density"], "stage1_val")

    train = train.with_columns(pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"))
    val = val.with_columns(pl.col("timestamp").dt.month().cast(pl.Int8).alias("month"))
    train = train.join(available.select("timestamp", "turbine_id", "power_available"), on=["timestamp", "turbine_id"], how="left")
    val = val.join(available.select("timestamp", "turbine_id", "power_available"), on=["timestamp", "turbine_id"], how="left")
    if train.get_column("power_available").null_count():
        raise RuntimeError("OOF available power is missing on some stage 1 training rows")
    if val.get_column("power_available").null_count():
        raise RuntimeError("Available power is missing on some stage 1 validation rows")

    train = _with_residual_features(train, "wind_speed", "month").with_columns(
        (pl.col("power_actual") - pl.col("power_available")).alias("stage1_residual")
    )
    val = _with_residual_features(val, "wind_speed", "month").with_columns(
        (pl.col("power_actual") - pl.col("power_available")).alias("stage1_residual")
    )
    require_columns(train.columns, RESIDUAL_FEATURES + ["stage1_residual"], "residual train")

    log.info("fitting residual calibrator on %s unconstrained train rows", f"{train.height:,}")
    model = fit_regressor(
        train,
        RESIDUAL_FEATURES,
        "stage1_residual",
        monotone=None,
        eval_frame=val,
        params=CATBOOST_PARAMS_RESIDUAL,
    )
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "features": RESIDUAL_FEATURES,
        "target": "stage1_residual",
        "random_state": RANDOM_STATE,
        "algorithm": "catboost.CatBoostRegressor",
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "note": "Residual correction for the existing RMSE stage 1 model. No monotone constraint.",
    }
    joblib.dump(payload, CALIBRATOR_PATH)
    model.save_model(str(CALIBRATOR_CBM_PATH))

    features = pl.read_parquet(FEATURES_PATH).select(
        "timestamp",
        "turbine",
        turbine_id(),
        pl.col("ws").alias("wind_speed"),
        "air_density",
        "month",
    )
    featured = _with_residual_features(features, "wind_speed", "month")
    published = available.select("timestamp", "turbine", "turbine_id", "power_available").join(
        featured.select("timestamp", *RESIDUAL_FEATURES),
        on=["timestamp", "turbine_id"],
        how="left",
    )
    if published.get_column("ws_bin").null_count():
        raise RuntimeError("Residual features are missing on some power_available rows")

    calibrated = apply_residual_calibration(published, payload, upper=TECH_MAX_KW)
    out = published.select("timestamp", "turbine").with_columns(pl.Series("power_available", calibrated))
    out.write_parquet(POWER_AVAILABLE_PATH)
    out.write_parquet(CALIBRATED_PATH)

    train_cal = np.clip(
        train.get_column("power_available").to_numpy()
        + np.asarray(model.predict(model_matrix(train, RESIDUAL_FEATURES)), dtype=float),
        0.0,
        TECH_MAX_KW,
    )
    val_cal = np.clip(
        val.get_column("power_available").to_numpy()
        + np.asarray(model.predict(model_matrix(val, RESIDUAL_FEATURES)), dtype=float),
        0.0,
        TECH_MAX_KW,
    )

    def _bias(actual: np.ndarray, pred: np.ndarray) -> dict:
        err = pred - actual
        return {
            "rows": int(actual.size),
            "mae": round(float(np.mean(np.abs(err))), 4),
            "bias": round(float(np.mean(err)), 4),
            "pred_min": round(float(np.min(pred)), 2),
            "pred_max": round(float(np.max(pred)), 2),
        }

    report = {
        "features": RESIDUAL_FEATURES,
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "train_oof_before": _bias(train.get_column("power_actual").to_numpy(), train.get_column("power_available").to_numpy()),
        "train_oof_after": _bias(train.get_column("power_actual").to_numpy(), train_cal),
        "val_before": _bias(val.get_column("power_actual").to_numpy(), val.get_column("power_available").to_numpy()),
        "val_after": _bias(val.get_column("power_actual").to_numpy(), val_cal),
        "published_calibrated": {
            "min": round(float(np.min(calibrated)), 2),
            "max": round(float(np.max(calibrated)), 2),
            "mean": round(float(np.mean(calibrated)), 2),
            "std": round(float(np.std(calibrated)), 2),
        },
        "model": str(CALIBRATOR_PATH.relative_to(ROOT)).replace("\\", "/"),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_inference_config(stage1_calibrator=True)
    log.info(
        "calibrated available power min=%.1f max=%.1f mean=%.1f",
        report["published_calibrated"]["min"],
        report["published_calibrated"]["max"],
        report["published_calibrated"]["mean"],
    )
    log.info("wrote %s", POWER_AVAILABLE_PATH.name)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
