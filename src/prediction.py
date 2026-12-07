"""

Apply the two saved models.

Stage 1 predicts available power on the stage 1 validation and test rows.
Stage 2 predicts the availability correction on the stage 2 validation and test rows.
Delivered power is the product of available power and the predicted correction,
then clipped to ``[0, TECH_MAX_KW]``. The correction is not clipped at 1 before
the multiply.

"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate_stage1 import apply_to_stage1_predictions
from src.config import SETTINGS, TECH_MAX_KW, require_columns, stage1_upper
from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage1 import turbine_id
from src.features_engineering_stage2 import FEATURES_STAGE2_PATH
from src.inference_config import load_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import MODEL_PATH as STAGE1_MODEL_PATH
from src.modelling_stage1 import predict_values
from src.modelling_stage2 import MODEL_PATH as STAGE2_MODEL_PATH

log = logging.getLogger("prediction")

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return joblib.load(path)


def _stage2_correction(stage2_rows: pl.DataFrame, stage2: dict, inference: dict) -> np.ndarray:
    if inference.get("gated_correction") or SETTINGS.gated_correction:
        from src.gated_stage2 import predict_gated

        return predict_gated(stage2_rows)
    require_columns(
        stage2_rows.columns,
        stage2["features"] + ["availability_factor", "availability_correction"],
        "stage2 correction",
    )
    factor_pred = predict_values(stage2["model"], stage2_rows, stage2["features"], upper=None)
    return np.clip(factor_pred, 0.0, SETTINGS.ratio_max)


def run() -> int:
    setup_logging("prediction")
    stage1 = _load(STAGE1_MODEL_PATH)
    stage2 = _load(STAGE2_MODEL_PATH)
    inference = load_inference_config()
    if not FEATURES_STAGE2_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_STAGE2_PATH}")
    truth = pl.read_parquet(FEATURES_STAGE2_PATH)
    require_columns(
        truth.columns,
        ["timestamp", "turbine", "power_actual", "power_available"],
        "features_stage2",
    )
    truth = truth.select(
        "timestamp",
        turbine_id(),
        "power_actual",
        "power_available",
    )
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cap = stage1_upper()
    for split in ("val", "test"):
        stage1_rows = pl.read_parquet(PREP_DIR / f"stage1_{split}.parquet")
        require_columns(stage1_rows.columns, stage1["features"] + ["power_actual"], f"stage1_{split}")
        power_pred = predict_values(stage1["model"], stage1_rows, stage1["features"], upper=cap)
        if inference.get("stage1_calibrator") and SETTINGS.use_stage1_calibrator:
            power_pred = apply_to_stage1_predictions(stage1_rows, power_pred)
        stage1_out = stage1_rows.select("timestamp", "turbine_id", "power_actual", "wind_speed").with_columns(
            pl.Series("power_pred", power_pred)
        )
        stage1_path = RESULTS_DIR / f"stage1_{split}_predictions.parquet"
        stage1_out.write_parquet(stage1_path)
        log.info("wrote %s  %s rows  stage1_cap=%s", stage1_path.name, f"{stage1_out.height:,}", cap)

        stage2_rows = pl.read_parquet(PREP_DIR / f"stage2_{split}.parquet").with_columns(
            pl.col("turbine_id").cast(pl.Utf8)
        )
        factor_pred = _stage2_correction(stage2_rows, stage2, inference)
        forecast = (
            stage2_rows.select("timestamp", "turbine_id", "availability_factor", "availability_correction")
            .with_columns(
                pl.Series("availability_correction_pred", factor_pred),
                pl.Series("availability_factor_pred", np.clip(factor_pred, 0.0, 1.0)),
            )
            .join(
                truth.with_columns(pl.col("turbine_id").cast(pl.Utf8)),
                on=["timestamp", "turbine_id"],
                how="left",
            )
            .with_columns(
                (pl.col("power_available") * pl.col("availability_correction_pred"))
                .clip(lower_bound=0.0, upper_bound=TECH_MAX_KW)
                .alias("power_pred")
            )
        )
        forecast_path = RESULTS_DIR / f"forecast_{split}.parquet"
        forecast.write_parquet(forecast_path)
        log.info("wrote %s  %s rows  ratio_max=%s", forecast_path.name, f"{forecast.height:,}", SETTINGS.ratio_max)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
