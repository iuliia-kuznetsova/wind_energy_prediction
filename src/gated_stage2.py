"""Gated normal/abnormal availability-correction models.

The normal quantile model is trained on rows that are not stopped or derated at
the target time. The abnormal RMSE model is trained only on those rows. At
inference the two predictions are blended with the outage-classifier probability.
The blending rule is chosen on validation 2023, never on test.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_ABNORMAL_STAGE2,
    CATBOOST_PARAMS_STAGE2,
    RANDOM_STATE,
    SETTINGS,
    TECH_MAX_KW,
    require_columns,
)
from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage1 import FEATURES_PATH, turbine_id
from src.features_engineering_stage2 import stage2_model_features
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import categorical_features, fit_regressor, predict_values
from src.modelling_stage2 import CBM_PATH, MODEL_PATH, TARGET
from src.outage_classifier import CLF_PATH, PROB_COL, predict_proba

log = logging.getLogger("gated_stage2")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
NORMAL_PATH = MODELS_DIR / "stage2_normal.joblib"
NORMAL_CBM_PATH = MODELS_DIR / "stage2_normal.cbm"
ABNORMAL_PATH = MODELS_DIR / "stage2_abnormal.joblib"
ABNORMAL_CBM_PATH = MODELS_DIR / "stage2_abnormal.cbm"
REPORT_PATH = PREP_DIR / "gated_stage2_report.json"


def _state_flags() -> pl.DataFrame:
    states = pl.read_parquet(FEATURES_PATH).select("timestamp", turbine_id(), "state")
    return states.with_columns(
        pl.col("turbine_id").cast(pl.Utf8),
        pl.col("state").is_in(["stopped", "derated"]).alias("is_abnormal"),
    )


def _load_split(name: str, features: list[str]) -> pl.DataFrame:
    path = PREP_DIR / f"stage2_{name}.parquet"
    frame = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    flags = _state_flags()
    frame = frame.join(flags, on=["timestamp", "turbine_id"], how="left")
    require_columns(frame.columns, features + [TARGET, "is_abnormal"], f"gated stage2_{name}")
    return frame


def _save(path: Path, cbm_path: Path, model, features: list[str], extra: dict) -> None:
    joblib.dump(
        {
            "model": model,
            "features": features,
            "target": TARGET,
            "random_state": RANDOM_STATE,
            "algorithm": "catboost.CatBoostRegressor",
            "best_iteration": model.get_best_iteration(),
            "tree_count": model.tree_count_,
            **extra,
        },
        path,
    )
    model.save_model(str(cbm_path))


def blend_corrections(
    p_abnormal: np.ndarray,
    correction_normal: np.ndarray,
    correction_abnormal: np.ndarray,
    mode: str,
    threshold: float,
    ratio_max: float,
) -> np.ndarray:
    if mode == "hard":
        use_abnormal = p_abnormal >= threshold
        correction = np.where(use_abnormal, correction_abnormal, correction_normal)
    else:
        correction = (1.0 - p_abnormal) * correction_normal + p_abnormal * correction_abnormal
    return np.clip(correction, 0.0, ratio_max)


def predict_gated(frame: pl.DataFrame) -> np.ndarray:
    normal = joblib.load(NORMAL_PATH)
    abnormal = joblib.load(ABNORMAL_PATH)
    features = normal["features"]
    require_columns(frame.columns, features, "gated inference")
    p_abnormal = predict_proba(frame)
    correction_normal = predict_values(normal["model"], frame, features, upper=None)
    correction_abnormal = predict_values(abnormal["model"], frame, features, upper=None)
    cfg = {
        "blend": SETTINGS.blend_mode,
        "threshold": SETTINGS.blend_threshold,
    }
    return blend_corrections(
        p_abnormal,
        correction_normal,
        correction_abnormal,
        cfg["blend"],
        float(cfg["threshold"]),
        SETTINGS.ratio_max,
    )


def _val_delivered_mae(val: pl.DataFrame, correction: np.ndarray) -> float:
    require_columns(val.columns, ["power_available", "power_actual"], "gated val MAE")
    pred = np.clip(
        val.get_column("power_available").to_numpy() * correction,
        0.0,
        TECH_MAX_KW,
    )
    actual = val.get_column("power_actual").to_numpy()
    mask = np.isfinite(actual) & np.isfinite(pred)
    return float(np.mean(np.abs(pred[mask] - actual[mask])))


def run() -> int:
    setup_logging("gated_stage2")
    if not CLF_PATH.exists():
        raise FileNotFoundError("Outage classifier is missing. Run Part 2 before Part 3.")
    features = stage2_model_features()
    if PROB_COL not in features:
        SETTINGS.stage2_extra_features = list(SETTINGS.stage2_extra_features) + [PROB_COL]
        features = stage2_model_features()
    train = _load_split("train", features)
    val = _load_split("val", features)
    labelled = train.filter(pl.col(TARGET).is_not_null())
    normal_rows = labelled.filter(~pl.col("is_abnormal").fill_null(False))
    abnormal_rows = labelled.filter(pl.col("is_abnormal").fill_null(False))
    if normal_rows.height == 0 or abnormal_rows.height == 0:
        raise RuntimeError(
            f"Gated stage 2 needs both normal and abnormal rows; got {normal_rows.height} / {abnormal_rows.height}"
        )
    log.info("normal rows=%s  abnormal rows=%s", f"{normal_rows.height:,}", f"{abnormal_rows.height:,}")

    started = time.perf_counter()
    normal_model = fit_regressor(
        normal_rows,
        features,
        TARGET,
        monotone=None,
        eval_frame=val.filter(~pl.col("is_abnormal").fill_null(False)),
        params=CATBOOST_PARAMS_STAGE2,
    )
    abnormal_model = fit_regressor(
        abnormal_rows,
        features,
        TARGET,
        monotone=None,
        eval_frame=val.filter(pl.col("is_abnormal").fill_null(False)),
        params=CATBOOST_PARAMS_ABNORMAL_STAGE2,
    )
    fit_seconds = time.perf_counter() - started

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _save(NORMAL_PATH, NORMAL_CBM_PATH, normal_model, features, {"subset": "normal"})
    _save(ABNORMAL_PATH, ABNORMAL_CBM_PATH, abnormal_model, features, {"subset": "abnormal"})

    if "power_available" not in val.columns:
        from src.features_engineering_stage2 import FEATURES_STAGE2_PATH

        available = (
            pl.read_parquet(FEATURES_STAGE2_PATH)
            .select("timestamp", turbine_id(), "power_available", "power_actual")
            .with_columns(pl.col("turbine_id").cast(pl.Utf8))
        )
        val = val.drop("power_actual", strict=False).join(available, on=["timestamp", "turbine_id"], how="left")

    p_val = predict_proba(val)
    c_normal = predict_values(normal_model, val, features, upper=None)
    c_abnormal = predict_values(abnormal_model, val, features, upper=None)
    candidates = [("soft", 0.0)]
    for thr in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        candidates.append(("hard", thr))
    scored = []
    for mode, thr in candidates:
        blended = blend_corrections(p_val, c_normal, c_abnormal, mode, thr, SETTINGS.ratio_max)
        mae = _val_delivered_mae(val, blended)
        scored.append({"blend": mode, "threshold": thr, "val_delivered_mae": round(mae, 4)})
        log.info("blend=%s threshold=%s val delivered MAE=%.4f", mode, thr, mae)
    best = min(scored, key=lambda row: row["val_delivered_mae"])
    SETTINGS.gated_correction = True
    SETTINGS.blend_mode = best["blend"]
    SETTINGS.blend_threshold = float(best["threshold"])
    save_inference_config(
        gated_correction=True,
        blend=best["blend"],
        threshold=best["threshold"],
        stage2_extra_features=list(SETTINGS.stage2_extra_features),
    )
    # Keep stage2_model.joblib as the normal model so non-gated code paths still load something.
    joblib.dump(joblib.load(NORMAL_PATH), MODEL_PATH)
    normal_model.save_model(str(CBM_PATH))

    report = {
        "features": features,
        "normal_rows": normal_rows.height,
        "abnormal_rows": abnormal_rows.height,
        "fit_seconds": round(fit_seconds, 1),
        "blend_grid": scored,
        "selected": best,
        "normal_best_iteration": normal_model.get_best_iteration(),
        "abnormal_best_iteration": abnormal_model.get_best_iteration(),
        "cat_features": categorical_features(features),
        "note": "Blend rule selected on validation 2023 delivered MAE. Test was not used.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("selected blend=%s threshold=%s", best["blend"], best["threshold"])
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
