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
from src.features_engineering_stage2 import FEATURES_STAGE2_PATH, stage2_model_features
from src.inference_config import load_inference_config, save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import categorical_features, fit_regressor, predict_values
from src.modelling_stage2 import TARGET
from src.outage_classifier import CLF_PATH, PROB_COL, predict_proba

log = logging.getLogger("gated_stage2")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
NORMAL_PATH = MODELS_DIR / "stage2_normal.joblib"
NORMAL_CBM_PATH = MODELS_DIR / "stage2_normal.cbm"
ABNORMAL_PATH = MODELS_DIR / "stage2_abnormal.joblib"
ABNORMAL_CBM_PATH = MODELS_DIR / "stage2_abnormal.cbm"
BLEND_PATH = MODELS_DIR / "gated_blend.json"
REPORT_PATH = PREP_DIR / "gated_stage2_report.json"

BASELINE_VAL_DELIVERED_MAE = 34.21
BASELINE_VAL_STOPPED_MAE = 27.27
BLEND_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def _state_flags() -> pl.DataFrame:
    states = pl.read_parquet(FEATURES_PATH).select("timestamp", turbine_id(), "state")
    return states.with_columns(
        pl.col("turbine_id").cast(pl.Utf8),
        pl.col("state").is_in(["stopped", "derated"]).fill_null(False).alias("is_abnormal"),
        (pl.col("state") == "stopped").fill_null(False).alias("is_stopped"),
        (pl.col("state") == "derated").fill_null(False).alias("is_derated"),
    )


def _load_split(name: str, features: list[str]) -> pl.DataFrame:
    path = PREP_DIR / f"stage2_{name}.parquet"
    frame = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    flags = _state_flags()
    frame = frame.join(flags, on=["timestamp", "turbine_id"], how="left")
    require_columns(frame.columns, features + [TARGET, "is_abnormal"], f"gated stage2_{name}")
    return frame


def _join_power(frame: pl.DataFrame) -> pl.DataFrame:
    extra = ["power_available", "power_actual"]
    if all(name in frame.columns for name in extra):
        return frame
    available = (
        pl.read_parquet(FEATURES_STAGE2_PATH)
        .select("timestamp", turbine_id(), "power_available", "power_actual")
        .with_columns(pl.col("turbine_id").cast(pl.Utf8))
    )
    return frame.drop([name for name in extra if name in frame.columns]).join(
        available, on=["timestamp", "turbine_id"], how="left"
    )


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
    """Blend normal and abnormal corrections.

    soft: always (1-p)*normal + p*abnormal
    hard: abnormal if p >= threshold else normal
    gated_soft: soft blend if p >= threshold else normal
    """
    soft = (1.0 - p_abnormal) * correction_normal + p_abnormal * correction_abnormal
    if mode == "soft":
        correction = soft
    elif mode == "hard":
        correction = np.where(p_abnormal >= threshold, correction_abnormal, correction_normal)
    elif mode == "gated_soft":
        correction = np.where(p_abnormal >= threshold, soft, correction_normal)
    else:
        raise ValueError(f"Unknown blend mode {mode}")
    return np.clip(correction, 0.0, ratio_max)


def _p_abnormal(frame: pl.DataFrame) -> np.ndarray:
    if PROB_COL in frame.columns and frame.get_column(PROB_COL).null_count() == 0:
        return frame.get_column(PROB_COL).to_numpy().astype(float)
    return predict_proba(frame)


def predict_gated(frame: pl.DataFrame) -> np.ndarray:
    if not NORMAL_PATH.exists() or not ABNORMAL_PATH.exists():
        raise FileNotFoundError("Gated stage 2 models are missing. Train src/gated_stage2.py first.")
    normal = joblib.load(NORMAL_PATH)
    abnormal = joblib.load(ABNORMAL_PATH)
    features = normal["features"]
    require_columns(frame.columns, features, "gated inference")
    inference = load_inference_config()
    mode = inference.get("blend") or SETTINGS.blend_mode
    threshold = float(inference.get("threshold", SETTINGS.blend_threshold))
    p_abnormal = _p_abnormal(frame)
    correction_normal = predict_values(normal["model"], frame, features, upper=None)
    correction_abnormal = predict_values(abnormal["model"], frame, features, upper=None)
    return blend_corrections(
        p_abnormal,
        correction_normal,
        correction_abnormal,
        mode,
        threshold,
        SETTINGS.ratio_max,
    )


def _slice_mae(actual: np.ndarray, pred: np.ndarray, mask: np.ndarray) -> float | None:
    keep = mask & np.isfinite(actual) & np.isfinite(pred)
    if keep.sum() == 0:
        return None
    return float(np.mean(np.abs(pred[keep] - actual[keep])))


def _score_blend(val: pl.DataFrame, correction: np.ndarray) -> dict:
    require_columns(val.columns, ["power_available", "power_actual", "is_abnormal"], "gated val score")
    pred = np.clip(val.get_column("power_available").to_numpy() * correction, 0.0, TECH_MAX_KW)
    actual = val.get_column("power_actual").to_numpy()
    labelled = np.isfinite(actual) & np.isfinite(pred)
    abnormal = val.get_column("is_abnormal").fill_null(False).to_numpy().astype(bool)
    delivered = _slice_mae(actual, pred, labelled)
    stopped = _slice_mae(actual, pred, labelled & abnormal)
    normal = _slice_mae(actual, pred, labelled & ~abnormal)
    return {
        "val_delivered_mae": None if delivered is None else round(delivered, 4),
        "val_stopped_mae": None if stopped is None else round(stopped, 4),
        "val_normal_mae": None if normal is None else round(normal, 4),
        "pred_share_gt_1": round(float((correction[labelled] > 1.0).mean()), 6) if labelled.any() else None,
        "pred_min": round(float(np.min(correction[labelled])), 4) if labelled.any() else None,
        "pred_max": round(float(np.max(correction[labelled])), 4) if labelled.any() else None,
    }


def _select_blend(scored: list[dict]) -> dict:
    """Minimise val delivered MAE among rules that preserve stopped/derated MAE."""
    eligible = [
        row
        for row in scored
        if row.get("val_delivered_mae") is not None
        and row.get("val_stopped_mae") is not None
        and row["val_delivered_mae"] <= BASELINE_VAL_DELIVERED_MAE + 0.05
        and row["val_stopped_mae"] <= BASELINE_VAL_STOPPED_MAE + 0.05
    ]
    pool = eligible or [row for row in scored if row.get("val_delivered_mae") is not None]
    best_delivered = min(row["val_delivered_mae"] for row in pool)
    close = [row for row in pool if row["val_delivered_mae"] <= best_delivered + 0.05]
    mode_pref = {"soft": 0, "gated_soft": 1, "hard": 2}

    def _rank(row: dict) -> tuple:
        extreme = int(row["blend"] != "soft" and row["threshold"] in (0.2, 0.8))
        mid = 0 if row["blend"] == "soft" or 0.3 <= float(row["threshold"]) <= 0.7 else 1
        return (
            row["val_delivered_mae"],
            row["val_stopped_mae"],
            extreme,
            mid,
            mode_pref.get(row["blend"], 3),
            abs(float(row["threshold"]) - 0.5),
        )

    best = dict(min(close, key=_rank))
    best["eligible"] = bool(eligible)
    best["note"] = (
        "Selected on validation 2023. Eligible means delivered MAE no worse than "
        f"{BASELINE_VAL_DELIVERED_MAE} and stopped MAE no worse than {BASELINE_VAL_STOPPED_MAE}."
        if eligible
        else "No candidate preserved both validation delivered MAE and stopped/derated MAE."
    )
    return best


def run() -> int:
    setup_logging("gated_stage2")
    if not CLF_PATH.exists():
        raise FileNotFoundError("Outage classifier is missing. Train it before the gated correction.")
    features = stage2_model_features()
    if PROB_COL not in features:
        SETTINGS.stage2_extra_features = list(SETTINGS.stage2_extra_features) + [PROB_COL]
        features = stage2_model_features()
    leak = [name for name in features if name in {"state", "is_abnormal", "is_stopped", "is_derated", "power_actual"}]
    if leak:
        raise RuntimeError(f"Gated stage 2 features contain leakage columns: {leak}")

    train = _load_split("train", features)
    val = _join_power(_load_split("val", features))
    labelled = train.filter(pl.col(TARGET).is_not_null())
    normal_rows = labelled.filter(~pl.col("is_abnormal"))
    abnormal_rows = labelled.filter(pl.col("is_abnormal"))
    if normal_rows.height == 0 or abnormal_rows.height == 0:
        raise RuntimeError(
            f"Gated stage 2 needs both normal and abnormal rows; got {normal_rows.height} / {abnormal_rows.height}"
        )
    log.info(
        "normal rows=%s  abnormal rows=%s  turbines=%s",
        f"{normal_rows.height:,}",
        f"{abnormal_rows.height:,}",
        sorted(abnormal_rows.get_column("turbine_id").unique().to_list()),
    )

    val_normal = val.filter(~pl.col("is_abnormal").fill_null(False) & pl.col(TARGET).is_not_null())
    val_abnormal = val.filter(pl.col("is_abnormal").fill_null(False) & pl.col(TARGET).is_not_null())
    if val_normal.height == 0:
        raise RuntimeError("Gated stage 2 has no labelled normal validation rows for early stopping")
    if val_abnormal.height == 0:
        raise RuntimeError("Gated stage 2 has no labelled abnormal validation rows for early stopping")
    started = time.perf_counter()
    log.info("fitting normal quantile stage 2 on %s rows", f"{normal_rows.height:,}")
    normal_model = fit_regressor(
        normal_rows,
        features,
        TARGET,
        monotone=None,
        eval_frame=val_normal,
        params=CATBOOST_PARAMS_STAGE2,
    )
    log.info("fitting abnormal RMSE stage 2 on %s rows", f"{abnormal_rows.height:,}")
    abnormal_model = fit_regressor(
        abnormal_rows,
        features,
        TARGET,
        monotone=None,
        eval_frame=val_abnormal,
        params=CATBOOST_PARAMS_ABNORMAL_STAGE2,
    )
    fit_seconds = time.perf_counter() - started

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    _save(
        NORMAL_PATH,
        NORMAL_CBM_PATH,
        normal_model,
        features,
        {"subset": "normal", "loss_function": CATBOOST_PARAMS_STAGE2["loss_function"]},
    )
    _save(
        ABNORMAL_PATH,
        ABNORMAL_CBM_PATH,
        abnormal_model,
        features,
        {"subset": "abnormal", "loss_function": CATBOOST_PARAMS_ABNORMAL_STAGE2["loss_function"]},
    )

    p_val = _p_abnormal(val)
    c_normal = predict_values(normal_model, val, features, upper=None)
    c_abnormal = predict_values(abnormal_model, val, features, upper=None)
    candidates: list[tuple[str, float]] = [("soft", 0.0)]
    for thr in BLEND_THRESHOLDS:
        candidates.append(("hard", thr))
        candidates.append(("gated_soft", thr))
    scored = []
    for mode, thr in candidates:
        blended = blend_corrections(p_val, c_normal, c_abnormal, mode, thr, SETTINGS.ratio_max)
        metrics = _score_blend(val, blended)
        row = {"blend": mode, "threshold": thr, **metrics}
        scored.append(row)
        log.info(
            "blend=%s threshold=%s val delivered MAE=%.4f stopped MAE=%s normal MAE=%s",
            mode,
            thr,
            metrics["val_delivered_mae"],
            metrics["val_stopped_mae"],
            metrics["val_normal_mae"],
        )
    best = _select_blend(scored)
    SETTINGS.gated_correction = True
    SETTINGS.blend_mode = best["blend"]
    SETTINGS.blend_threshold = float(best["threshold"])
    blend_payload = {
        "blend": best["blend"],
        "threshold": best["threshold"],
        "features": features,
        "eligible": best["eligible"],
        "val_delivered_mae": best["val_delivered_mae"],
        "val_stopped_mae": best["val_stopped_mae"],
        "val_normal_mae": best["val_normal_mae"],
        "selected_on": "validation_2023",
    }
    BLEND_PATH.write_text(json.dumps(blend_payload, indent=2), encoding="utf-8")
    save_inference_config(
        gated_correction=True,
        blend=best["blend"],
        threshold=best["threshold"],
        outage_prob_feature=True,
        stage1_calibrator=False,
        stage2_extra_features=list(SETTINGS.stage2_extra_features) or [PROB_COL],
        run_name=SETTINGS.run_name,
    )

    report = {
        "features": features,
        "normal_rows": normal_rows.height,
        "abnormal_rows": abnormal_rows.height,
        "abnormal_turbines": sorted(abnormal_rows.get_column("turbine_id").unique().to_list()),
        "normal_params": {key: CATBOOST_PARAMS_STAGE2[key] for key in CATBOOST_PARAMS_STAGE2 if key != "verbose"},
        "abnormal_params": {
            key: CATBOOST_PARAMS_ABNORMAL_STAGE2[key] for key in CATBOOST_PARAMS_ABNORMAL_STAGE2 if key != "verbose"
        },
        "fit_seconds": round(fit_seconds, 1),
        "blend_grid": scored,
        "selected": best,
        "normal_best_iteration": normal_model.get_best_iteration(),
        "abnormal_best_iteration": abnormal_model.get_best_iteration(),
        "cat_features": categorical_features(features),
        "models": {
            "normal": str(NORMAL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "abnormal": str(ABNORMAL_PATH.relative_to(ROOT)).replace("\\", "/"),
            "blend": str(BLEND_PATH.relative_to(ROOT)).replace("\\", "/"),
            "classifier": str(CLF_PATH.relative_to(ROOT)).replace("\\", "/"),
        },
        "note": "Blend rule selected on validation 2023. Test was not used. Production stage2_model.joblib was not overwritten.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("selected blend=%s threshold=%s eligible=%s", best["blend"], best["threshold"], best["eligible"])
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
