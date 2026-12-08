"""

Train the stage 1 available-power model and impute it onto every interval.

The model is a CatBoost regressor. It is fit on normal, unconstrained training rows.
Training-period predictions are out of fold over five chronological timestamp folds,
so a row's available power comes from a model that did not train on that fold.
Validation and test predictions, and any training-period timestamp not covered by
the folds, use the model fit on the full stage 1 training set. Early stopping uses
the chronological validation split (2023), not the fold being predicted.

The imputed column is written to ``data/prep/power_available.parquet``.
Unclipped predictions are also stored as ``data/prep/power_available_raw.parquet``.
The full-training model is written to ``models/stage1_model.joblib`` and
``models/stage1_model.cbm``.

Usage:
python src/modelling_stage1.py

"""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostRegressor, Pool

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_STAGE1,
    N_OOF_FOLDS,
    RANDOM_STATE,
    SETTINGS,
    STAGE1_WEIGHT_COL,
    STAGE1_WEIGHT_HIGH_MS,
    STAGE1_WEIGHT_IN_BAND,
    STAGE1_WEIGHT_LOW_MS,
    STAGE1_WEIGHT_OUT_BAND,
    TECH_MAX_KW,
    require_columns,
    stage1_upper,
)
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
CBM_PATH = MODELS_DIR / "stage1_model.cbm"
PREDICTIONS_PATH = PREP_DIR / "power_available.parquet"
RAW_PREDICTIONS_PATH = PREP_DIR / "power_available_raw.parquet"
TARGET = "power_actual"
CAT_FEATURE_CANDIDATES = ("turbine_id", "state_label_lag1", "ws_bin", "season")


def categorical_features(features: list[str]) -> list[str]:
    cats = [name for name in CAT_FEATURE_CANDIDATES if name in features]
    if "turbine_id" in features and "turbine_id" not in cats:
        raise RuntimeError("turbine_id is in the feature list but was not marked categorical")
    return cats


def model_matrix(df: pl.DataFrame, features: list[str]) -> pd.DataFrame:
    require_columns(df.columns, features, "model matrix")
    pdf = df.select(features).to_pandas()
    if "turbine_id" in pdf.columns:
        if df.get_column("turbine_id").null_count():
            raise RuntimeError("turbine_id has missing values")
        pdf["turbine_id"] = pdf["turbine_id"].astype(str)
        if pdf["turbine_id"].isin(["", "None", "nan", "<NA>"]).any():
            raise RuntimeError("turbine_id has missing values after string conversion")
    if "state_label_lag1" in pdf.columns:
        # CatBoost rejects pandas NAType in categorical columns. "missing" is a
        # category label, not a numeric imputation.
        pdf["state_label_lag1"] = (
            pdf["state_label_lag1"].astype("string").fillna("missing").astype(str)
        )
    for cat_name in ("ws_bin", "season"):
        if cat_name in pdf.columns:
            pdf[cat_name] = pdf[cat_name].astype("string").fillna("missing").astype(str)
    return pdf


def monotone_constraints(features: list[str]) -> dict[str, int]:
    """Non-decreasing in ``ws_capped`` only. Raw ``wind_speed`` stays unconstrained."""
    if "ws_capped" not in features:
        raise RuntimeError(f"ws_capped is missing from stage 1 features. Present: {features}")
    if "wind_speed" in features:
        log.info("raw wind_speed is present and has no monotone constraint")
    log.info("stage 1 monotone_constraints: {ws_capped: 1}")
    return {"ws_capped": 1}


def stage1_sample_weights(frame: pl.DataFrame) -> np.ndarray:
    """Weight 6–10 m/s training rows more heavily. Uses origin-time ``wind_speed``.

    Null wind-speed rows keep weight 1.0; they are not dropped.
    """
    require_columns(frame.columns, [STAGE1_WEIGHT_COL], "stage 1 sample weights")
    ws = frame.get_column(STAGE1_WEIGHT_COL).to_numpy().astype(float)
    in_band = np.isfinite(ws) & (ws >= STAGE1_WEIGHT_LOW_MS) & (ws < STAGE1_WEIGHT_HIGH_MS)
    weights = np.where(in_band, STAGE1_WEIGHT_IN_BAND, STAGE1_WEIGHT_OUT_BAND).astype(float)
    log.info(
        "stage 1 sample weights: %s/%s rows in [%.0f, %.0f) m/s get weight %.1f (column=%s)",
        f"{int(in_band.sum()):,}",
        f"{int(weights.size):,}",
        STAGE1_WEIGHT_LOW_MS,
        STAGE1_WEIGHT_HIGH_MS,
        STAGE1_WEIGHT_IN_BAND,
        STAGE1_WEIGHT_COL,
    )
    return weights


def fit_regressor(
    frame: pl.DataFrame,
    features: list[str],
    target: str,
    monotone: dict[str, int] | None = None,
    eval_frame: pl.DataFrame | None = None,
    params: dict | None = None,
    sample_weight: np.ndarray | None = None,
) -> CatBoostRegressor:
    trainable = frame.filter(pl.col(target).is_not_null())
    if trainable.height == 0:
        raise RuntimeError(f"No labelled rows to fit {target}")
    pdf = model_matrix(trainable, features)
    y = trainable.get_column(target).to_numpy()
    cats = categorical_features(features)
    params = dict(params or CATBOOST_PARAMS_STAGE1)
    if cats:
        params["cat_features"] = cats
    if monotone:
        params["monotone_constraints"] = monotone
    weights = None
    apply_stage1_weights = (
        sample_weight is not None
        or (SETTINGS.stage1_sample_weight and target == TARGET and STAGE1_WEIGHT_COL in trainable.columns)
    )
    if apply_stage1_weights:
        weights = sample_weight if sample_weight is not None else stage1_sample_weights(trainable)
        if len(weights) != len(y):
            raise RuntimeError(
                f"Stage 1 sample weights length {len(weights)} does not match training rows {len(y)}"
            )
    log.info(
        "CatBoost loss=%s  depth=%s  cat_features=%s  monotone=%s  sample_weight=%s",
        params.get("loss_function"),
        params["depth"],
        cats,
        monotone,
        "6-10m/s x2" if weights is not None else "none",
    )
    if params.get("grow_policy") != "SymmetricTree":
        raise RuntimeError("CatBoost grow_policy must be SymmetricTree for monotone constraints")
    model = CatBoostRegressor(**params)
    if weights is None:
        train_pool = Pool(pdf, y, cat_features=cats or None)
    else:
        train_pool = Pool(pdf, y, cat_features=cats or None, weight=weights)
    started = time.perf_counter()
    if eval_frame is not None:
        labelled_eval = eval_frame.filter(pl.col(target).is_not_null())
        if labelled_eval.height == 0:
            raise RuntimeError("Evaluation frame has no labelled rows for early stopping")
        valid_pool = Pool(
            model_matrix(labelled_eval, features),
            labelled_eval.get_column(target).to_numpy(),
            cat_features=cats or None
        )
        model.fit(train_pool, eval_set=valid_pool, use_best_model=True)
    else:
        model.fit(train_pool)
    elapsed = time.perf_counter() - started
    best = model.get_best_iteration()
    trees = model.tree_count_
    log.info(
        "CatBoost fit finished in %.1fs  best_iteration=%s  tree_count=%s  train_rows=%s",
        elapsed,
        best,
        trees,
        f"{trainable.height:,}",
    )
    model._kelmarsh_fit_seconds = elapsed  # noqa: SLF001
    return model


def predict_values(
    model: CatBoostRegressor,
    frame: pl.DataFrame,
    features: list[str],
    upper: float | None,
) -> np.ndarray:
    predicted = np.asarray(model.predict(model_matrix(frame, features)), dtype=float)
    predicted = np.maximum(predicted, 0.0)
    if upper is not None:
        predicted = np.minimum(predicted, upper)
    return predicted


def _with_prediction(frame: pl.DataFrame, values: np.ndarray) -> pl.DataFrame:
    return frame.select("timestamp", "turbine").with_columns(pl.Series("power_available", values))


def chronological_fold_map(timestamps: pl.Series, n_folds: int = N_OOF_FOLDS) -> pl.DataFrame:
    """Map each unique timestamp to one of ``n_folds`` consecutive chronological bins."""
    unique = timestamps.unique().sort()
    n = unique.len()
    if n < n_folds:
        raise RuntimeError(f"Need at least {n_folds} timestamps for OOF folds, got {n}")
    index = np.arange(n)
    fold = np.minimum(index * n_folds // n, n_folds - 1).astype(np.int8)
    return pl.DataFrame({"timestamp": unique, "_fold": fold})


def publish_power_available() -> None:
    """Write ``power_available.parquet`` from the raw OOF file, applying the current cap."""
    if not RAW_PREDICTIONS_PATH.exists():
        raise FileNotFoundError(f"Missing {RAW_PREDICTIONS_PATH}. Run stage 1 modelling first.")
    df = pl.read_parquet(RAW_PREDICTIONS_PATH)
    require_columns(df.columns, ["timestamp", "turbine", "power_available"], "power_available_raw")
    values = pl.col("power_available").clip(lower_bound=0.0)
    upper = stage1_upper()
    if upper is not None:
        values = values.clip(upper_bound=upper)
    df.with_columns(values.alias("power_available")).write_parquet(PREDICTIONS_PATH)
    log.info(
        "wrote %s  cap=%s",
        PREDICTIONS_PATH.name,
        upper if upper is not None else "none",
    )
    calibrator = MODELS_DIR / "stage1_residual.joblib"
    if calibrator.exists() and SETTINGS.use_stage1_calibrator:
        from src.calibrate_stage1 import republish_calibrated

        log.info("re-applying stage 1 residual calibrator")
        republish_calibrated()


def _save_model(model: CatBoostRegressor, features: list[str], extra: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "features": features,
        "target": TARGET,
        "monotone_constraints": extra.get("monotone_constraints"),
        "random_state": RANDOM_STATE,
        "algorithm": "catboost.CatBoostRegressor",
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
    }
    joblib.dump(payload, MODEL_PATH)
    model.save_model(str(CBM_PATH))


def run() -> int:
    setup_logging("modelling_stage1")
    train_path = PREP_DIR / "stage1_train.parquet"
    val_path = PREP_DIR / "stage1_val.parquet"
    if not train_path.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError("Stage 1 training file or features.parquet is missing.")
    if not val_path.exists():
        raise FileNotFoundError("Stage 1 validation file is missing; CatBoost early stopping needs it.")
    train = pl.read_parquet(train_path)
    val = pl.read_parquet(val_path)
    require_columns(train.columns, STAGE1_MODEL_FEATURES + [TARGET], "stage1_train")
    require_columns(val.columns, STAGE1_MODEL_FEATURES + [TARGET], "stage1_val")
    log.info("stage 1 model features (%s): %s", len(STAGE1_MODEL_FEATURES), STAGE1_MODEL_FEATURES)
    log.info(
        "stage 1 CatBoost loss=%s depth=%s",
        CATBOOST_PARAMS_STAGE1["loss_function"],
        CATBOOST_PARAMS_STAGE1["depth"],
    )
    log.info("stage 1 target: %s (training target is not clipped)", TARGET)
    monotone = monotone_constraints(STAGE1_MODEL_FEATURES)
    cap = stage1_upper()

    fold_map = chronological_fold_map(train.get_column("timestamp"))
    train = train.join(fold_map, on="timestamp", how="left")
    if train.get_column("_fold").null_count():
        raise RuntimeError("Some training rows did not receive an OOF fold")
    folds = [int(fold) for fold in train.get_column("_fold").unique().sort().to_list()]
    fold_models: dict[int, CatBoostRegressor] = {}
    fold_bounds: list[dict] = []
    fold_times: list[float] = []
    for fold in folds:
        held_in = train.filter(pl.col("_fold") != fold)
        held_out = train.filter(pl.col("_fold") == fold)
        if held_in.height == 0 or held_out.height == 0:
            continue
        log.info(
            "fitting stage 1 fold %s, holding out %s rows (%s .. %s)",
            fold,
            f"{held_out.height:,}",
            held_out.get_column("timestamp").min(),
            held_out.get_column("timestamp").max(),
        )
        model = fit_regressor(
            held_in,
            STAGE1_MODEL_FEATURES,
            TARGET,
            monotone=monotone,
            eval_frame=val,
            params=CATBOOST_PARAMS_STAGE1,
        )
        fold_pred = predict_values(model, held_out, STAGE1_MODEL_FEATURES, upper=cap)
        fold_max = float(np.max(fold_pred)) if fold_pred.size else 0.0
        log.info("stage 1 fold %s held-out prediction max=%.1f kW", fold, fold_max)
        if fold_max < 1000.0:
            raise RuntimeError(
                f"Stage 1 fold {fold} collapsed: held-out max={fold_max:.1f} kW. "
                "Stop: do not continue OOF or stage 2."
            )
        fold_models[fold] = model
        fold_times.append(float(getattr(model, "_kelmarsh_fit_seconds", 0.0)))
        fold_bounds.append(
            {
                "fold": fold,
                "held_out_rows": held_out.height,
                "start": str(held_out.get_column("timestamp").min()),
                "end": str(held_out.get_column("timestamp").max()),
                "best_iteration": model.get_best_iteration(),
                "tree_count": model.tree_count_,
            }
        )
    log.info("fitting stage 1 model on the full training file (%s rows)", f"{train.height:,}")
    final_started = time.perf_counter()
    final_model = fit_regressor(
        train,
        STAGE1_MODEL_FEATURES,
        TARGET,
        monotone=monotone,
        eval_frame=val,
        params=CATBOOST_PARAMS_STAGE1,
    )
    final_seconds = time.perf_counter() - final_started

    full = stage1_model_frame(pl.read_parquet(FEATURES_PATH).sort(["turbine", "timestamp"]))
    require_columns(full.columns, STAGE1_MODEL_FEATURES, "stage1_model_frame")
    full = full.join(fold_map, on="timestamp", how="left")
    pieces: list[pl.DataFrame] = []
    covered = list(fold_models)
    for fold, model in fold_models.items():
        part = full.filter(
            (pl.col("timestamp") < pl.lit(TRAIN_END)) & (pl.col("_fold") == fold)
        )
        if part.height == 0:
            continue
        pieces.append(_with_prediction(part, predict_values(model, part, STAGE1_MODEL_FEATURES, upper=cap)))
    rest = full.filter(
        (pl.col("timestamp") >= pl.lit(TRAIN_END))
        | ((pl.col("timestamp") < pl.lit(TRAIN_END)) & pl.col("_fold").is_null())
        | ((pl.col("timestamp") < pl.lit(TRAIN_END)) & ~pl.col("_fold").is_in(covered))
    )
    if rest.height:
        pieces.append(_with_prediction(rest, predict_values(final_model, rest, STAGE1_MODEL_FEATURES, upper=cap)))
    predicted = pl.concat(pieces, how="vertical")
    duplicated = int(predicted.select(["turbine", "timestamp"]).is_duplicated().sum())
    if predicted.height != full.height or duplicated:
        raise RuntimeError("Stage 1 predictions do not cover each interval once")
    predicted = predicted.sort(["turbine", "timestamp"])
    pa_min = float(predicted.get_column("power_available").min())
    pa_max = float(predicted.get_column("power_available").max())
    pa_mean = float(predicted.get_column("power_available").mean())
    pa_std = float(predicted.get_column("power_available").std())
    log.info(
        "stage 1 power_available range min=%.1f max=%.1f mean=%.1f std=%.1f",
        pa_min,
        pa_max,
        pa_mean,
        pa_std,
    )
    if pa_max < 1000.0 or pa_std < 80.0:
        raise RuntimeError(
            "Stage 1 available-power predictions collapsed. "
            f"min={pa_min:.1f} max={pa_max:.1f} mean={pa_mean:.1f} std={pa_std:.1f}. "
            "Stop: do not build stage 2 targets from this series."
        )
    predicted.write_parquet(RAW_PREDICTIONS_PATH)
    publish_power_available()
    _save_model(final_model, STAGE1_MODEL_FEATURES, {"monotone_constraints": monotone})
    stage1_params = {key: CATBOOST_PARAMS_STAGE1[key] for key in CATBOOST_PARAMS_STAGE1 if key != "verbose"}
    report = {
        "algorithm": "catboost.CatBoostRegressor",
        "params": stage1_params,
        "random_state": RANDOM_STATE,
        "training_rows": train.height,
        "validation_rows": val.height,
        "best_iteration": final_model.get_best_iteration(),
        "tree_count": final_model.tree_count_,
        "final_fit_seconds": round(final_seconds, 1),
        "oof_fit_seconds": round(sum(fold_times), 1),
        "out_of_fold": "five chronological timestamp folds",
        "out_of_fold_folds": covered,
        "fold_bounds": fold_bounds,
        "monotone_constraints": monotone,
        "ws_capped_index": STAGE1_MODEL_FEATURES.index("ws_capped"),
        "stage1_cap_kw": cap,
        "tech_max_kw": TECH_MAX_KW,
        "model_features": STAGE1_MODEL_FEATURES,
        "cat_features": categorical_features(STAGE1_MODEL_FEATURES),
        "excluded_from_model": ["rotor_speed", "pitch_angle", "nacelle_direction_sin", "nacelle_direction_cos", "yaw_error"],
        "predictions": str(PREDICTIONS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "predictions_raw": str(RAW_PREDICTIONS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model": str(MODEL_PATH.relative_to(ROOT)).replace("\\", "/"),
        "model_cbm": str(CBM_PATH.relative_to(ROOT)).replace("\\", "/"),
        "sample_weight": (
            {
                "column": STAGE1_WEIGHT_COL,
                "formula": f"2.0 if {STAGE1_WEIGHT_LOW_MS} <= {STAGE1_WEIGHT_COL} < {STAGE1_WEIGHT_HIGH_MS} else 1.0",
                "applied_to": "training rows only, including OOF fold fits",
                "validation_weighted": False,
            }
            if SETTINGS.stage1_sample_weight
            else None
        ),
        "note": "power_actual is not clipped. Only predictions are capped when the stage 1 cap is on.",
    }
    report_path = PREP_DIR / "model_report_stage1.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with stage_run("stage1"):
        log_regressor(
            final_model,
            {
                "training_rows": train.height,
                "prediction_rows": predicted.height,
                "out_of_fold_folds": covered,
                "n_features": len(STAGE1_MODEL_FEATURES),
                "ws_capped_index": STAGE1_MODEL_FEATURES.index("ws_capped"),
                "stage1_cap_kw": cap,
                "best_iteration": final_model.get_best_iteration(),
                "tree_count": final_model.tree_count_,
                "final_fit_seconds": round(final_seconds, 1),
            },
            report_path,
        )
    log.info("wrote %s  %s rows", PREDICTIONS_PATH.name, f"{predicted.height:,}")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
