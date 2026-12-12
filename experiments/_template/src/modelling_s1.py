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
    PARENT,
    STAGE1_BACKEND,
    STAGE1_MONOTONE,
    STAGE1_WEIGHT_COL,
    STAGE1_WEIGHT_HIGH_MS,
    STAGE1_WEIGHT_IN_BAND,
    STAGE1_WEIGHT_LOW_MS,
    STAGE1_WEIGHT_OUT_BAND,
    TECH_MAX_KW,
    lightgbm_params,
    require_columns,
    stage1_upper,
    with_threads,
)
from src.data_preprocessing import PREP_DIR, TRAIN_END, VAL_END
from src.features_engineering_s1 import (
    FEATURES_PATH,
    STAGE1_MODEL_FEATURES,
    stage1_model_frame,
)
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_regressor, stage_run

log = logging.getLogger("modelling_stage1")

from src.paths import MODELS_DIR, REPO_ROOT, ROOT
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


def monotone_constraints(features: list[str]) -> dict[str, int] | None:
    """Optional non-decreasing constraint on ``ws_capped`` only."""
    if not STAGE1_MONOTONE:
        log.info("stage 1 monotone_constraints: none")
        return None
    if "ws_capped" not in features:
        raise RuntimeError(f"ws_capped is missing from stage 1 features. Present: {features}")
    index = features.index("ws_capped")
    log.info("stage 1 monotone ws_capped index=%s", index)
    if index != 7:
        raise RuntimeError(f"ws_capped must be feature index 7, found {index}")
    if "wind_speed" in features:
        log.info("raw wind_speed is present and has no monotone constraint")
    log.info("stage 1 monotone_constraints: %s", STAGE1_MONOTONE)
    return dict(STAGE1_MONOTONE)


class CollapseError(RuntimeError):
    """Stage 1 predictions are not usable. Do not run stage 2."""


def stage1_sample_weights(frame: pl.DataFrame) -> np.ndarray:
    ws = frame.get_column(STAGE1_WEIGHT_COL).to_numpy()
    weights = np.full(ws.shape, STAGE1_WEIGHT_OUT_BAND, dtype=float)
    in_band = (ws >= STAGE1_WEIGHT_LOW_MS) & (ws < STAGE1_WEIGHT_HIGH_MS)
    weights[in_band] = STAGE1_WEIGHT_IN_BAND
    return weights


def _lightgbm_frame(
    pdf: pd.DataFrame,
    cats: list[str],
    categories: dict[str, list] | None = None,
) -> tuple[pd.DataFrame, dict[str, list]]:
    """LightGBM 4.x rejects string dtypes; categoricals must be pandas category."""
    out = pdf.copy()
    stored: dict[str, list] = {}
    for col in cats:
        values = out[col].astype(str)
        if categories and col in categories:
            levels = categories[col]
        else:
            levels = sorted(values.unique().tolist())
        out[col] = pd.Categorical(values, categories=levels)
        stored[col] = levels
    return out, stored


def fit_regressor(
    frame: pl.DataFrame,
    features: list[str],
    target: str,
    monotone: dict[str, int] | None = None,
    eval_frame: pl.DataFrame | None = None,
    params: dict | None = None,
    backend: str | None = None,
):
    trainable = frame.filter(pl.col(target).is_not_null())
    if trainable.height == 0:
        raise RuntimeError(f"No labelled rows to fit {target}")
    pdf = model_matrix(trainable, features)
    y = trainable.get_column(target).to_numpy()
    cats = categorical_features(features)
    engine = backend or STAGE1_BACKEND
    sample_weight = stage1_sample_weights(trainable) if SETTINGS.stage1_sample_weight else None
    started = time.perf_counter()
    if engine == "lightgbm":
        import lightgbm as lgb

        lgb_params = dict(params or lightgbm_params())
        mono = None
        if monotone:
            mono = [int(monotone.get(name, 0)) for name in features]
            lgb_params["monotone_constraints"] = mono
        log.info("LightGBM params=%s  monotone=%s", lgb_params, mono)
        model = lgb.LGBMRegressor(**lgb_params)
        eval_pdf = None
        eval_y = None
        if eval_frame is not None:
            labelled_eval = eval_frame.filter(pl.col(target).is_not_null())
            if labelled_eval.height == 0:
                raise RuntimeError("Evaluation frame has no labelled rows for early stopping")
            eval_pdf = model_matrix(labelled_eval, features)
            eval_y = labelled_eval.get_column(target).to_numpy()
        shared_cats: dict[str, list] = {}
        if cats:
            for col in cats:
                values = set(pdf[col].astype(str).tolist())
                if eval_pdf is not None:
                    values.update(eval_pdf[col].astype(str).tolist())
                shared_cats[col] = sorted(values)
            pdf, _ = _lightgbm_frame(pdf, cats, shared_cats)
            if eval_pdf is not None:
                eval_pdf, _ = _lightgbm_frame(eval_pdf, cats, shared_cats)
        fit_kw = {"categorical_feature": cats or "auto"}
        if sample_weight is not None:
            fit_kw["sample_weight"] = sample_weight
        if eval_pdf is not None:
            fit_kw["eval_X"] = eval_pdf
            fit_kw["eval_y"] = eval_y
        model.fit(pdf, y, **fit_kw)
        elapsed = time.perf_counter() - started
        log.info("LightGBM fit finished in %.1fs  train_rows=%s", elapsed, f"{trainable.height:,}")
        model._kelmarsh_fit_seconds = elapsed  # noqa: SLF001
        model._kelmarsh_lgb_categories = shared_cats  # noqa: SLF001
        return model

    params = with_threads(dict(params or CATBOOST_PARAMS_STAGE1))
    if cats:
        params["cat_features"] = cats
    if monotone:
        params["monotone_constraints"] = monotone
    log.info(
        "CatBoost loss=%s  depth=%s  cat_features=%s  monotone=%s  thread_count=%s",
        params.get("loss_function"),
        params["depth"],
        cats,
        monotone,
        params.get("thread_count"),
    )
    if params.get("grow_policy") != "SymmetricTree":
        raise RuntimeError("CatBoost grow_policy must be SymmetricTree for monotone constraints")
    model = CatBoostRegressor(**params)
    train_pool = Pool(pdf, y, cat_features=cats or None, weight=sample_weight)
    if eval_frame is not None:
        labelled_eval = eval_frame.filter(pl.col(target).is_not_null())
        if labelled_eval.height == 0:
            raise RuntimeError("Evaluation frame has no labelled rows for early stopping")
        valid_pool = Pool(
            model_matrix(labelled_eval, features),
            labelled_eval.get_column(target).to_numpy(),
            cat_features=cats or None,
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
    model,
    frame: pl.DataFrame,
    features: list[str],
    upper: float | None,
) -> np.ndarray:
    pdf = model_matrix(frame, features)
    cats_map = getattr(model, "_kelmarsh_lgb_categories", None)
    if cats_map:
        pdf, _ = _lightgbm_frame(pdf, list(cats_map), cats_map)
    predicted = np.asarray(model.predict(pdf), dtype=float)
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


def _model_fit_info(model) -> dict:
    algorithm = f"{type(model).__module__}.{type(model).__name__}"
    if hasattr(model, "get_best_iteration"):
        return {
            "algorithm": algorithm,
            "best_iteration": model.get_best_iteration(),
            "tree_count": getattr(model, "tree_count_", None),
        }
    return {
        "algorithm": algorithm,
        "best_iteration": getattr(model, "best_iteration_", None),
        "tree_count": getattr(model, "n_estimators", None),
    }


def _save_model(model, features: list[str], extra: dict) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    info = _model_fit_info(model)
    payload = {
        "model": model,
        "features": features,
        "target": TARGET,
        "monotone_constraints": extra.get("monotone_constraints"),
        "random_state": RANDOM_STATE,
        **info,
    }
    joblib.dump(payload, MODEL_PATH)
    if hasattr(model, "save_model"):
        model.save_model(str(CBM_PATH))


def _parent_normal_stage1_mae() -> float | None:
    if not PARENT:
        return None
    path = REPO_ROOT / "experiments" / PARENT / "results" / "metrics.json"
    if not path.exists():
        raise CollapseError(f"parent {PARENT} has no metrics.json, so the 1.5x normal-row check cannot run")
    payload = json.loads(path.read_text(encoding="utf-8"))
    try:
        return float(payload["val"]["stage1_normal_production"]["mae"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CollapseError(
            f"parent {PARENT} metrics.json has no val.stage1_normal_production.mae"
        ) from exc


def _require_stage1_range(predicted: pl.DataFrame) -> None:
    """Reject a stage 1 model that is flat at high wind or much worse than its parent on normal rows."""
    if SETTINGS.smoke_test:
        return
    source = pl.read_parquet(
        FEATURES_PATH,
        columns=["timestamp", "turbine", "ws", "state", "power_actual"],
    ).rename({"ws": "wind_speed"})
    joined = predicted.join(source, on=["timestamp", "turbine"], how="left")
    high = joined.filter(pl.col("wind_speed") >= 12.5)
    high_max = float(high.get_column("power_available").max()) if high.height else 0.0
    log.info("stage 1 high-wind (>=12.5 m/s) prediction max=%.1f kW", high_max)
    if high_max < 1900.0:
        raise CollapseError(
            f"Stage 1 high-wind prediction max={high_max:.1f} kW, below 1900 kW. "
            "Stop: do not run stage 2."
        )
    parent_mae = _parent_normal_stage1_mae()
    if parent_mae is None:
        return
    normal = joined.filter(
        (pl.col("timestamp") >= pl.lit(TRAIN_END))
        & (pl.col("timestamp") < pl.lit(VAL_END))
        & ~pl.col("state").is_in(["stopped", "derated"])
        & pl.col("power_actual").is_not_null()
    )
    if normal.height == 0:
        raise CollapseError("No normal validation rows were available for the stage 1 MAE check")
    child_mae = float((normal.get_column("power_actual") - normal.get_column("power_available")).abs().mean())
    log.info("stage 1 normal-row val MAE=%.4f parent MAE=%.4f", child_mae, parent_mae)
    if child_mae > 1.5 * parent_mae:
        raise CollapseError(
            f"Stage 1 normal-row val MAE {child_mae:.4f} is more than 1.5x the parent MAE {parent_mae:.4f}. "
            "Stop: do not run stage 2."
        )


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
    log.info("stage 1 backend=%s", STAGE1_BACKEND)
    log.info("stage 1 target: %s (training target is not clipped)", TARGET)
    monotone = monotone_constraints(STAGE1_MODEL_FEATURES)
    cap = stage1_upper()
    stage1_params = None if STAGE1_BACKEND == "lightgbm" else CATBOOST_PARAMS_STAGE1

    fold_map = chronological_fold_map(train.get_column("timestamp"))
    train = train.join(fold_map, on="timestamp", how="left")
    if train.get_column("_fold").null_count():
        raise RuntimeError("Some training rows did not receive an OOF fold")
    folds = [int(fold) for fold in train.get_column("_fold").unique().sort().to_list()]
    fold_models: dict[int, object] = {}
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
            params=stage1_params,
        )
        fold_pred = predict_values(model, held_out, STAGE1_MODEL_FEATURES, upper=cap)
        fold_max = float(np.max(fold_pred)) if fold_pred.size else 0.0
        fit_info = _model_fit_info(model)
        log.info(
            "stage 1 fold %s held-out prediction max=%.1f kW best_iteration=%s",
            fold,
            fold_max,
            fit_info.get("best_iteration"),
        )
        if fold_max < 1000.0 and not SETTINGS.smoke_test:
            raise CollapseError(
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
                **_model_fit_info(model),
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
        params=stage1_params,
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
    if (pa_max < 1000.0 or pa_std < 80.0) and not SETTINGS.smoke_test:
        raise CollapseError(
            "Stage 1 available-power predictions collapsed. "
            f"min={pa_min:.1f} max={pa_max:.1f} mean={pa_mean:.1f} std={pa_std:.1f}. "
            "Stop: do not build stage 2 targets from this series."
        )
    _require_stage1_range(predicted)
    predicted.write_parquet(RAW_PREDICTIONS_PATH)
    publish_power_available()
    _save_model(final_model, STAGE1_MODEL_FEATURES, {"monotone_constraints": monotone})
    if STAGE1_BACKEND == "lightgbm":
        report_params = dict(lightgbm_params())
    else:
        report_params = {key: CATBOOST_PARAMS_STAGE1[key] for key in CATBOOST_PARAMS_STAGE1 if key != "verbose"}
    info = _model_fit_info(final_model)
    report = {
        "algorithm": info["algorithm"],
        "backend": STAGE1_BACKEND,
        "params": report_params,
        "random_state": RANDOM_STATE,
        "training_rows": train.height,
        "validation_rows": val.height,
        "best_iteration": info["best_iteration"],
        "tree_count": info["tree_count"],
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
                "best_iteration": info["best_iteration"],
                "tree_count": info["tree_count"],
                "final_fit_seconds": round(final_seconds, 1),
            },
            report_path,
        )
    log.info("wrote %s  %s rows", PREDICTIONS_PATH.name, f"{predicted.height:,}")
    from src.stage1_cache import assert_parent_stage1_match, write_stage1_cache

    assert_parent_stage1_match(predicted)
    write_stage1_cache()
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
