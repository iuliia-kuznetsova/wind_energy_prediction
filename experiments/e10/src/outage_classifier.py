"""Binary stop/derate classifier at the target timestamp.

The training label is the event/state label at the target time. A power-based
backup label is computed and compared, but not silently merged.

The predicted probability is written onto the stage 2 split files as
``p_stopped_or_derated_next`` for use as a stage 2 feature.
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
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_OUTAGE_CLF,
    RANDOM_STATE,
    RATED_KW,
    SETTINGS,
    require_columns,
    with_threads,
)
from src.data_preprocessing import CUT_IN_MS, PREP_DIR
from src.features_engineering_s1 import FEATURES_PATH, turbine_id
from src.features_engineering_s2 import FEATURES_STAGE2_PATH
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_s1 import categorical_features, chronological_fold_map, model_matrix

log = logging.getLogger("outage_classifier")

from src.paths import ROOT, MODELS_DIR
CLF_PATH = MODELS_DIR / "outage_clf.joblib"
CLF_CBM_PATH = MODELS_DIR / "outage_clf.cbm"
REPORT_PATH = PREP_DIR / "outage_classifier_report.json"
PROB_COL = "p_stopped_or_derated_next"
TARGET = "is_stopped_or_derated_next"

BASE_OUTAGE_FEATURES = [
    "turbine_id",
    "availability_lag1",
    "availability_lag6",
    "availability_roll_6h_mean",
    "availability_roll_6h_std",
    "availability_roll_24h_mean",
    "availability_roll_24h_std",
    "pitch_angle",
    "rotor_speed",
    "yaw_error",
    "wind_speed",
    "wind_gust",
    "wind_speed_lag1",
    "wind_speed_lag3",
    "wind_speed_std_30m",
    "wind_speed_ramp_1h",
    "farm_wind_speed_mean",
    "farm_power_others_total",
    "farm_availability_others",
    "state_label_lag1",
    "days_since_last_stop",
    "recent_stop_count_6h",
    "recent_stop_count_24h",
    "current_stop_duration_hours",
    "power_available",
]


def outage_feature_list() -> list[str]:
    return list(BASE_OUTAGE_FEATURES)


def _power_based_labels(features: pl.DataFrame) -> pl.DataFrame:
    require_columns(
        features.columns,
        ["timestamp", "turbine", "power_actual", "ws", "power_available", "state", "is_curtailment"],
        "power-based outage labels",
    )
    low_power = (pl.col("power_actual") < 0.05 * RATED_KW) & (pl.col("ws") > CUT_IN_MS)
    derate_frac = pl.col("power_actual") < 0.5 * pl.col("power_available")
    persistent_low = (
        low_power.cast(pl.Int8).rolling_sum(window_size=3, min_samples=3).over("turbine") == 3
    )
    persistent_derate = (
        derate_frac.cast(pl.Int8).rolling_sum(window_size=3, min_samples=3).over("turbine") == 3
    )
    return features.select(
        "timestamp",
        turbine_id(),
        "state",
        "power_actual",
        "ws",
        "power_available",
        "is_curtailment",
        persistent_low.cast(pl.Int8).alias("power_stopped"),
        (
            persistent_derate
            & (~persistent_low)
            & (pl.col("is_curtailment") == 0)
            & pl.col("power_available").is_not_null()
            & (pl.col("power_available") > 400.0)
        )
        .cast(pl.Int8)
        .alias("power_derated"),
        pl.col("state").is_in(["stopped", "derated"]).cast(pl.Int8).alias(TARGET),
        (pl.col("state") == "stopped").cast(pl.Int8).alias("is_stopped_next"),
        (pl.col("state") == "derated").cast(pl.Int8).alias("is_derated_next"),
    )


def _label_agreement(labels: pl.DataFrame) -> dict:
    event = labels.get_column(TARGET).fill_null(0).to_numpy()
    power_stop = labels.get_column("power_stopped").fill_null(0).to_numpy()
    power_derate = labels.get_column("power_derated").fill_null(0).to_numpy()
    power_any = ((power_stop == 1) | (power_derate == 1)).astype(np.int8)
    both = int(((event == 1) & (power_any == 1)).sum())
    event_only = int(((event == 1) & (power_any == 0)).sum())
    power_only = int(((event == 0) & (power_any == 1)).sum())
    neither = int(((event == 0) & (power_any == 0)).sum())
    n = max(int(event.size), 1)
    return {
        "rows": int(event.size),
        "event_positive": int(event.sum()),
        "power_stopped_positive": int(power_stop.sum()),
        "power_derated_positive": int(power_derate.sum()),
        "power_any_positive": int(power_any.sum()),
        "both_positive": both,
        "event_only": event_only,
        "power_only": power_only,
        "neither": neither,
        "agreement": round((both + neither) / n, 6),
        "note": "Labels are kept separate. The classifier trains on the event/state target only.",
    }


def _attach_context(split_frame: pl.DataFrame, labels: pl.DataFrame) -> pl.DataFrame:
    frame = split_frame.with_columns(pl.col("turbine_id").cast(pl.Utf8)).sort(["turbine_id", "timestamp"])
    frame = frame.with_columns(
        pl.col("wind_speed").shift(1).over("turbine_id").alias("wind_speed_lag1"),
        pl.col("wind_speed").shift(3).over("turbine_id").alias("wind_speed_lag3"),
    )
    if "power_available" not in frame.columns:
        available = (
            pl.read_parquet(FEATURES_STAGE2_PATH)
            .select("timestamp", turbine_id(), "power_available")
            .with_columns(pl.col("turbine_id").cast(pl.Utf8))
        )
        frame = frame.join(available, on=["timestamp", "turbine_id"], how="left")
    labelled = labels.select(
        "timestamp",
        "turbine_id",
        TARGET,
        "is_stopped_next",
        "is_derated_next",
        "power_stopped",
        "power_derated",
    ).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    return frame.join(labelled, on=["timestamp", "turbine_id"], how="left")


def _metrics_at_threshold(y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "false_alarm_rate": round(float(fp / max(tn + fp, 1)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def _select_threshold(y_true: np.ndarray, proba: np.ndarray) -> tuple[float, list[dict]]:
    candidates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    rows = [_metrics_at_threshold(y_true, proba, thr) for thr in candidates]
    best = max(rows, key=lambda row: (row["f1"], row["recall"]))
    return float(best["threshold"]), rows


def attach_probability(payload: dict | None = None) -> None:
    payload = payload or joblib.load(CLF_PATH)
    features = payload["features"]
    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    for split in ("train", "val", "test"):
        path = PREP_DIR / f"stage2_{split}.parquet"
        frame = _attach_context(pl.read_parquet(path), labels)
        require_columns(frame.columns, features, f"stage2_{split} outage features")
        proba = np.asarray(payload["model"].predict_proba(model_matrix(frame, features))[:, 1], dtype=float)
        out = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        keyed = frame.select("timestamp", "turbine_id").with_columns(pl.Series(PROB_COL, proba))
        merged = out.join(keyed, on=["timestamp", "turbine_id"], how="left")
        if merged.height != out.height:
            raise RuntimeError(f"Attaching {PROB_COL} changed the {split} row count")
        merged.write_parquet(path)
        log.info("wrote %s onto %s", PROB_COL, path.name)


def predict_proba(frame: pl.DataFrame, payload: dict | None = None) -> np.ndarray:
    payload = payload or joblib.load(CLF_PATH)
    features = payload["features"]
    work = frame.with_columns(
        pl.col("turbine_id").cast(pl.Utf8),
        pl.int_range(0, pl.len()).alias("_row_id"),
    )
    work = work.sort(["turbine_id", "timestamp"])
    if "wind_speed_lag1" not in work.columns:
        work = work.with_columns(
            pl.col("wind_speed").shift(1).over("turbine_id").alias("wind_speed_lag1"),
            pl.col("wind_speed").shift(3).over("turbine_id").alias("wind_speed_lag3"),
        )
    if "power_available" not in work.columns:
        available = (
            pl.read_parquet(FEATURES_STAGE2_PATH)
            .select("timestamp", turbine_id(), "power_available")
            .with_columns(pl.col("turbine_id").cast(pl.Utf8))
        )
        work = work.join(available, on=["timestamp", "turbine_id"], how="left")
    require_columns(work.columns, features, "outage probability")
    proba = np.asarray(payload["model"].predict_proba(model_matrix(work, features))[:, 1], dtype=float)
    ordered = work.select("_row_id").with_columns(pl.Series("_p", proba)).sort("_row_id")
    return ordered.get_column("_p").to_numpy()


def run() -> int:
    setup_logging("outage_classifier")
    train_path = PREP_DIR / "stage2_train.parquet"
    val_path = PREP_DIR / "stage2_val.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Stage 2 train/val splits are missing.")
    if not FEATURES_STAGE2_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError("features_stage2.parquet or features.parquet is missing.")

    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    agreement = _label_agreement(labels)
    log.info("event vs power-based label agreement: %s", agreement)

    features = outage_feature_list()
    train = _attach_context(pl.read_parquet(train_path), labels)
    val = _attach_context(pl.read_parquet(val_path), labels)
    require_columns(train.columns, features + [TARGET], "outage train")
    require_columns(val.columns, features + [TARGET], "outage val")
    train = train.filter(pl.col(TARGET).is_not_null())
    val = val.filter(pl.col(TARGET).is_not_null())
    if train.height == 0:
        raise RuntimeError("No labelled rows for the outage classifier")

    cats = categorical_features(features)
    params = with_threads(dict(CATBOOST_PARAMS_OUTAGE_CLF))
    params["cat_features"] = cats
    val_pool = Pool(model_matrix(val, features), val.get_column(TARGET).to_numpy(), cat_features=cats or None)
    started = time.perf_counter()

    train_oof = None
    if SETTINGS.classifier_oof:
        fold_map = chronological_fold_map(train.get_column("timestamp"))
        train = train.join(fold_map, on="timestamp", how="left")
        if train.get_column("_fold").null_count():
            raise RuntimeError("Outage classifier OOF: some training rows have no fold")
        oof = np.full(train.height, np.nan, dtype=float)
        row_ids = np.arange(train.height)
        for fold in sorted(int(v) for v in train.get_column("_fold").unique().to_list()):
            held_in = train.filter(pl.col("_fold") != fold)
            held_out = train.filter(pl.col("_fold") == fold)
            if held_in.height == 0 or held_out.height == 0:
                continue
            fold_model = CatBoostClassifier(**params)
            fold_pool = Pool(
                model_matrix(held_in, features),
                held_in.get_column(TARGET).to_numpy(),
                cat_features=cats or None,
            )
            fold_model.fit(fold_pool, eval_set=val_pool, use_best_model=True)
            pred = np.asarray(
                fold_model.predict_proba(model_matrix(held_out, features))[:, 1],
                dtype=float,
            )
            mask = train.get_column("_fold").to_numpy() == fold
            oof[mask] = pred
        if np.isnan(oof).any():
            raise RuntimeError("Outage classifier OOF left null probabilities")
        train_oof = oof
        log.info("outage classifier OOF probabilities written for %s train rows", f"{train.height:,}")

    model = CatBoostClassifier(**params)
    train_pool = Pool(model_matrix(train, features), train.get_column(TARGET).to_numpy(), cat_features=cats or None)
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    elapsed = time.perf_counter() - started
    log.info("outage classifier fitted in %.1fs  best_iteration=%s  oof=%s", elapsed, model.get_best_iteration(), SETTINGS.classifier_oof)

    val_proba = np.asarray(model.predict_proba(model_matrix(val, features))[:, 1], dtype=float)
    y_val = val.get_column(TARGET).to_numpy().astype(int)
    threshold, threshold_rows = _select_threshold(y_val, val_proba)
    pr_auc = float(average_precision_score(y_val, val_proba))
    brier = float(brier_score_loss(y_val, val_proba))
    selected = _metrics_at_threshold(y_val, val_proba, threshold)

    stopped_mask = val.get_column("is_stopped_next").fill_null(0).to_numpy() == 1
    derated_mask = val.get_column("is_derated_next").fill_null(0).to_numpy() == 1
    pred = (val_proba >= threshold).astype(int)
    recall_stopped = float(pred[stopped_mask].mean()) if stopped_mask.any() else None
    recall_derated = float(pred[derated_mask].mean()) if derated_mask.any() else None

    payload = {
        "model": model,
        "features": features,
        "target": TARGET,
        "threshold": threshold,
        "random_state": RANDOM_STATE,
        "algorithm": "catboost.CatBoostClassifier",
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "cat_features": cats,
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, CLF_PATH)
    model.save_model(str(CLF_CBM_PATH))
    if train_oof is not None:
        keyed = train.select("timestamp", "turbine_id").with_columns(pl.Series(PROB_COL, train_oof))
        path = PREP_DIR / "stage2_train.parquet"
        out = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        merged = out.join(keyed, on=["timestamp", "turbine_id"], how="left")
        if merged.height != out.height:
            raise RuntimeError("Attaching OOF outage probability changed the train row count")
        merged.write_parquet(path)
        log.info("wrote OOF %s onto stage2_train.parquet", PROB_COL)
        labels_all = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
        for split in ("val", "test"):
            split_path = PREP_DIR / f"stage2_{split}.parquet"
            frame = _attach_context(pl.read_parquet(split_path), labels_all)
            require_columns(frame.columns, features, f"stage2_{split} outage features")
            proba = np.asarray(model.predict_proba(model_matrix(frame, features))[:, 1], dtype=float)
            split_out = pl.read_parquet(split_path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
            split_keyed = frame.select("timestamp", "turbine_id").with_columns(pl.Series(PROB_COL, proba))
            split_merged = split_out.join(split_keyed, on=["timestamp", "turbine_id"], how="left")
            split_merged.write_parquet(split_path)
            log.info("wrote %s onto %s", PROB_COL, split_path.name)
    else:
        attach_probability(payload)

    if PROB_COL not in SETTINGS.stage2_extra_features:
        SETTINGS.stage2_extra_features = list(SETTINGS.stage2_extra_features) + [PROB_COL]
    save_inference_config(
        outage_prob_feature=True,
        threshold=threshold,
        stage2_extra_features=list(SETTINGS.stage2_extra_features),
    )

    report = {
        "features": features,
        "label_agreement": agreement,
        "fit_seconds": round(elapsed, 1),
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "val_pr_auc": round(pr_auc, 4),
        "val_brier": round(brier, 4),
        "selected_threshold": threshold,
        "threshold_grid": threshold_rows,
        "selected_val_metrics": selected,
        "val_recall_stopped": None if recall_stopped is None else round(recall_stopped, 4),
        "val_recall_derated": None if recall_derated is None else round(recall_derated, 4),
        "val_positive_rate": round(float(y_val.mean()), 6),
        "model": str(CLF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "classifier_oof": SETTINGS.classifier_oof,
        "note": "Threshold selected on expanded validation F1. Test is not used for selection.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("selected threshold=%.2f  val PR-AUC=%.4f  F1=%.4f", threshold, pr_auc, selected["f1"])
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
