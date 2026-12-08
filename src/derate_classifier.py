"""Binary derate classifier at the target timestamp.

The training label is the event/state label at the target time:

    is_derated_next = 1 if target_state == "derated" else 0

This does not replace the combined stop/derate classifier. The predicted
probability is written onto the stage 2 split files as ``p_derated_next``.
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
    precision_score,
    recall_score,
)

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CATBOOST_PARAMS_OUTAGE_CLF, RANDOM_STATE, SETTINGS, require_columns
from src.data_preprocessing import PREP_DIR
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import categorical_features, model_matrix
from src.outage_classifier import (
    _attach_context,
    _power_based_labels,
    _select_threshold,
    outage_feature_list,
)
from src.features_engineering_stage2 import FEATURES_STAGE2_PATH

log = logging.getLogger("derate_classifier")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CLF_PATH = MODELS_DIR / "derate_clf.joblib"
CLF_CBM_PATH = MODELS_DIR / "derate_clf.cbm"
REPORT_PATH = PREP_DIR / "derate_classifier_report.json"
PROB_COL = "p_derated_next"
TARGET = "is_derated_next"
PROBA_TABLE_PATH = PREP_DIR / "p_derated_next.parquet"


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


def _slice_recall(pred: np.ndarray, mask: np.ndarray) -> float | None:
    if mask.sum() == 0:
        return None
    return round(float(pred[mask].mean()), 4)


def _by_turbine(frame: pl.DataFrame, y_true: np.ndarray, proba: np.ndarray, threshold: float) -> dict:
    turbines = frame.get_column("turbine_id").cast(pl.Utf8).to_numpy()
    out = {}
    for tid in sorted(set(turbines.tolist())):
        mask = turbines == tid
        if mask.sum() == 0:
            continue
        metrics = _metrics_at_threshold(y_true[mask], proba[mask], threshold)
        metrics["rows"] = int(mask.sum())
        metrics["positives"] = int(y_true[mask].sum())
        out[str(tid)] = metrics
    return out


def _split_metrics(frame: pl.DataFrame, features: list[str], model, threshold: float) -> dict:
    require_columns(frame.columns, features + [TARGET, "is_stopped_next"], "derate split metrics")
    labelled = frame.filter(pl.col(TARGET).is_not_null())
    if labelled.height == 0:
        return {}
    proba = np.asarray(model.predict_proba(model_matrix(labelled, features))[:, 1], dtype=float)
    y_true = labelled.get_column(TARGET).to_numpy().astype(int)
    selected = _metrics_at_threshold(y_true, proba, threshold)
    pred = (proba >= threshold).astype(int)
    stopped = labelled.get_column("is_stopped_next").fill_null(0).to_numpy() == 1
    derated = y_true == 1
    return {
        "rows": labelled.height,
        "positive_rate": round(float(y_true.mean()), 6),
        "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        **selected,
        "recall_derated": _slice_recall(pred, derated),
        "recall_stopped": _slice_recall(pred, stopped),
        "by_turbine": _by_turbine(labelled, y_true, proba, threshold),
    }


def attach_probability(payload: dict | None = None) -> None:
    payload = payload or joblib.load(CLF_PATH)
    features = payload["features"]
    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    pieces = []
    for split in ("train", "val", "test"):
        path = PREP_DIR / f"stage2_{split}.parquet"
        frame = _attach_context(pl.read_parquet(path), labels)
        require_columns(frame.columns, features, f"stage2_{split} derate features")
        proba = np.asarray(payload["model"].predict_proba(model_matrix(frame, features))[:, 1], dtype=float)
        out = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        keyed = frame.select("timestamp", "turbine_id").with_columns(
            pl.col("turbine_id").cast(pl.Utf8),
            pl.Series(PROB_COL, proba),
        )
        if PROB_COL in out.columns:
            out = out.drop(PROB_COL)
        merged = out.join(keyed, on=["timestamp", "turbine_id"], how="left")
        if merged.height != out.height:
            raise RuntimeError(f"Attaching {PROB_COL} changed the {split} row count")
        merged.write_parquet(path)
        pieces.append(keyed.with_columns(pl.lit(split).alias("split")))
        log.info("wrote %s onto %s", PROB_COL, path.name)
    pl.concat(pieces, how="vertical").write_parquet(PROBA_TABLE_PATH)
    log.info("wrote %s", PROBA_TABLE_PATH.name)


def run() -> int:
    setup_logging("derate_classifier")
    train_path = PREP_DIR / "stage2_train.parquet"
    val_path = PREP_DIR / "stage2_val.parquet"
    test_path = PREP_DIR / "stage2_test.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Stage 2 train/val splits are missing.")
    if not FEATURES_STAGE2_PATH.exists():
        raise FileNotFoundError("features_stage2.parquet is missing.")

    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    features = outage_feature_list()
    leak = [name for name in features if name in {TARGET, "state", "power_actual", "is_derated_next"}]
    if leak:
        raise RuntimeError(f"Derate classifier features contain leakage columns: {leak}")

    train = _attach_context(pl.read_parquet(train_path), labels)
    val = _attach_context(pl.read_parquet(val_path), labels)
    require_columns(train.columns, features + [TARGET], "derate train")
    require_columns(val.columns, features + [TARGET], "derate val")
    train = train.filter(pl.col(TARGET).is_not_null())
    val = val.filter(pl.col(TARGET).is_not_null())
    if train.height == 0:
        raise RuntimeError("No labelled rows for the derate classifier")
    n_pos = int(train.get_column(TARGET).sum())
    log.info(
        "derate train rows=%s  positives=%s  rate=%.4f  features=%s",
        f"{train.height:,}",
        f"{n_pos:,}",
        n_pos / max(train.height, 1),
        len(features),
    )

    cats = categorical_features(features)
    params = dict(CATBOOST_PARAMS_OUTAGE_CLF)
    params["cat_features"] = cats
    model = CatBoostClassifier(**params)
    train_pool = Pool(model_matrix(train, features), train.get_column(TARGET).to_numpy(), cat_features=cats or None)
    val_pool = Pool(model_matrix(val, features), val.get_column(TARGET).to_numpy(), cat_features=cats or None)
    started = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    elapsed = time.perf_counter() - started
    log.info("derate classifier fitted in %.1fs  best_iteration=%s", elapsed, model.get_best_iteration())

    val_proba = np.asarray(model.predict_proba(model_matrix(val, features))[:, 1], dtype=float)
    y_val = val.get_column(TARGET).to_numpy().astype(int)
    threshold, threshold_rows = _select_threshold(y_val, val_proba)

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
    attach_probability(payload)

    extras = list(SETTINGS.stage2_extra_features)
    for name in ("p_stopped_or_derated_next", PROB_COL):
        if name not in extras:
            extras.append(name)
    SETTINGS.stage2_extra_features = extras
    save_inference_config(
        derate_prob_feature=True,
        derate_threshold=threshold,
        stage2_extra_features=extras,
    )

    val_metrics = _split_metrics(val, features, model, threshold)
    test_metrics = {}
    if test_path.exists():
        test = _attach_context(pl.read_parquet(test_path), labels)
        test_metrics = _split_metrics(test, features, model, threshold)

    report = {
        "features": features,
        "target": TARGET,
        "fit_seconds": round(elapsed, 1),
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "selected_threshold": threshold,
        "threshold_grid": threshold_rows,
        "val": val_metrics,
        "test": test_metrics,
        "model": str(CLF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "probabilities": str(PROBA_TABLE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "note": "Threshold selected on validation 2023. Test is not used for selection. Combined stop/derate classifier is unchanged.",
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "selected threshold=%.2f  val PR-AUC=%s  F1=%s  derated recall=%s",
        threshold,
        val_metrics.get("pr_auc"),
        val_metrics.get("f1"),
        val_metrics.get("recall_derated"),
    )
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
