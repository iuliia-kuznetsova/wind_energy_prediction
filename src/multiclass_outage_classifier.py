"""Three-class origin-time classifier: normal / stopped / derated.

The training label is the event/state at the target timestamp:

    class_next = stopped if state == "stopped"
                 derated if state == "derated"
                 normal  otherwise (including curtailed)

Null target-time states are dropped from training. Features are origin-time
only. Predicted probabilities ``p_normal_next``, ``p_stopped_next``, and
``p_derated_next`` replace ``p_stopped_or_derated_next`` in stage 2.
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
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
)

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import CATBOOST_PARAMS_MULTICLASS_CLF, RANDOM_STATE, SETTINGS, require_columns
from src.data_preprocessing import PREP_DIR
from src.features_engineering_stage2 import FEATURES_STAGE2_PATH
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import categorical_features, model_matrix
from src.outage_classifier import _attach_context, _power_based_labels, outage_feature_list

log = logging.getLogger("multiclass_outage_classifier")

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
CLF_PATH = MODELS_DIR / "multiclass_outage_clf.joblib"
CLF_CBM_PATH = MODELS_DIR / "multiclass_outage_clf.cbm"
REPORT_PATH = PREP_DIR / "multiclass_outage_classifier_report.json"
PROBA_TABLE_PATH = PREP_DIR / "p_multiclass_outage_next.parquet"
TARGET = "class_next"
CLASS_NAMES = ("normal", "stopped", "derated")
CLASS_IDS = {"normal": 0, "stopped": 1, "derated": 2}
PROB_COLS = ["p_normal_next", "p_stopped_next", "p_derated_next"]
DROP_EXTRA = ["p_stopped_or_derated_next", "p_derated_next", *PROB_COLS]


def _class_expr() -> pl.Expr:
    return (
        pl.when(pl.col("is_stopped_next").is_null() & pl.col("is_derated_next").is_null())
        .then(None)
        .when(pl.col("is_stopped_next") == 1)
        .then(pl.lit(CLASS_IDS["stopped"]))
        .when(pl.col("is_derated_next") == 1)
        .then(pl.lit(CLASS_IDS["derated"]))
        .otherwise(pl.lit(CLASS_IDS["normal"]))
        .cast(pl.Int8)
        .alias(TARGET)
    )


def _with_target(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(_class_expr())


def _class_counts(y: np.ndarray | None, n_null: int = 0) -> dict:
    counts = {name: 0 for name in CLASS_NAMES}
    if y is not None and y.size:
        for name, idx in CLASS_IDS.items():
            counts[name] = int((y == idx).sum())
    counts["null"] = int(n_null)
    counts["rows"] = int(sum(counts[name] for name in CLASS_NAMES) + n_null)
    return counts


def _align_proba(model, matrix) -> np.ndarray:
    raw = np.asarray(model.predict_proba(matrix), dtype=float)
    classes = [int(c) for c in np.asarray(model.classes_).tolist()]
    aligned = np.zeros((raw.shape[0], len(CLASS_NAMES)), dtype=float)
    for col, cls in enumerate(classes):
        if 0 <= cls < aligned.shape[1]:
            aligned[:, cls] = raw[:, col]
    aligned = np.clip(aligned, 0.0, None)
    total = aligned.sum(axis=1, keepdims=True)
    total = np.where(total <= 0, 1.0, total)
    aligned = aligned / total
    return aligned


def _one_hot(y: np.ndarray, n_classes: int = 3) -> np.ndarray:
    out = np.zeros((y.size, n_classes), dtype=float)
    valid = (y >= 0) & (y < n_classes)
    out[np.arange(y.size)[valid], y[valid]] = 1.0
    return out


def _per_class_binary(y_true: np.ndarray, proba: np.ndarray, pred: np.ndarray, class_id: int) -> dict:
    y_bin = (y_true == class_id).astype(int)
    p_bin = proba[:, class_id]
    pred_bin = (pred == class_id).astype(int)
    pr_auc = None
    if y_bin.sum() > 0 and y_bin.sum() < y_bin.size:
        pr_auc = round(float(average_precision_score(y_bin, p_bin)), 4)
    return {
        "precision": round(float(precision_score(y_bin, pred_bin, zero_division=0)), 4),
        "recall": round(float(recall_score(y_bin, pred_bin, zero_division=0)), 4),
        "f1": round(float(f1_score(y_bin, pred_bin, zero_division=0)), 4),
        "pr_auc": pr_auc,
        "support": int(y_bin.sum()),
        "predicted_positive": int(pred_bin.sum()),
    }


def _proba_by_true_class(y_true: np.ndarray, proba: np.ndarray) -> dict:
    out = {}
    for name, idx in CLASS_IDS.items():
        mask = y_true == idx
        if not mask.any():
            out[name] = {}
            continue
        slice_p = proba[mask]
        out[name] = {
            "n": int(mask.sum()),
            **{
                col: {
                    "mean": round(float(slice_p[:, j].mean()), 4),
                    "p50": round(float(np.median(slice_p[:, j])), 4),
                    "p90": round(float(np.quantile(slice_p[:, j], 0.9)), 4),
                }
                for j, col in enumerate(PROB_COLS)
            },
        }
    return out


def _calibration(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> dict:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out = {}
    for name, idx in CLASS_IDS.items():
        y_bin = (y_true == idx).astype(float)
        p = proba[:, idx]
        bins = []
        for i in range(n_bins):
            lo, hi = edges[i], edges[i + 1]
            mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
            if not mask.any():
                continue
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "n": int(mask.sum()),
                    "mean_p": round(float(p[mask].mean()), 4),
                    "frac_true": round(float(y_bin[mask].mean()), 4),
                }
            )
        out[name] = bins
    return out


def _split_metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    pred = np.argmax(proba, axis=1)
    cm = confusion_matrix(y_true, pred, labels=[0, 1, 2])
    brier = float(np.mean(np.sum((proba - _one_hot(y_true)) ** 2, axis=1)))
    return {
        "rows": int(y_true.size),
        "class_counts": _class_counts(y_true),
        "stopped": _per_class_binary(y_true, proba, pred, CLASS_IDS["stopped"]),
        "derated": _per_class_binary(y_true, proba, pred, CLASS_IDS["derated"]),
        "normal": _per_class_binary(y_true, proba, pred, CLASS_IDS["normal"]),
        "confusion_matrix": {
            "labels": list(CLASS_NAMES),
            "rows_true_cols_pred": cm.tolist(),
        },
        "log_loss": round(float(log_loss(y_true, proba, labels=[0, 1, 2])), 4),
        "brier": round(brier, 4),
        "max_abs_prob_sum_error": round(float(np.abs(proba.sum(axis=1) - 1.0).max()), 8),
        "proba_by_true_class": _proba_by_true_class(y_true, proba),
        "calibration": _calibration(y_true, proba),
    }


def attach_probability(payload: dict | None = None) -> None:
    payload = payload or joblib.load(CLF_PATH)
    features = payload["features"]
    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    pieces = []
    for split in ("train", "val", "test"):
        path = PREP_DIR / f"stage2_{split}.parquet"
        frame = _with_target(_attach_context(pl.read_parquet(path), labels))
        require_columns(frame.columns, features, f"stage2_{split} multiclass features")
        proba = _align_proba(payload["model"], model_matrix(frame, features))
        out = pl.read_parquet(path).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        drop = [name for name in DROP_EXTRA if name in out.columns]
        if drop:
            out = out.drop(drop)
        keyed = frame.select("timestamp", "turbine_id").with_columns(
            pl.col("turbine_id").cast(pl.Utf8),
            *[pl.Series(col, proba[:, j]) for j, col in enumerate(PROB_COLS)],
        )
        merged = out.join(keyed, on=["timestamp", "turbine_id"], how="left")
        if merged.height != out.height:
            raise RuntimeError(f"Attaching multiclass probabilities changed the {split} row count")
        merged.write_parquet(path)
        pieces.append(keyed.with_columns(pl.lit(split).alias("split")))
        log.info("wrote %s onto %s", PROB_COLS, path.name)
    pl.concat(pieces, how="vertical").write_parquet(PROBA_TABLE_PATH)
    log.info("wrote %s", PROBA_TABLE_PATH.name)


def run() -> int:
    setup_logging("multiclass_outage_classifier")
    train_path = PREP_DIR / "stage2_train.parquet"
    val_path = PREP_DIR / "stage2_val.parquet"
    test_path = PREP_DIR / "stage2_test.parquet"
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError("Stage 2 train/val splits are missing.")
    if not FEATURES_STAGE2_PATH.exists():
        raise FileNotFoundError("features_stage2.parquet is missing.")

    labels = _power_based_labels(pl.read_parquet(FEATURES_STAGE2_PATH))
    features = outage_feature_list()
    leak = [name for name in features if name in {TARGET, "state", "power_actual", "is_stopped_next", "is_derated_next"}]
    if leak:
        raise RuntimeError(f"Multiclass classifier features contain leakage columns: {leak}")

    train = _with_target(_attach_context(pl.read_parquet(train_path), labels))
    val = _with_target(_attach_context(pl.read_parquet(val_path), labels))
    require_columns(train.columns, features + [TARGET], "multiclass train")
    require_columns(val.columns, features + [TARGET], "multiclass val")
    train_null = int(train.get_column(TARGET).null_count())
    val_null = int(val.get_column(TARGET).null_count())
    train = train.filter(pl.col(TARGET).is_not_null())
    val = val.filter(pl.col(TARGET).is_not_null())
    if train.height == 0:
        raise RuntimeError("No labelled rows for the multiclass outage classifier")

    y_train = train.get_column(TARGET).to_numpy().astype(int)
    train_counts = _class_counts(y_train, train_null)
    log.info(
        "multiclass train rows=%s  normal=%s  stopped=%s  derated=%s  features=%s",
        f"{train.height:,}",
        f"{train_counts['normal']:,}",
        f"{train_counts['stopped']:,}",
        f"{train_counts['derated']:,}",
        len(features),
    )

    cats = categorical_features(features)
    params = dict(CATBOOST_PARAMS_MULTICLASS_CLF)
    params["cat_features"] = cats
    model = CatBoostClassifier(**params)
    train_pool = Pool(model_matrix(train, features), y_train, cat_features=cats or None)
    val_y = val.get_column(TARGET).to_numpy().astype(int)
    val_pool = Pool(model_matrix(val, features), val_y, cat_features=cats or None)
    started = time.perf_counter()
    model.fit(train_pool, eval_set=val_pool, use_best_model=True)
    elapsed = time.perf_counter() - started
    log.info("multiclass classifier fitted in %.1fs  best_iteration=%s", elapsed, model.get_best_iteration())

    payload = {
        "model": model,
        "features": features,
        "target": TARGET,
        "class_names": list(CLASS_NAMES),
        "class_ids": CLASS_IDS,
        "probability_columns": PROB_COLS,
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

    SETTINGS.stage2_extra_features = list(PROB_COLS)
    save_inference_config(
        outage_prob_feature=False,
        derate_prob_feature=False,
        multiclass_outage_feature=True,
        stage2_extra_features=list(PROB_COLS),
    )

    val_metrics = _split_metrics(val_y, _align_proba(model, model_matrix(val, features)))
    val_metrics["class_counts"] = _class_counts(val_y, val_null)
    test_metrics = {}
    test_counts = {}
    if test_path.exists():
        test = _with_target(_attach_context(pl.read_parquet(test_path), labels))
        test_null = int(test.get_column(TARGET).null_count())
        test = test.filter(pl.col(TARGET).is_not_null())
        if test.height:
            y_test = test.get_column(TARGET).to_numpy().astype(int)
            test_metrics = _split_metrics(y_test, _align_proba(model, model_matrix(test, features)))
            test_counts = _class_counts(y_test, test_null)
            test_metrics["class_counts"] = test_counts

    report = {
        "features": features,
        "target": TARGET,
        "class_names": list(CLASS_NAMES),
        "probability_columns": PROB_COLS,
        "fit_seconds": round(elapsed, 1),
        "best_iteration": model.get_best_iteration(),
        "tree_count": model.tree_count_,
        "class_counts": {
            "train": train_counts,
            "val": val_metrics.get("class_counts"),
            "test": test_counts or None,
        },
        "val": val_metrics,
        "test": test_metrics,
        "model": str(CLF_PATH.relative_to(ROOT)).replace("\\", "/"),
        "probabilities": str(PROBA_TABLE_PATH.relative_to(ROOT)).replace("\\", "/"),
        "note": (
            "Replaces p_stopped_or_derated_next. Thresholds are not used; stage 2 "
            "receives the three probabilities. Validation 2023 is not used to pick a "
            "binary cut. Test is reporting only."
        ),
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info(
        "val stopped recall=%s  derated recall=%s  log_loss=%s",
        (val_metrics.get("stopped") or {}).get("recall"),
        (val_metrics.get("derated") or {}).get("recall"),
        val_metrics.get("log_loss"),
    )
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
