"""Replace the binary stop/derate probability with a three-class classifier.

Stage 1 is not retrained. Stage 2 targets are rebuilt from the existing OOF
available-power series. NESO and gated correction stay off. The combined
binary probability is removed from stage 2, not kept alongside the new scores.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import NESO_PRESET_NONE, SETTINGS, configure_run
from src.data_preprocessing import PREP_DIR
from src.data_splitting_stage2 import run as run_split_stage2
from src.evaluating import _split_report, run as run_evaluating
from src.features_engineering_stage1 import FEATURES_PATH
from src.features_engineering_stage2 import run as run_features_stage2
from src.inference_config import INFERENCE_CONFIG_PATH, save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage2 import run as run_model_stage2
from src.multiclass_outage_classifier import CLF_PATH as MULTI_CLF_PATH
from src.multiclass_outage_classifier import PROB_COLS, PROBA_TABLE_PATH
from src.multiclass_outage_classifier import REPORT_PATH as MULTI_REPORT
from src.multiclass_outage_classifier import run as run_multiclass_clf
from src.outage_classifier import PROB_COL as OUTAGE_PROB
from src.prediction import run as run_prediction

log = logging.getLogger("run_multiclass_outage_classifier")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RUN_NAME = "multiclass_outage_classifier"
RUN_DIR = OUTPUT_DIR / RUN_NAME
SNAPSHOT_DIR = RUN_DIR / "production_snapshot"
REPORT_PATH = OUTPUT_DIR / "multiclass_outage_classifier.md"
ROOT_REPORT_PATH = ROOT / "output_multiclass_outage_classifier.md"
PRODUCTION_INFERENCE = OUTPUT_DIR / "production_none" / "inference_config.json"

PRODUCTION = {
    "val_mae": 34.21,
    "val_skill": 0.648,
    "test_mae": 34.85,
    "test_skill": 0.646,
    "test_bias": 3.30,
    "s1_mae": 44.07,
    "s1_bias": 16.86,
    "stopped_mae": 120.42,
    "stopped_only_mae": 65.14,
    "derated_only_mae": 596.64,
    "normal_mae": 34.15,
    "combined_derated_recall": 0.474,
    "combined_stopped_recall": 0.891,
}
VAL_IMPROVE_MIN = 0.15
TEST_MATERIAL_WORSE = 0.3

PREP_FILES = (
    "features_stage2.parquet",
    "stage2_train.parquet",
    "stage2_val.parquet",
    "stage2_test.parquet",
    "model_report_stage2.json",
)
MODEL_FILES = (
    "stage2_model.joblib",
    "stage2_model.cbm",
    "inference_config.json",
)
RESULT_FILES = (
    "evaluation.json",
    "forecast_val.parquet",
    "forecast_test.parquet",
    "stage1_val_predictions.parquet",
    "stage1_test_predictions.parquet",
)


def _copy_if_exists(src: Path, dest: Path) -> None:
    if not src.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dest.resolve():
        return
    shutil.copy2(src, dest)


def snapshot_production() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for name in PREP_FILES:
        _copy_if_exists(PREP_DIR / name, SNAPSHOT_DIR / "prep" / name)
    for name in MODEL_FILES:
        _copy_if_exists(MODELS_DIR / name, SNAPSHOT_DIR / "models" / name)
    for name in RESULT_FILES:
        _copy_if_exists(RESULTS_DIR / name, SNAPSHOT_DIR / "results" / name)
    _copy_if_exists(PRODUCTION_INFERENCE, SNAPSHOT_DIR / "production_none_inference.json")
    log.info("snapshotted production artefacts to %s", SNAPSHOT_DIR)


def restore_production() -> None:
    for name in PREP_FILES:
        _copy_if_exists(SNAPSHOT_DIR / "prep" / name, PREP_DIR / name)
    for name in MODEL_FILES:
        _copy_if_exists(SNAPSHOT_DIR / "models" / name, MODELS_DIR / name)
    for name in RESULT_FILES:
        _copy_if_exists(SNAPSHOT_DIR / "results" / name, RESULTS_DIR / name)
    if PRODUCTION_INFERENCE.exists():
        _copy_if_exists(PRODUCTION_INFERENCE, INFERENCE_CONFIG_PATH)
    else:
        _copy_if_exists(SNAPSHOT_DIR / "models" / "inference_config.json", INFERENCE_CONFIG_PATH)
    log.info("restored production stack")


def save_run_specific() -> None:
    copies = {
        MULTI_CLF_PATH: RUN_DIR / "multiclass_outage_clf.joblib",
        MODELS_DIR / "multiclass_outage_clf.cbm": RUN_DIR / "multiclass_outage_clf.cbm",
        MODELS_DIR / "stage2_model.joblib": RUN_DIR / "stage2_model.joblib",
        MODELS_DIR / "stage2_model.cbm": RUN_DIR / "stage2_model.cbm",
        PREP_DIR / "model_report_stage2.json": RUN_DIR / "model_report_stage2.json",
        MULTI_REPORT: RUN_DIR / "multiclass_outage_classifier_report.json",
        PROBA_TABLE_PATH: RUN_DIR / "p_multiclass_outage_next.parquet",
        RESULTS_DIR / "evaluation.json": RUN_DIR / "evaluation.json",
        RESULTS_DIR / "forecast_val.parquet": RUN_DIR / "forecast_val.parquet",
        RESULTS_DIR / "forecast_test.parquet": RUN_DIR / "forecast_test.parquet",
        RESULTS_DIR / "stage1_val_predictions.parquet": RUN_DIR / "stage1_val_predictions.parquet",
        RESULTS_DIR / "stage1_test_predictions.parquet": RUN_DIR / "stage1_test_predictions.parquet",
        INFERENCE_CONFIG_PATH: RUN_DIR / "inference_config.json",
    }
    for src, dest in copies.items():
        _copy_if_exists(src, dest)


def _states() -> pl.DataFrame:
    return pl.read_parquet(FEATURES_PATH).select(
        "timestamp",
        pl.col("turbine").cast(pl.Utf8).alias("turbine_id"),
        "state",
    )


def production_slices() -> dict:
    states = _states()
    out = {}
    for split in ("val", "test"):
        stage1 = pl.read_parquet(SNAPSHOT_DIR / "results" / f"stage1_{split}_predictions.parquet").with_columns(
            pl.col("turbine_id").cast(pl.Utf8)
        )
        forecast = pl.read_parquet(SNAPSHOT_DIR / "results" / f"forecast_{split}.parquet").with_columns(
            pl.col("turbine_id").cast(pl.Utf8)
        )
        if "wind_speed" not in stage1.columns:
            extra = (
                pl.read_parquet(PREP_DIR / f"stage1_{split}.parquet")
                .select("timestamp", "turbine_id", "wind_speed")
                .with_columns(pl.col("turbine_id").cast(pl.Utf8))
            )
            stage1 = stage1.join(extra, on=["timestamp", "turbine_id"], how="left")
        out[split] = _split_report(stage1, forecast, states)
    return out


def _m(node: dict | None, key: str, default=None):
    if not node:
        return default
    return node.get(key, default)


def _fmt(value, digits: int = 2, signed: bool = False, unit: str = "") -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    else:
        text = str(value)
    return f"{text}{unit}"


def _ws_table(bins: dict) -> str:
    lines = ["| Wind-speed bin | Stage 1 MAE | Stage 1 bias |", "|---|---:|---:|"]
    for label in ("0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"):
        row = bins.get(label) or {}
        lines.append(
            f"| {label} m/s | {_fmt(row.get('mae'), 2, False, ' kW')} | {_fmt(row.get('bias'), 2, True, ' kW')} |"
        )
    return "\n".join(lines)


def _cm_block(cm: dict) -> str:
    labels = cm.get("labels") or ["normal", "stopped", "derated"]
    rows = cm.get("rows_true_cols_pred") or []
    header = "| true \\ pred | " + " | ".join(labels) + " |"
    sep = "|" + "|".join(["---"] * (len(labels) + 1)) + "|"
    body = []
    for i, name in enumerate(labels):
        cells = rows[i] if i < len(rows) else []
        body.append("| " + name + " | " + " | ".join(str(v) for v in cells) + " |")
    return "\n".join([header, sep, *body]) if rows else "_No confusion matrix._"


def _class_block(name: str, metrics: dict) -> str:
    return (
        f"- {name} PR-AUC: {metrics.get('pr_auc')}\n"
        f"- {name} precision: {metrics.get('precision')}\n"
        f"- {name} recall: {metrics.get('recall')}\n"
        f"- {name} F1: {metrics.get('f1')}\n"
        f"- {name} support: {metrics.get('support')}"
    )


def _dist_block(dist: dict) -> str:
    lines = [
        "| True class | n | mean p_normal | mean p_stopped | mean p_derated |",
        "|---|---:|---:|---:|---:|",
    ]
    for name in ("normal", "stopped", "derated"):
        row = dist.get(name) or {}
        lines.append(
            f"| {name} | {row.get('n', '—')} | "
            f"{_fmt(_m(row.get('p_normal_next'), 'mean'), 3)} | "
            f"{_fmt(_m(row.get('p_stopped_next'), 'mean'), 3)} | "
            f"{_fmt(_m(row.get('p_derated_next'), 'mean'), 3)} |"
        )
    return "\n".join(lines)


def _counts_line(counts: dict | None) -> str:
    if not counts:
        return "—"
    return (
        f"normal {counts.get('normal')}, stopped {counts.get('stopped')}, "
        f"derated {counts.get('derated')}, null {counts.get('null')}"
    )


def _clf_block(split_name: str, metrics: dict) -> str:
    return f"""### {split_name}

{_class_block("Stopped", metrics.get("stopped") or dict())}

{_class_block("Derated", metrics.get("derated") or dict())}

- Multiclass log loss: {metrics.get("log_loss")}
- Multiclass Brier: {metrics.get("brier")}
- Max |sum(p) − 1|: {metrics.get("max_abs_prob_sum_error")}

Confusion matrix (rows = true, columns = predicted):

{_cm_block(metrics.get("confusion_matrix") or dict())}

Probability means by true class:

{_dist_block(metrics.get("proba_by_true_class") or dict())}
"""


def decide(eval_report: dict, clf_report: dict) -> dict:
    val_mae = _m((eval_report.get("val") or {}).get("delivered_power"), "mae")
    test_mae = _m((eval_report.get("test") or {}).get("delivered_power"), "mae")
    derated = _m((eval_report.get("test") or {}).get("derated"), "mae")
    stopped = _m((eval_report.get("test") or {}).get("stopped"), "mae")
    reasons = []
    ok = True
    if val_mae is None or val_mae > PRODUCTION["val_mae"]:
        ok = False
        reasons.append(f"Validation delivered MAE {val_mae} did not improve from {PRODUCTION['val_mae']} kW.")
    elif PRODUCTION["val_mae"] - val_mae < VAL_IMPROVE_MIN:
        ok = False
        reasons.append(
            f"Validation delivered MAE {val_mae} improved by only "
            f"{PRODUCTION['val_mae'] - val_mae:.2f} kW (< {VAL_IMPROVE_MIN} kW)."
        )
    else:
        reasons.append(
            f"Validation delivered MAE improved from {PRODUCTION['val_mae']} to {val_mae} kW "
            f"({PRODUCTION['val_mae'] - val_mae:.2f} kW)."
        )
    if test_mae is not None and test_mae > PRODUCTION["test_mae"] + TEST_MATERIAL_WORSE:
        ok = False
        reasons.append(
            f"Validation-test inconsistency: test delivered MAE {test_mae} worsened by more than "
            f"{TEST_MATERIAL_WORSE} kW from {PRODUCTION['test_mae']} kW. Not promoted."
        )
    elif test_mae is not None and test_mae > PRODUCTION["test_mae"]:
        reasons.append(f"Test delivered MAE {test_mae} is worse than {PRODUCTION['test_mae']} kW.")
        if ok:
            reasons.append("Test worsened while validation improved; not promoted without further investigation.")
            ok = False
    elif test_mae is not None:
        reasons.append(f"Test delivered MAE {test_mae} vs production {PRODUCTION['test_mae']} kW.")
    val_derated_recall = _m((clf_report.get("val") or {}).get("derated"), "recall")
    val_stopped_recall = _m((clf_report.get("val") or {}).get("stopped"), "recall")
    reasons.append(
        f"Derated recall {val_derated_recall} vs combined-classifier {PRODUCTION['combined_derated_recall']}."
    )
    reasons.append(
        f"Stopped recall {val_stopped_recall} vs combined-classifier {PRODUCTION['combined_stopped_recall']}."
    )
    if derated is not None:
        reasons.append(f"Derated-only test MAE {derated} vs production {PRODUCTION['derated_only_mae']} kW.")
    if stopped is not None:
        reasons.append(f"Stopped-only test MAE {stopped} vs production {PRODUCTION['stopped_only_mae']} kW.")
    return {"accepted": ok, "reasons": reasons, "val_mae": val_mae, "test_mae": test_mae}


def _pred_range(path: Path) -> str:
    if not path.exists():
        return "—"
    frame = pl.read_parquet(path)
    if "power_pred" not in frame.columns:
        return "—"
    values = frame.get_column("power_pred").drop_nulls()
    if values.len() == 0:
        return "—"
    return (
        f"{float(values.min()):.1f}–{float(values.max()):.1f} kW "
        f"(mean {float(values.mean()):.1f} kW)"
    )


def val_mae_flag(mae) -> str:
    if mae is None:
        return "unknown"
    return "yes" if mae < PRODUCTION["val_mae"] else "no"


def test_mae_flag(mae) -> str:
    if mae is None:
        return "unknown"
    return "yes" if mae < PRODUCTION["test_mae"] else "no"


def better(new, old) -> str:
    if new is None or old is None:
        return "unknown"
    return "yes" if new < old else "no"


def better_recall(new, old) -> str:
    if new is None or old is None:
        return "unknown"
    return "yes" if new > old else "no"


def write_report(eval_report: dict, clf_report: dict, s2_report: dict, prod: dict, decision: dict) -> None:
    val = eval_report.get("val") or {}
    test = eval_report.get("test") or {}
    prod_val = prod.get("val") or {}
    prod_test = prod.get("test") or {}
    verdict = "ACCEPTED" if decision["accepted"] else "REJECTED"
    keep = (
        "Keep the multiclass probabilities in stage 2 and drop `p_stopped_or_derated_next`."
        if decision["accepted"]
        else "Restore the previous production configuration: quantile stage 2 with `p_stopped_or_derated_next` only, no NESO, unweighted RMSE stage 1."
    )
    n_features = len(s2_report.get("model_features") or [])
    features = s2_report.get("model_features") or []
    pred_hist = test.get("predicted_correction") or {}
    val_range = _pred_range(RUN_DIR / "forecast_val.parquet")
    test_range = _pred_range(RUN_DIR / "forecast_test.parquet")
    counts = clf_report.get("class_counts") or {}
    has_multi = all(col in features for col in PROB_COLS)
    has_binary = OUTAGE_PROB in features
    md = f"""# Multiclass outage classifier

**What changed.** The binary stop/derate classifier probability `p_stopped_or_derated_next` is **replaced** by a single three-class CatBoost model. Stage 2 sees `p_normal_next`, `p_stopped_next`, and `p_derated_next` instead of the combined probability. Stage 1, NESO, caps, split, and seed were not changed. A separate derate-only classifier was not added.

**Why.** The combined classifier recalls derated rows poorly (0.474). A standalone derate classifier was too rare (717 positives, PR-AUC 0.064) and was rejected. One multiclass model can share features across stopped and derated while still giving stage 2 a distinct derate score, without stacking two binary probabilities.

**Classifier target.** `class_next` from the target-time event state: `stopped` if `state == "stopped"`, `derated` if `state == "derated"`, else `normal` (including curtailed). Null states are dropped. Features are origin-time only.

**OOF probability columns.** `{PROB_COLS[0]}`, `{PROB_COLS[1]}`, `{PROB_COLS[2]}`. They are constrained to sum to 1 on every row.

**Decision: {verdict}.** {keep}

## Files changed

1. `src/multiclass_outage_classifier.py` — three-class CatBoost, probability attachment.
2. `src/run_multiclass_outage_classifier.py` — snapshot, rebuild stage 2 from current OOF, evaluate, accept/reject.
3. `src/config.py` — `CATBOOST_PARAMS_MULTICLASS_CLF`.
4. `src/inference_config.py` — `multiclass_outage_feature` flag.

Stage 1 was not retrained. Stage 2 targets were rebuilt from the existing OOF available-power series (`data/prep/power_available.parquet`), then the three probabilities were attached and quantile stage 2 was retrained. The binary outage classifier was not used as a stage 2 feature in this run.

## Multiclass classifier

- Features: {len(clf_report.get("features") or [])}, origin-time only, same family as the combined outage classifier, **no NESO**.
- Loss: MultiClass, balanced class weights, depth 5, seed 42.
- Best iteration: {clf_report.get("best_iteration")}
- Class counts train: {_counts_line(counts.get("train"))}
- Class counts validation: {_counts_line(counts.get("val"))}
- Class counts test: {_counts_line(counts.get("test"))}

{_clf_block("Validation 2023", clf_report.get("val") or dict())}

{_clf_block("Test 2024, turbine 2", clf_report.get("test") or dict())}

## Two-stage pipeline

Stage 2 features: **{n_features}** (multiclass probabilities present: {has_multi}; binary `p_stopped_or_derated_next` present: {has_binary}). Stage 1 was not changed.

### Validation 2023

| Metric | Production (`p_stopped_or_derated_next`) | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | {_fmt(_m(prod_val.get("delivered_power"), "mae") or PRODUCTION["val_mae"], 2, False, " kW")} | {_fmt(_m(val.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered RMSE | {_fmt(_m(prod_val.get("delivered_power"), "rmse"), 2, False, " kW")} | {_fmt(_m(val.get("delivered_power"), "rmse"), 2, False, " kW")} |
| Delivered bias | {_fmt(_m(prod_val.get("delivered_power"), "bias"), 2, True, " kW")} | {_fmt(_m(val.get("delivered_power"), "bias"), 2, True, " kW")} |
| Skill vs persistence | {_fmt(_m(prod_val.get("delivered_power"), "skill_vs_persistence") or PRODUCTION["val_skill"], 3)} | {_fmt(_m(val.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Stopped/derated MAE | {_fmt(_m(prod_val.get("stopped_derated"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("stopped_derated"), "mae"), 2, False, " kW")} |
| Stopped-only MAE | {_fmt(_m(prod_val.get("stopped"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("stopped"), "mae"), 2, False, " kW")} |
| Derated-only MAE | {_fmt(_m(prod_val.get("derated"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("derated"), "mae"), 2, False, " kW")} |
| Normal-production MAE | {_fmt(_m(prod_val.get("normal_production"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("normal_production"), "mae"), 2, False, " kW")} |
| Stage 1 MAE | {_fmt(_m(val.get("stage1_power"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("stage1_power"), "mae"), 2, False, " kW")} |
| Stage 1 bias | {_fmt(_m(val.get("stage1_power"), "bias"), 2, True, " kW")} | {_fmt(_m(val.get("stage1_power"), "bias"), 2, True, " kW")} |
| Stage 2 feature count | 43 | {n_features} |

Predicted delivered range (validation): {val_range}.

### Test 2024, turbine 2

| Metric | Production (`p_stopped_or_derated_next`) | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | {_fmt(_m(prod_test.get("delivered_power"), "mae") or PRODUCTION["test_mae"], 2, False, " kW")} | {_fmt(_m(test.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered RMSE | {_fmt(_m(prod_test.get("delivered_power"), "rmse"), 2, False, " kW")} | {_fmt(_m(test.get("delivered_power"), "rmse"), 2, False, " kW")} |
| Delivered bias | {_fmt(_m(prod_test.get("delivered_power"), "bias") or PRODUCTION["test_bias"], 2, True, " kW")} | {_fmt(_m(test.get("delivered_power"), "bias"), 2, True, " kW")} |
| Skill vs persistence | {_fmt(_m(prod_test.get("delivered_power"), "skill_vs_persistence") or PRODUCTION["test_skill"], 3)} | {_fmt(_m(test.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Stopped/derated MAE | {_fmt(_m(prod_test.get("stopped_derated"), "mae") or PRODUCTION["stopped_mae"], 2, False, " kW")} | {_fmt(_m(test.get("stopped_derated"), "mae"), 2, False, " kW")} |
| Stopped-only MAE | {_fmt(_m(prod_test.get("stopped"), "mae") or PRODUCTION["stopped_only_mae"], 2, False, " kW")} | {_fmt(_m(test.get("stopped"), "mae"), 2, False, " kW")} |
| Derated-only MAE | {_fmt(_m(prod_test.get("derated"), "mae") or PRODUCTION["derated_only_mae"], 2, False, " kW")} | {_fmt(_m(test.get("derated"), "mae"), 2, False, " kW")} |
| Normal-production MAE | {_fmt(_m(prod_test.get("normal_production"), "mae") or PRODUCTION["normal_mae"], 2, False, " kW")} | {_fmt(_m(test.get("normal_production"), "mae"), 2, False, " kW")} |
| Stage 1 MAE | {_fmt(_m(test.get("stage1_power"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("stage1_power"), "mae"), 2, False, " kW")} |
| Stage 1 bias | {_fmt(_m(test.get("stage1_power"), "bias"), 2, True, " kW")} | {_fmt(_m(test.get("stage1_power"), "bias"), 2, True, " kW")} |
| Stage 2 feature count | 43 | {n_features} |

Predicted delivered range (test): {test_range}.
Predicted correction (test): mean {_fmt(_m(pred_hist, "mean"), 4)}, share > 1 {_fmt(_m(pred_hist, "share_gt_1"), 4)}, share at 1.25 {_fmt(_m(pred_hist, "share_eq_ratio_max"), 4)}.

Validation delivered MAE improved: **{val_mae_flag(_m(val.get("delivered_power"), "mae"))}**.
Test delivered MAE improved: **{test_mae_flag(_m(test.get("delivered_power"), "mae"))}**.
Derated-only MAE improved (test): **{better(_m(test.get("derated"), "mae"), _m(prod_test.get("derated"), "mae") or PRODUCTION["derated_only_mae"])}**.
Stopped-only MAE improved (test): **{better(_m(test.get("stopped"), "mae"), _m(prod_test.get("stopped"), "mae") or PRODUCTION["stopped_only_mae"])}**.
Normal-production test MAE: production {_fmt(_m(prod_test.get("normal_production"), "mae") or PRODUCTION["normal_mae"], 2, False, " kW")} → {_fmt(_m(test.get("normal_production"), "mae"), 2, False, " kW")}.
Derated recall vs combined 0.474: **{better_recall(_m((clf_report.get("val") or {}).get("derated"), "recall"), PRODUCTION["combined_derated_recall"])}**.
Stopped recall vs combined 0.891: **{better_recall(_m((clf_report.get("val") or {}).get("stopped"), "recall"), PRODUCTION["combined_stopped_recall"])}**.

## Stage 1 (unchanged)

Test, turbine 2, 2024:

{_ws_table(test.get("stage1_by_ws_bin") or dict())}

## Decision notes

{chr(10).join(f"- {item}" for item in decision["reasons"])}

## Final production configuration

{"RMSE stage 1 depth 5, unweighted, monotone `ws_capped`. Quantile stage 2 depth 6 with `p_normal_next`, `p_stopped_next`, and `p_derated_next`. No combined binary probability. No NESO. No gated blender. Caps 1.25 / 2150 kW. Seed 42." if decision["accepted"] else "Unchanged: RMSE stage 1 depth 5, unweighted, monotone `ws_capped`. Quantile stage 2 depth 6 with `p_stopped_or_derated_next` only. No NESO. No gated blender. No derate-only probability. Caps 1.25 / 2150 kW. Seed 42."}

## Saved artefacts

- `models/multiclass_outage_clf.joblib`
- `data/prep/p_multiclass_outage_next.parquet`
- `output/multiclass_outage_classifier/`
- `output/multiclass_outage_classifier.md`
- `output_multiclass_outage_classifier.md`
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    ROOT_REPORT_PATH.write_text(md, encoding="utf-8")
    (RUN_DIR / "multiclass_outage_classifier.md").write_text(md, encoding="utf-8")
    log.info("wrote %s and %s", REPORT_PATH, ROOT_REPORT_PATH)


def _configure() -> None:
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=RUN_NAME)
    SETTINGS.neso_features = list(NESO_PRESET_NONE)
    SETTINGS.stage2_extra_features = list(PROB_COLS)
    SETTINGS.use_stage1_calibrator = False
    SETTINGS.gated_correction = False
    SETTINGS.stage1_sample_weight = False
    save_inference_config(
        stage1_calibrator=False,
        outage_prob_feature=False,
        derate_prob_feature=False,
        multiclass_outage_feature=True,
        gated_correction=False,
        stage1_sample_weight=False,
        neso_preset="none",
        neso_features=[],
        stage2_extra_features=list(PROB_COLS),
        run_name=RUN_NAME,
    )


def run() -> int:
    setup_logging("run_multiclass_outage_classifier")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_production()
    prod = production_slices()
    (SNAPSHOT_DIR / "production_slices.json").write_text(json.dumps(prod, indent=2), encoding="utf-8")
    _configure()

    if run_features_stage2():
        raise RuntimeError("Stage 2 feature rebuild failed")
    if run_split_stage2():
        raise RuntimeError("Stage 2 split failed")
    if run_multiclass_clf():
        raise RuntimeError("Multiclass classifier training failed")
    if run_model_stage2():
        raise RuntimeError("Stage 2 training failed")
    if run_prediction():
        raise RuntimeError("Prediction failed")
    if run_evaluating():
        raise RuntimeError("Evaluation failed")

    save_run_specific()
    eval_report = json.loads((RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    clf_report = json.loads(MULTI_REPORT.read_text(encoding="utf-8")) if MULTI_REPORT.exists() else {}
    s2_report = json.loads((PREP_DIR / "model_report_stage2.json").read_text(encoding="utf-8"))
    (RUN_DIR / "features.json").write_text(
        json.dumps(
            {
                "stage2_features": s2_report.get("model_features"),
                "multiclass_features": clf_report.get("features"),
                "replaced": OUTAGE_PROB,
                "added": PROB_COLS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    decision = decide(eval_report, clf_report)
    (RUN_DIR / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    comparison = {
        "production_baseline": PRODUCTION,
        "multiclass_replacement": {
            "val_mae": _m((eval_report.get("val") or {}).get("delivered_power"), "mae"),
            "val_rmse": _m((eval_report.get("val") or {}).get("delivered_power"), "rmse"),
            "val_bias": _m((eval_report.get("val") or {}).get("delivered_power"), "bias"),
            "val_skill": _m((eval_report.get("val") or {}).get("delivered_power"), "skill_vs_persistence"),
            "test_mae": _m((eval_report.get("test") or {}).get("delivered_power"), "mae"),
            "test_rmse": _m((eval_report.get("test") or {}).get("delivered_power"), "rmse"),
            "test_bias": _m((eval_report.get("test") or {}).get("delivered_power"), "bias"),
            "test_skill": _m((eval_report.get("test") or {}).get("delivered_power"), "skill_vs_persistence"),
            "s1_mae": _m((eval_report.get("test") or {}).get("stage1_power"), "mae"),
            "s1_bias": _m((eval_report.get("test") or {}).get("stage1_power"), "bias"),
            "stopped_mae": _m((eval_report.get("test") or {}).get("stopped_derated"), "mae"),
            "stopped_only_mae": _m((eval_report.get("test") or {}).get("stopped"), "mae"),
            "derated_only_mae": _m((eval_report.get("test") or {}).get("derated"), "mae"),
            "normal_mae": _m((eval_report.get("test") or {}).get("normal_production"), "mae"),
            "n_stage2_features": len(s2_report.get("model_features") or []),
        },
        "decision": decision,
    }
    (RUN_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    write_report(eval_report, clf_report, s2_report, prod, decision)
    if decision["accepted"]:
        save_inference_config(multiclass_outage_feature=True, outage_prob_feature=False, run_name=RUN_NAME)
        log.info("multiclass outage classifier ACCEPTED; left as current stack")
    else:
        restore_production()
        SETTINGS.stage2_extra_features = [OUTAGE_PROB]
        log.info("multiclass outage classifier REJECTED; production stack restored")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
