"""Retrain on all turbines 2016–2022 / val 2023, then rerun the multiclass experiment.

Train: turbines 1–6, years 2016–2022.
Validation: turbines 1–6, year 2023.
Test: turbine 2, year 2024.

Stage 1 is retrained so 2016–2017 and turbine 4 get proper OOF available-power
predictions. An expanded binary-outage baseline is fit first. The multiclass
replacement is accepted only if validation delivered MAE improves by at least
0.15 kW against that expanded baseline. The expanded split is kept either way.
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
from src.data_preprocessing import DEFAULT_EXCLUDE_TEST, PREP_DIR
from src.data_splitting_stage1 import run as run_split_stage1
from src.data_splitting_stage2 import run as run_split_stage2
from src.evaluating import _split_report, run as run_evaluating
from src.features_engineering_stage1 import FEATURES_PATH, run as run_features_stage1
from src.features_engineering_stage2 import run as run_features_stage2
from src.inference_config import INFERENCE_CONFIG_PATH, save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import run as run_model_stage1
from src.modelling_stage2 import run as run_model_stage2
from src.multiclass_outage_classifier import CLF_PATH as MULTI_CLF_PATH
from src.multiclass_outage_classifier import PROB_COLS, PROBA_TABLE_PATH
from src.multiclass_outage_classifier import REPORT_PATH as MULTI_REPORT
from src.multiclass_outage_classifier import run as run_multiclass_clf
from src.outage_classifier import CLF_PATH as OUTAGE_CLF_PATH
from src.outage_classifier import PROB_COL as OUTAGE_PROB
from src.outage_classifier import REPORT_PATH as OUTAGE_REPORT
from src.outage_classifier import run as run_outage_clf
from src.prediction import run as run_prediction
from src.run_multiclass_outage_classifier import (
    TEST_MATERIAL_WORSE,
    VAL_IMPROVE_MIN,
    _clf_block,
    _copy_if_exists,
    _fmt,
    _m,
    _pred_range,
    _ws_table,
    better,
    better_recall,
    decide,
    test_mae_flag,
    val_mae_flag,
)
from src.run_multiclass_outage_classifier import PRODUCTION as DECISION_PRODUCTION

log = logging.getLogger("run_expanded_split_multiclass")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RUN_NAME = "expanded_split_multiclass"
RUN_DIR = OUTPUT_DIR / RUN_NAME
OLD_SNAPSHOT = RUN_DIR / "old_restricted_snapshot"
BASELINE_DIR = RUN_DIR / "expanded_baseline"
MULTI_DIR = RUN_DIR / "multiclass"
REPORT_PATH = OUTPUT_DIR / "expanded_split_multiclass.md"
ROOT_MULTI_REPORT = ROOT / "output_multiclass_outage_classifier.md"
RESTRICTED = {
    "val_mae": 34.21,
    "test_mae": 34.85,
    "test_skill": 0.646,
    "stopped_mae": 120.42,
    "stopped_only_mae": 65.14,
    "derated_only_mae": 596.64,
    "normal_mae": 34.15,
}

PREP_CORE = (
    "features.parquet",
    "feature_report_stage1.json",
    "power_curve_train.parquet",
    "power_available.parquet",
    "power_available_raw.parquet",
    "model_report_stage1.json",
    "stage1_train.parquet",
    "stage1_val.parquet",
    "stage1_test.parquet",
    "features_stage2.parquet",
    "stage2_train.parquet",
    "stage2_val.parquet",
    "stage2_test.parquet",
    "model_report_stage2.json",
    "outage_classifier_report.json",
)
MODEL_CORE = (
    "stage1_model.joblib",
    "stage1_model.cbm",
    "stage2_model.joblib",
    "stage2_model.cbm",
    "outage_clf.joblib",
    "outage_clf.cbm",
    "inference_config.json",
)
RESULT_CORE = (
    "evaluation.json",
    "forecast_val.parquet",
    "forecast_test.parquet",
    "stage1_val_predictions.parquet",
    "stage1_test_predictions.parquet",
)


def _copy_tree(names: tuple[str, ...], src_root: Path, dest_root: Path) -> None:
    for name in names:
        _copy_if_exists(src_root / name, dest_root / name)


def snapshot(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    _copy_tree(PREP_CORE, PREP_DIR, dest / "prep")
    _copy_tree(MODEL_CORE, MODELS_DIR, dest / "models")
    _copy_tree(RESULT_CORE, RESULTS_DIR, dest / "results")
    log.info("snapshotted artefacts to %s", dest)


def restore(src: Path) -> None:
    _copy_tree(PREP_CORE, src / "prep", PREP_DIR)
    _copy_tree(MODEL_CORE, src / "models", MODELS_DIR)
    _copy_tree(RESULT_CORE, src / "results", RESULTS_DIR)
    _copy_if_exists(src / "models" / "inference_config.json", INFERENCE_CONFIG_PATH)
    log.info("restored artefacts from %s", src)


def _configure(run_name: str, extras: list[str], *, multiclass: bool) -> None:
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=run_name)
    SETTINGS.neso_features = list(NESO_PRESET_NONE)
    SETTINGS.stage2_extra_features = list(extras)
    SETTINGS.use_stage1_calibrator = False
    SETTINGS.gated_correction = False
    SETTINGS.stage1_sample_weight = False
    save_inference_config(
        stage1_calibrator=False,
        outage_prob_feature=not multiclass,
        derate_prob_feature=False,
        multiclass_outage_feature=multiclass,
        gated_correction=False,
        stage1_sample_weight=False,
        neso_preset="none",
        neso_features=[],
        stage2_extra_features=list(extras),
        run_name=run_name,
    )


def _summarise(eval_report: dict) -> dict:
    val = eval_report.get("val") or {}
    test = eval_report.get("test") or {}
    return {
        "val_mae": _m(val.get("delivered_power"), "mae"),
        "val_rmse": _m(val.get("delivered_power"), "rmse"),
        "val_bias": _m(val.get("delivered_power"), "bias"),
        "val_skill": _m(val.get("delivered_power"), "skill_vs_persistence"),
        "val_stopped_mae": _m(val.get("stopped_derated"), "mae"),
        "val_stopped_only_mae": _m(val.get("stopped"), "mae"),
        "val_derated_mae": _m(val.get("derated"), "mae"),
        "val_normal_mae": _m(val.get("normal_production"), "mae"),
        "test_mae": _m(test.get("delivered_power"), "mae"),
        "test_rmse": _m(test.get("delivered_power"), "rmse"),
        "test_bias": _m(test.get("delivered_power"), "bias"),
        "test_skill": _m(test.get("delivered_power"), "skill_vs_persistence"),
        "s1_mae": _m(test.get("stage1_power"), "mae"),
        "s1_bias": _m(test.get("stage1_power"), "bias"),
        "stopped_mae": _m(test.get("stopped_derated"), "mae"),
        "stopped_only_mae": _m(test.get("stopped"), "mae"),
        "derated_only_mae": _m(test.get("derated"), "mae"),
        "normal_mae": _m(test.get("normal_production"), "mae"),
    }


def _set_decision_baseline(summary: dict, outage_report: dict) -> None:
    DECISION_PRODUCTION.clear()
    DECISION_PRODUCTION.update(
        {
            "val_mae": summary["val_mae"],
            "val_skill": summary["val_skill"],
            "test_mae": summary["test_mae"],
            "test_skill": summary["test_skill"],
            "test_bias": summary["test_bias"],
            "s1_mae": summary["s1_mae"],
            "s1_bias": summary["s1_bias"],
            "stopped_mae": summary["stopped_mae"],
            "stopped_only_mae": summary["stopped_only_mae"],
            "derated_only_mae": summary["derated_only_mae"],
            "normal_mae": summary["normal_mae"],
            "combined_derated_recall": outage_report.get("val_recall_derated"),
            "combined_stopped_recall": outage_report.get("val_recall_stopped"),
        }
    )


def _split_counts() -> dict:
    out = {}
    for stage in ("stage1", "stage2"):
        out[stage] = {}
        for split in ("train", "val", "test"):
            path = PREP_DIR / f"{stage}_{split}.parquet"
            if not path.exists():
                continue
            frame = pl.read_parquet(path)
            turbines = []
            if "turbine_id" in frame.columns:
                turbines = sorted(frame.get_column("turbine_id").cast(pl.Utf8).unique().to_list())
            years = []
            if "timestamp" in frame.columns:
                years = sorted(frame.get_column("timestamp").dt.year().unique().to_list())
            out[stage][split] = {"rows": frame.height, "turbines": turbines, "years": years}
    return out


def write_report(
    baseline_eval: dict,
    multi_eval: dict,
    outage_report: dict,
    clf_report: dict,
    s2_report: dict,
    baseline_summary: dict,
    multi_summary: dict,
    counts: dict,
    decision: dict,
) -> None:
    val = multi_eval.get("val") or {}
    test = multi_eval.get("test") or {}
    bval = baseline_eval.get("val") or {}
    btest = baseline_eval.get("test") or {}
    verdict = "ACCEPTED" if decision["accepted"] else "REJECTED"
    n_features = len(s2_report.get("model_features") or [])
    pred_hist = test.get("predicted_correction") or {}
    s1_counts = counts.get("stage1") or {}
    s2_counts = counts.get("stage2") or {}
    keep = (
        "Keep the expanded split and the multiclass stage 2 probabilities."
        if decision["accepted"]
        else "Keep the expanded split. Restore quantile stage 2 with `p_stopped_or_derated_next` only."
    )
    md = f"""# Expanded split + multiclass outage classifier

**What changed.** Train and validation now use **all six turbines** and **2016–2022 / 2023**. Test is still turbine 2, 2024. Stage 1 was retrained with OOF available power on the expanded training window. The latest experiment — replacing `p_stopped_or_derated_next` with `p_normal_next`, `p_stopped_next`, and `p_derated_next` — was rerun on that data.

**Split.**
- Train: turbines 1–6, 2016–2022.
- Validation: turbines 1–6, 2023.
- Test: turbine 2, 2024.
- Stage 1 train {s1_counts.get("train", {})}
- Stage 2 train {s2_counts.get("train", {})}

**Classifier target.** `class_next`: stopped / derated / normal from the target-time event state. Origin-time features only.

**Decision: {verdict}.** {keep} Selection used validation 2023 delivered MAE on the **expanded** binary baseline, not the old restricted-split production numbers. Threshold {VAL_IMPROVE_MIN} kW.

## Restricted vs expanded binary vs multiclass

| Metric | Restricted production | Expanded binary baseline | Expanded + multiclass |
|---|---:|---:|---:|
| Delivered validation MAE | {_fmt(RESTRICTED["val_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("val_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("val_mae"), 2, False, " kW")} |
| Delivered test MAE | {_fmt(RESTRICTED["test_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("test_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("test_mae"), 2, False, " kW")} |
| Delivered test skill | {_fmt(RESTRICTED["test_skill"], 3)} | {_fmt(baseline_summary.get("test_skill"), 3)} | {_fmt(multi_summary.get("test_skill"), 3)} |
| Delivered test bias | — | {_fmt(baseline_summary.get("test_bias"), 2, True, " kW")} | {_fmt(multi_summary.get("test_bias"), 2, True, " kW")} |
| Stopped/derated test MAE | {_fmt(RESTRICTED["stopped_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("stopped_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("stopped_mae"), 2, False, " kW")} |
| Stopped-only test MAE | {_fmt(RESTRICTED["stopped_only_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("stopped_only_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("stopped_only_mae"), 2, False, " kW")} |
| Derated-only test MAE | {_fmt(RESTRICTED["derated_only_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("derated_only_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("derated_only_mae"), 2, False, " kW")} |
| Normal-production test MAE | {_fmt(RESTRICTED["normal_mae"], 2, False, " kW")} | {_fmt(baseline_summary.get("normal_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("normal_mae"), 2, False, " kW")} |
| Stage 1 test MAE | 44.07 kW | {_fmt(baseline_summary.get("s1_mae"), 2, False, " kW")} | {_fmt(multi_summary.get("s1_mae"), 2, False, " kW")} |
| Stage 1 test bias | +16.86 kW | {_fmt(baseline_summary.get("s1_bias"), 2, True, " kW")} | {_fmt(multi_summary.get("s1_bias"), 2, True, " kW")} |
| Stage 2 features | 43 | 43 | {n_features} |

## Expanded binary outage classifier

- Validation PR-AUC: {outage_report.get("val_pr_auc")}
- Validation Brier: {outage_report.get("val_brier")}
- Threshold: {outage_report.get("selected_threshold")}
- Validation F1 / precision / recall: {(outage_report.get("selected_val_metrics") or {}).get("f1")} / {(outage_report.get("selected_val_metrics") or {}).get("precision")} / {(outage_report.get("selected_val_metrics") or {}).get("recall")}
- Stopped recall: {outage_report.get("val_recall_stopped")}
- Derated recall: {outage_report.get("val_recall_derated")}

## Multiclass classifier

- Best iteration: {clf_report.get("best_iteration")}
- Class counts: {clf_report.get("class_counts")}

{_clf_block("Validation 2023", clf_report.get("val") or dict())}

{_clf_block("Test 2024, turbine 2", clf_report.get("test") or dict())}

## Expanded two-stage pipeline (multiclass vs expanded binary)

### Validation 2023

| Metric | Expanded binary | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | {_fmt(_m(bval.get("delivered_power"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered RMSE | {_fmt(_m(bval.get("delivered_power"), "rmse"), 2, False, " kW")} | {_fmt(_m(val.get("delivered_power"), "rmse"), 2, False, " kW")} |
| Delivered bias | {_fmt(_m(bval.get("delivered_power"), "bias"), 2, True, " kW")} | {_fmt(_m(val.get("delivered_power"), "bias"), 2, True, " kW")} |
| Skill vs persistence | {_fmt(_m(bval.get("delivered_power"), "skill_vs_persistence"), 3)} | {_fmt(_m(val.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Stopped/derated MAE | {_fmt(_m(bval.get("stopped_derated"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("stopped_derated"), "mae"), 2, False, " kW")} |
| Stopped-only MAE | {_fmt(_m(bval.get("stopped"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("stopped"), "mae"), 2, False, " kW")} |
| Derated-only MAE | {_fmt(_m(bval.get("derated"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("derated"), "mae"), 2, False, " kW")} |
| Normal-production MAE | {_fmt(_m(bval.get("normal_production"), "mae"), 2, False, " kW")} | {_fmt(_m(val.get("normal_production"), "mae"), 2, False, " kW")} |

Predicted delivered range (validation): {_pred_range(MULTI_DIR / "forecast_val.parquet")}.

### Test 2024, turbine 2

| Metric | Expanded binary | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | {_fmt(_m(btest.get("delivered_power"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered RMSE | {_fmt(_m(btest.get("delivered_power"), "rmse"), 2, False, " kW")} | {_fmt(_m(test.get("delivered_power"), "rmse"), 2, False, " kW")} |
| Delivered bias | {_fmt(_m(btest.get("delivered_power"), "bias"), 2, True, " kW")} | {_fmt(_m(test.get("delivered_power"), "bias"), 2, True, " kW")} |
| Skill vs persistence | {_fmt(_m(btest.get("delivered_power"), "skill_vs_persistence"), 3)} | {_fmt(_m(test.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Stopped/derated MAE | {_fmt(_m(btest.get("stopped_derated"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("stopped_derated"), "mae"), 2, False, " kW")} |
| Stopped-only MAE | {_fmt(_m(btest.get("stopped"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("stopped"), "mae"), 2, False, " kW")} |
| Derated-only MAE | {_fmt(_m(btest.get("derated"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("derated"), "mae"), 2, False, " kW")} |
| Normal-production MAE | {_fmt(_m(btest.get("normal_production"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("normal_production"), "mae"), 2, False, " kW")} |

Predicted delivered range (test): {_pred_range(MULTI_DIR / "forecast_test.parquet")}.
Predicted correction (test): mean {_fmt(_m(pred_hist, "mean"), 4)}, share > 1 {_fmt(_m(pred_hist, "share_gt_1"), 4)}, share at 1.25 {_fmt(_m(pred_hist, "share_eq_ratio_max"), 4)}.

Validation delivered MAE improved vs expanded binary: **{val_mae_flag(_m(val.get("delivered_power"), "mae"))}**.
Test delivered MAE improved vs expanded binary: **{test_mae_flag(_m(test.get("delivered_power"), "mae"))}**.
Derated-only test MAE improved: **{better(multi_summary.get("derated_only_mae"), baseline_summary.get("derated_only_mae"))}**.
Stopped-only test MAE improved: **{better(multi_summary.get("stopped_only_mae"), baseline_summary.get("stopped_only_mae"))}**.
Derated recall vs expanded binary {DECISION_PRODUCTION.get("combined_derated_recall")}: **{better_recall(_m((clf_report.get("val") or {}).get("derated"), "recall"), DECISION_PRODUCTION.get("combined_derated_recall"))}**.
Stopped recall vs expanded binary {DECISION_PRODUCTION.get("combined_stopped_recall")}: **{better_recall(_m((clf_report.get("val") or {}).get("stopped"), "recall"), DECISION_PRODUCTION.get("combined_stopped_recall"))}**.

## Stage 1 (retrained on expanded data)

Test, turbine 2, 2024:

{_ws_table(test.get("stage1_by_ws_bin") or dict())}

## Decision notes

{chr(10).join(f"- {item}" for item in decision["reasons"])}

## Final production configuration

{"RMSE stage 1 depth 5, unweighted, monotone `ws_capped`, trained on turbines 1–6 and 2016–2022. Quantile stage 2 depth 6 with `p_normal_next`, `p_stopped_next`, and `p_derated_next`. Validation on all turbines 2023. Test turbine 2, 2024. No NESO. No gated blender. Caps 1.25 / 2150 kW. Seed 42." if decision["accepted"] else "RMSE stage 1 depth 5, unweighted, monotone `ws_capped`, trained on turbines 1–6 and 2016–2022. Quantile stage 2 depth 6 with `p_stopped_or_derated_next` only. Validation on all turbines 2023. Test turbine 2, 2024. No NESO. No gated blender. Caps 1.25 / 2150 kW. Seed 42."}

## Saved artefacts

- `output/expanded_split_multiclass/`
- `output/expanded_split_multiclass.md`
- `output_multiclass_outage_classifier.md`
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    ROOT_MULTI_REPORT.write_text(md, encoding="utf-8")
    (RUN_DIR / "expanded_split_multiclass.md").write_text(md, encoding="utf-8")
    log.info("wrote %s and %s", REPORT_PATH, ROOT_MULTI_REPORT)


def _fail_restore(message: str) -> int:
    log.error(message)
    restore(OLD_SNAPSHOT)
    SETTINGS.stage2_extra_features = [OUTAGE_PROB]
    return 1


def run() -> int:
    setup_logging("run_expanded_split_multiclass")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    snapshot(OLD_SNAPSHOT)
    _configure("expanded_binary_baseline", [OUTAGE_PROB], multiclass=False)

    if run_features_stage1(exclude_years=()):
        return _fail_restore("Stage 1 feature rebuild failed")
    if run_split_stage1(exclude_years=(), exclude_train=(), exclude_test=DEFAULT_EXCLUDE_TEST):
        return _fail_restore("Stage 1 split failed")
    if run_model_stage1():
        return _fail_restore("Stage 1 training failed")
    if run_features_stage2():
        return _fail_restore("Stage 2 feature rebuild failed")
    if run_split_stage2(exclude_years=(), exclude_train=(), exclude_test=DEFAULT_EXCLUDE_TEST):
        return _fail_restore("Stage 2 split failed")
    if run_outage_clf():
        return _fail_restore("Binary outage classifier failed")
    if run_model_stage2():
        return _fail_restore("Expanded baseline stage 2 training failed")
    if run_prediction():
        return _fail_restore("Expanded baseline prediction failed")
    if run_evaluating():
        return _fail_restore("Expanded baseline evaluation failed")

    snapshot(BASELINE_DIR)
    counts = _split_counts()
    (RUN_DIR / "split_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    baseline_eval = json.loads((RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    outage_report = json.loads(OUTAGE_REPORT.read_text(encoding="utf-8")) if OUTAGE_REPORT.exists() else {}
    baseline_summary = _summarise(baseline_eval)
    _set_decision_baseline(baseline_summary, outage_report)
    (BASELINE_DIR / "summary.json").write_text(json.dumps(baseline_summary, indent=2), encoding="utf-8")
    log.info("expanded binary baseline val MAE=%s test MAE=%s", baseline_summary.get("val_mae"), baseline_summary.get("test_mae"))

    _configure("expanded_multiclass", list(PROB_COLS), multiclass=True)
    if run_split_stage2(exclude_years=(), exclude_train=(), exclude_test=DEFAULT_EXCLUDE_TEST):
        return _fail_restore("Stage 2 resplit before multiclass failed")
    if run_multiclass_clf():
        restore(BASELINE_DIR)
        log.error("Multiclass training failed; expanded binary baseline restored")
        return 1
    if run_model_stage2():
        restore(BASELINE_DIR)
        log.error("Multiclass stage 2 training failed; expanded binary baseline restored")
        return 1
    if run_prediction() or run_evaluating():
        restore(BASELINE_DIR)
        log.error("Multiclass evaluation failed; expanded binary baseline restored")
        return 1

    snapshot(MULTI_DIR)
    _copy_if_exists(MULTI_CLF_PATH, MULTI_DIR / "multiclass_outage_clf.joblib")
    _copy_if_exists(MODELS_DIR / "multiclass_outage_clf.cbm", MULTI_DIR / "multiclass_outage_clf.cbm")
    _copy_if_exists(MULTI_REPORT, MULTI_DIR / "multiclass_outage_classifier_report.json")
    _copy_if_exists(PROBA_TABLE_PATH, MULTI_DIR / "p_multiclass_outage_next.parquet")

    multi_eval = json.loads((RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    clf_report = json.loads(MULTI_REPORT.read_text(encoding="utf-8")) if MULTI_REPORT.exists() else {}
    s2_report = json.loads((PREP_DIR / "model_report_stage2.json").read_text(encoding="utf-8"))
    multi_summary = _summarise(multi_eval)
    decision = decide(multi_eval, clf_report)
    (RUN_DIR / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    comparison = {
        "restricted_production": RESTRICTED,
        "expanded_binary_baseline": baseline_summary,
        "expanded_multiclass": multi_summary,
        "decision": decision,
        "split_counts": counts,
    }
    (RUN_DIR / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    write_report(
        baseline_eval,
        multi_eval,
        outage_report,
        clf_report,
        s2_report,
        baseline_summary,
        multi_summary,
        counts,
        decision,
    )
    if decision["accepted"]:
        save_inference_config(multiclass_outage_feature=True, outage_prob_feature=False, run_name=RUN_NAME)
        log.info("multiclass ACCEPTED on expanded split")
    else:
        restore(BASELINE_DIR)
        SETTINGS.stage2_extra_features = [OUTAGE_PROB]
        save_inference_config(
            outage_prob_feature=True,
            multiclass_outage_feature=False,
            stage2_extra_features=[OUTAGE_PROB],
            run_name="expanded_binary_baseline",
        )
        log.info("multiclass REJECTED; expanded binary baseline kept as production")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
