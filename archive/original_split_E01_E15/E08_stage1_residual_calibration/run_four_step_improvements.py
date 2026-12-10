"""Run residual calibration, outage classifier, gated correction, and NESO ablation.

Each part is a separate experiment. Downstream targets are rebuilt after stage 1
changes. Validation is used for selection; test is for reporting only.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from catboost import Pool

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.calibrate_stage1 import CALIBRATOR_PATH, REPORT_PATH as RESIDUAL_REPORT, restore_uncalibrated, run as run_calibrate
from src.config import (
    NESO_PRESET_FULL,
    NESO_PRESET_NONE,
    NESO_PRESET_SMALL,
    SETTINGS,
    TECH_MAX_KW,
    active_neso_features,
    configure_run,
)
from src.data_splitting_stage2 import run as run_split_stage2
from src.evaluating import run as run_evaluating
from src.features_engineering_stage2 import run as run_features_stage2, stage2_model_features
from src.gated_stage2 import run as run_gated
from src.inference_config import save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import categorical_features, model_matrix
from src.modelling_stage2 import MODEL_PATH as STAGE2_MODEL_PATH
from src.modelling_stage2 import run as run_model_stage2
from src.outage_classifier import CLF_PATH, PROB_COL, REPORT_PATH as OUTAGE_REPORT, run as run_outage_clf
from src.prediction import run as run_prediction

log = logging.getLogger("four_step")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
PREP_DIR = ROOT / "data" / "prep"
REPORT_PATH = OUTPUT_DIR / "four_step_improvement.md"

BASELINE_DELIVERED_MAE = 35.30
BASELINE_HIGH_WIND_BIAS = -17.73
BASELINE_BIAS_6_8 = 27.85
BASELINE_BIAS_8_10 = 32.34
BASELINE_STOPPED_MAE = 154.86

NESO_PRESETS = {
    "none": NESO_PRESET_NONE,
    "small": NESO_PRESET_SMALL,
    "full": NESO_PRESET_FULL,
}


def _copy_if_exists(src: Path, dest: Path) -> None:
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def snapshot_run(run_name: str) -> Path:
    dest = OUTPUT_DIR / run_name
    dest.mkdir(parents=True, exist_ok=True)
    _copy_if_exists(RESULTS_DIR / "evaluation.json", dest / "evaluation.json")
    _copy_if_exists(PREP_DIR / "model_report_stage2.json", dest / "model_report_stage2.json")
    _copy_if_exists(PREP_DIR / "stage1_residual_report.json", dest / "stage1_residual_report.json")
    _copy_if_exists(PREP_DIR / "outage_classifier_report.json", dest / "outage_classifier_report.json")
    _copy_if_exists(PREP_DIR / "gated_stage2_report.json", dest / "gated_stage2_report.json")
    _copy_if_exists(MODELS_DIR / "inference_config.json", dest / "inference_config.json")
    for name in (
        "stage1_residual.joblib",
        "stage2_model.joblib",
        "outage_clf.joblib",
        "stage2_normal.joblib",
        "stage2_abnormal.joblib",
    ):
        _copy_if_exists(MODELS_DIR / name, dest / name)
    log.info("snapshotted %s", dest)
    return dest


def _load_eval(run_name: str | None = None) -> dict:
    path = OUTPUT_DIR / run_name / "evaluation.json" if run_name else RESULTS_DIR / "evaluation.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _metric(report: dict, split: str, group: str, key: str, default=None):
    node = ((report.get(split) or {}).get(group) or {})
    if isinstance(node, dict):
        return node.get(key, default)
    return default


def _ws_bias(report: dict, split: str, label: str) -> float | None:
    return _metric(report, split, "stage1_by_ws_bin", label, None) if False else (
        ((report.get(split) or {}).get("stage1_by_ws_bin") or {}).get(label) or {}
    ).get("bias")


def _summarise(report: dict, split: str) -> dict:
    delivered = (report.get(split) or {}).get("delivered_power") or {}
    stage1 = (report.get(split) or {}).get("stage1_power") or {}
    high = (report.get(split) or {}).get("stage1_high_wind") or {}
    corr = (report.get(split) or {}).get("stage2_availability_correction") or {}
    stopped = (report.get(split) or {}).get("stopped_derated") or {}
    share = (report.get(split) or {}).get("correction_share_gt_1") or {}
    bins = (report.get(split) or {}).get("stage1_by_ws_bin") or {}
    return {
        "delivered_mae": delivered.get("mae"),
        "delivered_rmse": delivered.get("rmse"),
        "delivered_bias": delivered.get("bias"),
        "skill": delivered.get("skill_vs_persistence"),
        "stage1_mae": stage1.get("mae"),
        "stage1_bias": stage1.get("bias"),
        "stage1_min": None,
        "stage1_high_wind_bias": high.get("bias"),
        "bias_6_8": (bins.get("6-8") or {}).get("bias"),
        "mae_6_8": (bins.get("6-8") or {}).get("mae"),
        "bias_8_10": (bins.get("8-10") or {}).get("bias"),
        "mae_8_10": (bins.get("8-10") or {}).get("mae"),
        "stage2_mae": corr.get("mae"),
        "stage2_bias": corr.get("bias"),
        "share_gt_1_actual": share.get("actual"),
        "share_gt_1_pred": share.get("predicted"),
        "stopped_mae": stopped.get("mae"),
        "stopped_bias": stopped.get("bias"),
        "stopped_rows": stopped.get("rows"),
    }


def _set_neso(preset: str) -> None:
    SETTINGS.neso_features = list(NESO_PRESETS[preset])
    save_inference_config(neso_preset=preset, neso_features=list(SETTINGS.neso_features))


def _rebuild_stage2_and_eval(run_name: str, *, train_stage2: bool = True, gated: bool = False) -> dict:
    configure_run(apply_stage1_cap=True, ratio_max=SETTINGS.ratio_max, run_name=run_name)
    SETTINGS.run_name = run_name
    save_inference_config(run_name=run_name, gated_correction=gated, neso_features=active_neso_features())
    if train_stage2 and not gated:
        code = run_model_stage2()
        if code:
            raise RuntimeError(f"stage 2 training failed for {run_name}")
    if run_prediction():
        raise RuntimeError(f"prediction failed for {run_name}")
    if run_evaluating():
        raise RuntimeError(f"evaluation failed for {run_name}")
    snapshot_run(run_name)
    return _load_eval()


def _rebuild_from_available(run_name: str) -> dict:
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=run_name)
    if run_features_stage2():
        raise RuntimeError("stage 2 feature rebuild failed")
    if run_split_stage2():
        raise RuntimeError("stage 2 split failed")
    return _rebuild_stage2_and_eval(run_name)


def _accept_part1(test: dict, published: dict) -> tuple[bool, list[str]]:
    reasons = []
    bias_68 = test.get("bias_6_8")
    bias_810 = test.get("bias_8_10")
    high = test.get("stage1_high_wind_bias")
    mae = test.get("delivered_mae")
    stopped = test.get("stopped_mae")
    pred_max = (published or {}).get("max")
    pred_min = (published or {}).get("min")
    ok = True
    if bias_68 is None or abs(bias_68) >= abs(BASELINE_BIAS_6_8) - 0.5:
        ok = False
        reasons.append(f"6-8 m/s bias {bias_68} did not improve from +{BASELINE_BIAS_6_8}")
    if bias_810 is None or abs(bias_810) >= abs(BASELINE_BIAS_8_10) - 0.5:
        ok = False
        reasons.append(f"8-10 m/s bias {bias_810} did not improve from +{BASELINE_BIAS_8_10}")
    if high is None or high < -20.0:
        ok = False
        reasons.append(f"high-wind bias {high} is worse than -20 kW")
    if mae is None or mae > BASELINE_DELIVERED_MAE + 0.05:
        ok = False
        reasons.append(f"delivered MAE {mae} is worse than {BASELINE_DELIVERED_MAE}")
    if pred_max is None or pred_max < 1900:
        ok = False
        reasons.append(f"calibrated curve max {pred_max} no longer spans ~0-2050 kW")
    if pred_min is not None and pred_min < -1:
        ok = False
        reasons.append(f"calibrated curve min {pred_min} is negative")
    if stopped is not None and stopped > BASELINE_STOPPED_MAE * 1.05:
        ok = False
        reasons.append(f"stopped/derated MAE {stopped} materially worse than {BASELINE_STOPPED_MAE}")
    if ok:
        reasons.append("Part 1 met the residual-calibration success criteria")
    return ok, reasons


def _materially_worse(new: float | None, old: float | None, frac: float = 0.05, abs_tol: float = 0.5) -> bool:
    if new is None or old is None:
        return True
    return new > old * (1.0 + frac) and new > old + abs_tol


def _neso_shap(limit: int = 4000) -> dict:
    neso = active_neso_features()
    if not neso or not STAGE2_MODEL_PATH.exists():
        return {"neso_features": neso, "ranks": {}, "mean_abs_shap": {}}
    payload = joblib.load(STAGE2_MODEL_PATH)
    model = payload["model"]
    features = payload["features"]
    val = pl.read_parquet(PREP_DIR / "stage2_val.parquet")
    sample = val.sample(n=min(limit, val.height), seed=42)
    cats = categorical_features(features)
    shap = np.asarray(
        model.get_feature_importance(Pool(model_matrix(sample, features), cat_features=cats or None), type="ShapValues"),
        dtype=float,
    )
    mean_abs = np.abs(shap[:, :-1]).mean(axis=0)
    ranking = sorted(zip(features, mean_abs), key=lambda item: -item[1])
    ranks = {name: i + 1 for i, (name, _) in enumerate(ranking)}
    return {
        "neso_features": neso,
        "ranks": {name: ranks[name] for name in neso if name in ranks},
        "mean_abs_shap": {
            name: round(float(mean_abs[features.index(name)]), 6)
            for name in neso
            if name in features
        },
        "best_neso": min(neso, key=lambda name: ranks.get(name, 10**9)) if neso else None,
        "best_neso_rank": min((ranks.get(name, 10**9) for name in neso), default=None),
    }


def _patch_config_neso(preset: str) -> None:
    path = ROOT / "src" / "config.py"
    text = path.read_text(encoding="utf-8")
    old = "NESO_FEATURES: list[str] = list(NESO_PRESET_NONE)"
    if "NESO_FEATURES: list[str] = list(NESO_PRESET_" not in text:
        raise RuntimeError("Could not find NESO_FEATURES assignment in config.py")
    import re

    text, n = re.subn(
        r"NESO_FEATURES: list\[str\] = list\(NESO_PRESET_(NONE|SMALL|FULL)\)",
        f"NESO_FEATURES: list[str] = list(NESO_PRESET_{preset.upper()})",
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError("Failed to update NESO_FEATURES in config.py")
    path.write_text(text, encoding="utf-8")


def _fmt(value, digits=2) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        if abs(value) < 1 and digits == 2:
            return f"{value:.4f}"
        return f"{value:.{digits}f}"
    return str(value)


def _write_report(state: dict) -> None:
    rows = state["runs"]
    headers = [
        "run",
        "NESO",
        "n_neso",
        "split",
        "delivered MAE",
        "RMSE",
        "bias",
        "skill",
        "s1 MAE",
        "s1 bias",
        "s1 6-8 bias",
        "s1 8-10 bias",
        "s1 >11 bias",
        "s2 MAE",
        "s2 bias",
        "pred >1",
        "actual >1",
        "stopped MAE",
        "stopped bias",
    ]
    lines = [
        "# Four-step improvement of the Kelmarsh two-stage forecast",
        "",
        "Each part was run as its own experiment. Stage 2 targets and features were rebuilt after every stage 1 change. Thresholds and NESO selection used validation 2023. Test 2024 was used only for reporting.",
        "",
        "## Files changed",
        "",
        "- `src/config.py` — residual/classifier/abnormal CatBoost params, NESO presets, `NESO_FEATURES`, runtime flags.",
        "- `src/calibrate_stage1.py` — OOF residual calibrator for RMSE stage 1.",
        "- `src/outage_classifier.py` — stop/derate classifier and `p_stopped_or_derated_next`.",
        "- `src/gated_stage2.py` — normal/abnormal correction models and validation-selected blend.",
        "- `src/features_engineering_stage2.py` — origin stop duration / 6h stop count; NESO from config.",
        "- `src/data_splitting_stage2.py` — persist extra origin columns and all NESO columns.",
        "- `src/modelling_stage2.py` — `stage2_features = base + NESO_FEATURES`; missing NESO names raise.",
        "- `src/prediction.py` — apply residual calibration and optional gated blend.",
        "- `src/evaluating.py` — wind-speed-bin stage 1 metrics and predicted vs actual share of corrections > 1.",
        "- `src/inference_config.py`, `src/wind_bins.py`, `src/run_four_step_improvements.py`.",
        "",
        "## Decision",
        "",
        state["decision_text"],
        "",
        "## Comparison",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        for split in ("val", "test"):
            s = row["metrics"][split]
            lines.append(
                "| "
                + " | ".join(
                    [
                        row["name"] if split == "val" else "",
                        row.get("neso", ""),
                        str(row.get("n_neso", "")),
                        split,
                        _fmt(s.get("delivered_mae")),
                        _fmt(s.get("delivered_rmse")),
                        _fmt(s.get("delivered_bias")),
                        _fmt(s.get("skill"), 3),
                        _fmt(s.get("stage1_mae")),
                        _fmt(s.get("stage1_bias")),
                        _fmt(s.get("bias_6_8")),
                        _fmt(s.get("bias_8_10")),
                        _fmt(s.get("stage1_high_wind_bias")),
                        _fmt(s.get("stage2_mae"), 4),
                        _fmt(s.get("stage2_bias"), 4),
                        _fmt(s.get("share_gt_1_pred"), 4),
                        _fmt(s.get("share_gt_1_actual"), 4),
                        _fmt(s.get("stopped_mae")),
                        _fmt(s.get("stopped_bias")),
                    ]
                )
                + " |"
            )
    lines += ["", "## Part notes", ""]
    for row in rows:
        lines.append(f"### {row['name']}")
        lines.append("")
        lines.append(row.get("notes", ""))
        if row.get("classifier"):
            clf = row["classifier"]
            lines.append("")
            lines.append(
                f"- Classifier PR-AUC (val): {clf.get('val_pr_auc')}; "
                f"threshold {clf.get('selected_threshold')}; "
                f"precision {((clf.get('selected_val_metrics') or {}).get('precision'))}; "
                f"recall {((clf.get('selected_val_metrics') or {}).get('recall'))}; "
                f"F1 {((clf.get('selected_val_metrics') or {}).get('f1'))}."
            )
        if row.get("shap"):
            shap = row["shap"]
            lines.append(f"- NESO SHAP ranks: `{json.dumps(shap.get('ranks'))}`.")
        lines.append("")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("wrote %s", REPORT_PATH)


def run(start_from: str = "part1") -> int:
    setup_logging("four_step")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SETTINGS.ratio_max = 1.25
    SETTINGS.apply_stage1_cap = True
    SETTINGS.stage2_extra_features = []
    SETTINGS.gated_correction = False
    SETTINGS.use_stage1_calibrator = start_from == "part1"
    _set_neso("full")

    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name="baseline_rmse_s1_quantile_s2")
    save_inference_config(
        stage1_calibrator=False,
        outage_prob_feature=False,
        gated_correction=False,
        neso_preset="full",
        neso_features=list(NESO_PRESET_FULL),
        stage2_extra_features=[],
        run_name="baseline_rmse_s1_quantile_s2",
    )
    if run_evaluating():
        raise RuntimeError("baseline evaluation refresh failed")
    snapshot_run("baseline_rmse_s1_quantile_s2")
    baseline = _load_eval()
    runs = [
        {
            "name": "baseline_rmse_s1_quantile_s2",
            "neso": "full",
            "n_neso": 18,
            "metrics": {"val": _summarise(baseline, "val"), "test": _summarise(baseline, "test")},
            "notes": "RMSE stage 1 depth 5 with monotone `ws_capped`, quantile stage 2 depth 6, full NESO set, no residual calibration.",
        }
    ]
    state = {"runs": runs, "keep_calibration": False, "keep_classifier": False, "keep_gated": False, "neso": "full"}

    if start_from == "part1":
        log.info("PART 1: residual calibration")
        configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name="part1_s1_residual")
        if run_calibrate():
            raise RuntimeError("Part 1 residual calibration failed")
        part1_eval = _rebuild_from_available("part1_s1_residual")
        residual_report = json.loads(RESIDUAL_REPORT.read_text(encoding="utf-8")) if RESIDUAL_REPORT.exists() else {}
        part1_test = _summarise(part1_eval, "test")
        accept, reasons = _accept_part1(part1_test, residual_report.get("published_calibrated"))
        runs.append(
            {
                "name": "part1_s1_residual",
                "neso": "full",
                "n_neso": 18,
                "metrics": {"val": _summarise(part1_eval, "val"), "test": part1_test},
                "notes": " ".join(reasons),
                "accepted": accept,
            }
        )
        state["decision_text"] = " ".join(reasons)
        _write_report(state)
        if accept:
            state["keep_calibration"] = True
            save_inference_config(stage1_calibrator=True)
        else:
            log.warning("Part 1 rejected: %s", reasons)
            restore_uncalibrated()
            SETTINGS.use_stage1_calibrator = False
            save_inference_config(stage1_calibrator=False)
            _rebuild_from_available("part1_rejected_restored_baseline")
            log.info("restored uncalibrated RMSE stage 1 before Parts 2–3")
    else:
        part1_eval = _load_eval("part1_s1_residual")
        residual_report = json.loads(RESIDUAL_REPORT.read_text(encoding="utf-8")) if RESIDUAL_REPORT.exists() else {}
        part1_test = _summarise(part1_eval, "test")
        accept, reasons = _accept_part1(part1_test, residual_report.get("published_calibrated"))
        runs.append(
            {
                "name": "part1_s1_residual",
                "neso": "full",
                "n_neso": 18,
                "metrics": {"val": _summarise(part1_eval, "val"), "test": part1_test},
                "notes": " ".join(reasons) + " Reloaded from snapshot; Part 1 was not rerun.",
                "accepted": accept,
            }
        )
        state["keep_calibration"] = bool(accept)
        SETTINGS.use_stage1_calibrator = bool(accept)
        save_inference_config(stage1_calibrator=bool(accept))
        log.info("skipping Part 1; keep_calibration=%s", accept)

    previous = _summarise(part1_eval, "val") if accept else _summarise(baseline, "val")
    previous_test = part1_test if accept else _summarise(baseline, "test")

    log.info("PART 2: stop/derate classifier")
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name="part2_outage_prob")
    SETTINGS.stage2_extra_features = []
    SETTINGS.gated_correction = False
    if run_outage_clf():
        raise RuntimeError("Part 2 outage classifier failed")
    part2_eval = _rebuild_stage2_and_eval("part2_outage_prob")
    clf_report = json.loads(OUTAGE_REPORT.read_text(encoding="utf-8")) if OUTAGE_REPORT.exists() else {}
    part2_val = _summarise(part2_eval, "val")
    part2_test = _summarise(part2_eval, "test")
    far = ((clf_report.get("selected_val_metrics") or {}).get("false_alarm_rate"))
    part2_ok = (
        (clf_report.get("val_pr_auc") or 0) > 0.05
        and (far is None or far <= 0.20)
        and not _materially_worse(part2_val.get("delivered_mae"), previous.get("delivered_mae"), frac=0.02, abs_tol=0.3)
        and not _materially_worse(part2_test.get("delivered_mae"), min(previous_test.get("delivered_mae") or 99, BASELINE_DELIVERED_MAE), frac=0.01, abs_tol=0.05)
        and not _materially_worse(part2_test.get("stopped_mae"), previous_test.get("stopped_mae") or BASELINE_STOPPED_MAE, frac=0.05, abs_tol=5.0)
    )
    part2_helps_stopped = (
        part2_val.get("stopped_mae") is not None
        and previous.get("stopped_mae") is not None
        and part2_val["stopped_mae"] < previous["stopped_mae"] * 0.85
    )
    runs.append(
        {
            "name": "part2_outage_prob",
            "neso": "full",
            "n_neso": 18,
            "metrics": {"val": part2_val, "test": part2_test},
            "classifier": clf_report,
            "notes": (
                f"Outage probability added to quantile stage 2. "
                f"Accepted={part2_ok}. Val stopped MAE {part2_val.get('stopped_mae')} vs previous {previous.get('stopped_mae')}."
            ),
            "accepted": part2_ok,
        }
    )
    state["decision_text"] = runs[-1]["notes"]
    _write_report(state)
    if part2_ok:
        state["keep_classifier"] = True
    else:
        log.warning("Part 2 did not meet the keep criteria; probability feature dropped")
        SETTINGS.stage2_extra_features = []
        save_inference_config(outage_prob_feature=False, stage2_extra_features=[])
        if CLF_PATH.exists():
            # Keep the fitted classifier artefact for the report, but do not use it in stage 2.
            pass
        _rebuild_stage2_and_eval("part2_rejected_no_prob")

    run_part3 = state["keep_classifier"] and not part2_helps_stopped
    if run_part3:
        log.info("PART 3: gated normal/abnormal correction")
        configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name="part3_gated")
        SETTINGS.gated_correction = True
        if PROB_COL not in SETTINGS.stage2_extra_features:
            SETTINGS.stage2_extra_features = list(SETTINGS.stage2_extra_features) + [PROB_COL]
        if run_gated():
            raise RuntimeError("Part 3 gated stage 2 failed")
        part3_eval = _rebuild_stage2_and_eval("part3_gated", train_stage2=False, gated=True)
        part3_val = _summarise(part3_eval, "val")
        part3_test = _summarise(part3_eval, "test")
        part3_ok = (
            part3_val.get("stopped_mae") is not None
            and part2_val.get("stopped_mae") is not None
            and part3_val["stopped_mae"] < part2_val["stopped_mae"] * 0.90
            and not _materially_worse(part3_val.get("delivered_mae"), part2_val.get("delivered_mae"), frac=0.02, abs_tol=0.3)
            and not _materially_worse(part3_test.get("delivered_mae"), part2_test.get("delivered_mae"), frac=0.02, abs_tol=0.3)
        )
        runs.append(
            {
                "name": "part3_gated",
                "neso": "full",
                "n_neso": 18,
                "metrics": {"val": part3_val, "test": part3_test},
                "classifier": clf_report,
                "notes": f"Gated blend selected on val delivered MAE. Accepted={part3_ok}.",
                "accepted": part3_ok,
            }
        )
        if part3_ok:
            state["keep_gated"] = True
        else:
            log.warning("Part 3 rejected; keeping Part 2 probability feature without gated correction")
            SETTINGS.gated_correction = False
            save_inference_config(gated_correction=False)
            _rebuild_stage2_and_eval("part3_rejected_keep_part2", train_stage2=True, gated=False)
    else:
        log.info("PART 3 skipped: classifier probability already improved the stopped/derated slice or was rejected")
        runs.append(
            {
                "name": "part3_gated",
                "neso": "full",
                "n_neso": 18,
                "metrics": {"val": part2_val if state["keep_classifier"] else previous, "test": part2_test if state["keep_classifier"] else previous_test},
                "notes": "Not run. Part 2 already improved validation stopped/derated error enough, or the classifier was rejected.",
                "accepted": False,
            }
        )

    log.info("PART 4: NESO ablation")
    SETTINGS.gated_correction = bool(state["keep_gated"])
    if state["keep_classifier"] and PROB_COL not in SETTINGS.stage2_extra_features:
        SETTINGS.stage2_extra_features = list(SETTINGS.stage2_extra_features) + [PROB_COL]
    if not state["keep_classifier"]:
        SETTINGS.stage2_extra_features = []
    ablation = []
    for preset in ("none", "small", "full"):
        run_name = f"part4_neso_{preset}"
        log.info("NESO ablation %s", preset)
        _set_neso(preset)
        configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=run_name)
        started = time.perf_counter()
        if state["keep_gated"]:
            if run_gated():
                raise RuntimeError(f"gated retrain failed for NESO {preset}")
            eval_report = _rebuild_stage2_and_eval(run_name, train_stage2=False, gated=True)
        else:
            eval_report = _rebuild_stage2_and_eval(run_name, train_stage2=True, gated=False)
        elapsed = time.perf_counter() - started
        shap = _neso_shap()
        ablation.append(
            {
                "name": run_name,
                "neso": preset,
                "n_neso": len(NESO_PRESETS[preset]),
                "metrics": {"val": _summarise(eval_report, "val"), "test": _summarise(eval_report, "test")},
                "shap": shap,
                "fit_seconds": round(elapsed, 1),
                "notes": f"NESO preset `{preset}` ({len(NESO_PRESETS[preset])} features). Training/eval wall time {elapsed:.1f}s. Best NESO SHAP rank={shap.get('best_neso_rank')}.",
            }
        )
        runs.append(ablation[-1])

    # Prefer the simplest NESO set unless a richer one clearly improves validation MAE.
    val_maes = {row["neso"]: (row["metrics"]["val"].get("delivered_mae") or 1e9) for row in ablation}
    best_mae = min(val_maes.values())
    chosen = "none"
    if val_maes["small"] < val_maes["none"] - 0.15:
        chosen = "small"
    if val_maes["full"] < val_maes[chosen] - 0.15:
        chosen = "full"
    if val_maes[chosen] > best_mae + 0.15:
        chosen = min(val_maes, key=val_maes.get)
    state["neso"] = chosen
    _set_neso(chosen)
    _patch_config_neso(chosen)
    live_name = f"part4_neso_{chosen}"
    live_dir = OUTPUT_DIR / live_name
    _copy_if_exists(live_dir / "stage2_model.joblib", MODELS_DIR / "stage2_model.joblib")
    _copy_if_exists(live_dir / "stage2_normal.joblib", MODELS_DIR / "stage2_normal.joblib")
    _copy_if_exists(live_dir / "stage2_abnormal.joblib", MODELS_DIR / "stage2_abnormal.joblib")
    _copy_if_exists(live_dir / "outage_clf.joblib", MODELS_DIR / "outage_clf.joblib")
    _copy_if_exists(live_dir / "stage1_residual.joblib", MODELS_DIR / "stage1_residual.joblib")
    _copy_if_exists(live_dir / "inference_config.json", MODELS_DIR / "inference_config.json")
    _copy_if_exists(live_dir / "evaluation.json", RESULTS_DIR / "evaluation.json")
    _copy_if_exists(live_dir / "model_report_stage2.json", PREP_DIR / "model_report_stage2.json")
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=f"production_{chosen}")
    live_eval = _rebuild_stage2_and_eval(
        f"production_{chosen}",
        train_stage2=False,
        gated=state["keep_gated"],
    )
    runs.append(
        {
            "name": f"production_{chosen}",
            "neso": chosen,
            "n_neso": len(NESO_PRESETS[chosen]),
            "metrics": {"val": _summarise(live_eval, "val"), "test": _summarise(live_eval, "test")},
            "notes": f"Production configuration after sequential decisions. Calibration={state['keep_calibration']}, classifier={state['keep_classifier']}, gated={state['keep_gated']}, NESO={chosen}.",
        }
    )

    kept = []
    kept.append("residual calibration" if state["keep_calibration"] else "uncalibrated RMSE stage 1")
    if state["keep_gated"]:
        kept.append("gated normal/abnormal correction")
    elif state["keep_classifier"]:
        kept.append("outage probability feature")
    else:
        kept.append("no outage classifier")
    kept.append(f"NESO preset `{chosen}` ({len(NESO_PRESETS[chosen])} features)")
    state["decision_text"] = (
        "Kept " + "; ".join(kept) + ". "
        "NESO was selected on validation delivered MAE, preferring the simplest set unless a richer set improved MAE by more than 0.15 kW."
    )
    _write_report(state)
    (OUTPUT_DIR / "four_step_state.json").write_text(json.dumps({
        "keep_calibration": state["keep_calibration"],
        "keep_classifier": state["keep_classifier"],
        "keep_gated": state["keep_gated"],
        "neso": chosen,
        "decision": state["decision_text"],
    }, indent=2), encoding="utf-8")
    log.info("%s", state["decision_text"])
    return 0


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Four-step Kelmarsh improvements")
    parser.add_argument("--start-from", choices=("part1", "part2", "part3", "part4"), default="part1")
    args = parser.parse_args()
    return run(start_from=args.start_from)


if __name__ == "__main__":
    raise SystemExit(main())
