"""Controlled experiment: up-weight 6–10 m/s rows in stage 1 RMSE training.

Stage 2, the outage classifier, NESO, caps, split, and seed stay at production.
OOF stage 1 predictions are regenerated before stage 2 targets are rebuilt.
"""

from __future__ import annotations

import json
import logging
import shutil
import sys
from pathlib import Path

import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    NESO_PRESET_NONE,
    SETTINGS,
    STAGE1_WEIGHT_COL,
    STAGE1_WEIGHT_HIGH_MS,
    STAGE1_WEIGHT_IN_BAND,
    STAGE1_WEIGHT_LOW_MS,
    STAGE1_WEIGHT_OUT_BAND,
    configure_run,
)
from src.data_preprocessing import PREP_DIR
from src.data_splitting_stage2 import run as run_split_stage2
from src.evaluating import run as run_evaluating
from src.features_engineering_stage2 import run as run_features_stage2
from src.inference_config import INFERENCE_CONFIG_PATH, save_inference_config
from src.logging_setup import setup_logging
from src.modelling_stage1 import RAW_PREDICTIONS_PATH, run as run_model_stage1
from src.modelling_stage2 import run as run_model_stage2
from src.outage_classifier import PROB_COL, attach_probability
from src.prediction import run as run_prediction

log = logging.getLogger("run_stage1_sample_weighting")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RUN_NAME = "stage1_sample_weighting"
RUN_DIR = OUTPUT_DIR / RUN_NAME
SNAPSHOT_DIR = RUN_DIR / "production_snapshot"
REPORT_PATH = OUTPUT_DIR / "stage1_sample_weighting.md"
PRODUCTION_INFERENCE = OUTPUT_DIR / "production_none" / "inference_config.json"

PRODUCTION = {
    "val_mae": 34.21,
    "val_skill": 0.648,
    "test_mae": 34.85,
    "test_skill": 0.646,
    "test_bias": 3.30,
    "s1_mae": 44.07,
    "s1_bias": 16.86,
    "bias_6_8": 27.85,
    "bias_8_10": 32.34,
    "bias_gt_11": -17.73,
    "pred_gt_1": 0.279,
    "actual_gt_1": 0.316,
    "stopped_mae": 120.42,
    "stopped_bias": 105.17,
    "normal_mae": 32.04,
}

PREP_FILES = (
    "power_available.parquet",
    "power_available_raw.parquet",
    "features_stage2.parquet",
    "stage2_train.parquet",
    "stage2_val.parquet",
    "stage2_test.parquet",
    "model_report_stage1.json",
    "model_report_stage2.json",
)
MODEL_FILES = (
    "stage1_model.joblib",
    "stage1_model.cbm",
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
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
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
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    copies = {
        MODELS_DIR / "stage1_model.joblib": MODELS_DIR / "stage1_model_weighted.joblib",
        MODELS_DIR / "stage1_model.cbm": MODELS_DIR / "stage1_model_weighted.cbm",
        MODELS_DIR / "stage2_model.joblib": MODELS_DIR / "stage2_model_weighted.joblib",
        MODELS_DIR / "stage2_model.cbm": MODELS_DIR / "stage2_model_weighted.cbm",
        PREP_DIR / "power_available.parquet": RUN_DIR / "power_available.parquet",
        PREP_DIR / "power_available_raw.parquet": RUN_DIR / "power_available_raw.parquet",
        PREP_DIR / "model_report_stage1.json": RUN_DIR / "model_report_stage1.json",
        PREP_DIR / "model_report_stage2.json": RUN_DIR / "model_report_stage2.json",
        RESULTS_DIR / "evaluation.json": RUN_DIR / "evaluation.json",
        INFERENCE_CONFIG_PATH: RUN_DIR / "inference_config.json",
    }
    for src, dest in copies.items():
        _copy_if_exists(src, dest)
        if dest.parent != RUN_DIR:
            _copy_if_exists(src, RUN_DIR / src.name)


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


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _ws_table(bins: dict) -> str:
    lines = ["| Wind-speed bin | Stage 1 MAE | Stage 1 bias | Rows |", "|---|---:|---:|---:|"]
    for label in ("0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"):
        row = bins.get(label) or {}
        lines.append(
            f"| {label} m/s | {_fmt(row.get('mae'), 2, False, ' kW')} | "
            f"{_fmt(row.get('bias'), 2, True, ' kW')} | {row.get('rows', '—')} |"
        )
    return "\n".join(lines)


def _power_band_table(bands: dict) -> str:
    lines = ["| Actual power band | Delivered MAE | Bias | Rows |", "|---|---:|---:|---:|"]
    for label in ("<=50", "50-205", "205-500", "500-1000", "1000-1500", ">1500"):
        row = bands.get(label) or {}
        lines.append(
            f"| {label} kW | {_fmt(row.get('mae'), 2, False, ' kW')} | "
            f"{_fmt(row.get('bias'), 2, True, ' kW')} | {row.get('rows', '—')} |"
        )
    return "\n".join(lines)


def _turbine_table(by_turbine: dict) -> str:
    lines = ["| Turbine | Delivered MAE | Bias | Rows |", "|---|---:|---:|---:|"]
    for tid in sorted(by_turbine, key=lambda x: int(x) if str(x).isdigit() else str(x)):
        row = by_turbine[tid]
        lines.append(
            f"| {tid} | {_fmt(row.get('mae'), 2, False, ' kW')} | "
            f"{_fmt(row.get('bias'), 2, True, ' kW')} | {row.get('rows', '—')} |"
        )
    return "\n".join(lines)


def _correction_table(hist: dict | None, actual: dict | None) -> str:
    lines = [
        "| | Actual | Predicted |",
        "|---|---:|---:|",
        f"| rows | {_m(actual, 'rows')} | {_m(hist, 'rows')} |",
        f"| mean | {_fmt(_m(actual, 'mean'), 4)} | {_fmt(_m(hist, 'mean'), 4)} |",
        f"| share > 1 | {_pct(_m(actual, 'share_gt_1'))} | {_pct(_m(hist, 'share_gt_1'))} |",
        f"| share at 1.25 cap | {_pct(_m(actual, 'share_eq_ratio_max'))} | {_pct(_m(hist, 'share_eq_ratio_max'))} |",
    ]
    return "\n".join(lines)


def _pred_range(forecast: pl.DataFrame) -> dict:
    pred = forecast.get_column("availability_correction_pred").drop_nulls().to_numpy()
    return {
        "min": round(float(pred.min()), 4),
        "max": round(float(pred.max()), 4),
        "mean": round(float(pred.mean()), 4),
        "share_eq_1_25": round(float(np.isclose(pred, 1.25).mean()), 6),
        "share_gt_1": round(float((pred > 1.0).mean()), 6),
    }


def _s1_range(stage1: pl.DataFrame) -> dict:
    pred = stage1.get_column("power_pred").drop_nulls().to_numpy()
    return {
        "min": round(float(pred.min()), 1),
        "max": round(float(pred.max()), 1),
        "mean": round(float(pred.mean()), 1),
    }


def decide(eval_report: dict, s1_range: dict, pred_range: dict) -> dict:
    test = eval_report.get("test") or {}
    val = eval_report.get("val") or {}
    bins = test.get("stage1_by_ws_bin") or {}
    bias_68 = _m(bins.get("6-8"), "bias")
    bias_810 = _m(bins.get("8-10"), "bias")
    high = _m(test.get("stage1_high_wind"), "bias")
    delivered_test = _m(test.get("delivered_power"), "mae")
    delivered_val = _m(val.get("delivered_power"), "mae")
    stopped = _m(test.get("stopped_derated"), "mae")
    reasons = []
    ok = True

    def toward_zero(new, old, label) -> None:
        nonlocal ok
        if new is None or abs(new) >= abs(old) - 0.05:
            ok = False
            reasons.append(f"{label} {new} did not improve from {old:+.2f} kW toward zero.")
        else:
            reasons.append(f"{label} improved from {old:+.2f} to {new:+.2f} kW.")

    toward_zero(bias_68, PRODUCTION["bias_6_8"], "Stage 1 bias at 6–8 m/s")
    toward_zero(bias_810, PRODUCTION["bias_8_10"], "Stage 1 bias at 8–10 m/s")
    if high is None or high < -20.0:
        ok = False
        reasons.append(f"Stage 1 bias above 11 m/s {high} is worse than −20 kW.")
    else:
        reasons.append(f"Stage 1 bias above 11 m/s {high:+.2f} kW stays within about −20 kW.")
    if delivered_test is None or delivered_test > PRODUCTION["test_mae"] + 0.3:
        ok = False
        reasons.append(f"Delivered test MAE {delivered_test} worsened materially from {PRODUCTION['test_mae']} kW.")
    elif delivered_test > PRODUCTION["test_mae"]:
        reasons.append(
            f"Delivered test MAE {delivered_test} is slightly worse than {PRODUCTION['test_mae']} kW but within 0.3 kW."
        )
    else:
        reasons.append(f"Delivered test MAE improved from {PRODUCTION['test_mae']} to {delivered_test} kW.")
    if delivered_val is None or delivered_val > PRODUCTION["val_mae"] + 0.05:
        ok = False
        reasons.append(f"Delivered validation MAE {delivered_val} is worse than {PRODUCTION['val_mae']} kW.")
    else:
        reasons.append(f"Delivered validation MAE {delivered_val} is no worse than {PRODUCTION['val_mae']} kW.")
    if s1_range.get("max") is None or s1_range["max"] < 1900:
        ok = False
        reasons.append(f"Stage 1 curve max {s1_range.get('max')} no longer spans roughly 0–2,050 kW.")
    else:
        reasons.append(f"Stage 1 still spans {s1_range.get('min')}–{s1_range.get('max')} kW.")
    if stopped is None or stopped > PRODUCTION["stopped_mae"] * 1.05:
        ok = False
        reasons.append(f"Stopped/derated MAE {stopped} materially worse than {PRODUCTION['stopped_mae']} kW.")
    else:
        reasons.append(f"Stopped/derated MAE {stopped} vs production {PRODUCTION['stopped_mae']} kW.")
    cap_share = pred_range.get("share_eq_1_25")
    if cap_share is not None and cap_share > 0.05:
        ok = False
        reasons.append(f"Stage 2 predictions at the 1.25 cap are {100 * cap_share:.1f}% — the cap is a major constraint.")
    else:
        reasons.append(f"Share of stage 2 predictions at 1.25 is {_pct(cap_share)}.")
    if (
        bias_68 is not None
        and abs(bias_68) < abs(PRODUCTION["bias_6_8"])
        and delivered_test is not None
        and delivered_test > PRODUCTION["test_mae"]
    ):
        reasons.append(
            "Trade-off: 6–10 m/s bias improved but delivered MAE did not. Not promoted unless other criteria pass."
        )
        if delivered_test > PRODUCTION["test_mae"] + 0.05:
            ok = False
    return {"accepted": ok, "reasons": reasons}


def write_report(
    eval_report: dict,
    decision: dict,
    s1_report: dict,
    s2_report: dict,
    pred_range: dict,
    s1_range: dict,
    oof_note: dict,
) -> None:
    val = eval_report.get("val") or {}
    test = eval_report.get("test") or {}
    bins = test.get("stage1_by_ws_bin") or {}
    verdict = "ACCEPTED" if decision["accepted"] else "REJECTED"
    keep = (
        "Promote weighted stage 1."
        if decision["accepted"]
        else "Revert to unweighted RMSE stage 1. Keep the current production stack."
    )
    formula = (
        f"sample_weight = {STAGE1_WEIGHT_IN_BAND} if "
        f"({STAGE1_WEIGHT_COL} >= {STAGE1_WEIGHT_LOW_MS}) & ({STAGE1_WEIGHT_COL} < {STAGE1_WEIGHT_HIGH_MS}) "
        f"else {STAGE1_WEIGHT_OUT_BAND}"
    )
    md = f"""# Stage 1 sample weighting (6–10 m/s ×2)

The hypothesis was that up-weighting the 6–10 m/s band during RMSE training would reduce stage 1 over-prediction there without damaging the rest of the power curve.

**Decision: {verdict}.** {keep}

## Files changed

1. `src/config.py` — `SETTINGS.stage1_sample_weight` and 6–10 m/s weight constants.
2. `src/modelling_stage1.py` — sample weights on the training Pool only; validation/test unweighted.
3. `src/inference_config.py` — persist `stage1_sample_weight`.
4. `src/evaluating.py` — predicted/actual correction histograms on each split.
5. `src/run_stage1_sample_weighting.py` — snapshot, OOF rebuild, evaluate, accept/reject.

## Sample-weight formula

Wind-speed column: **`{STAGE1_WEIGHT_COL}`** (origin-time `ws` from SCADA, the same column used for stage 1 wind-speed bins).

```python
{formula}
```

Weights are aligned to labelled training rows after dropping null `power_actual`. Null `{STAGE1_WEIGHT_COL}` keeps weight 1.0 and is not dropped. Validation and test Pools are unweighted. Stage 2 is unweighted.

## OOF regeneration

{oof_note.get("text")}

- Stage 1 OOF source: `{oof_note.get("raw_path")}`
- Stage 1 clipped available power: `{oof_note.get("capped_path")}`
- Stage 1 best iteration: {s1_report.get("best_iteration")}
- Stage 1 sample-weight block: `{s1_report.get("sample_weight")}`
- Stage 2 labelled rows: {s2_report.get("labelled_rows")}
- Stage 2 features: {len(s2_report.get("model_features") or [])} (`p_stopped_or_derated_next` kept, NESO none)

The stage 2 target was rebuilt as `clip(power_actual / power_available_oof, 0, 1.25)` with the existing low-denominator rule (`power_available_oof < 0.05 * 2050`).

## Comparison versus current production

| Metric | Current baseline | Weighted stage 1 |
|---|---:|---:|
| Delivered validation MAE | 34.21 kW | {_fmt(_m(val.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered validation skill | 0.648 | {_fmt(_m(val.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Delivered test MAE | 34.85 kW | {_fmt(_m(test.get("delivered_power"), "mae"), 2, False, " kW")} |
| Delivered test skill | 0.646 | {_fmt(_m(test.get("delivered_power"), "skill_vs_persistence"), 3)} |
| Delivered test bias | +3.30 kW | {_fmt(_m(test.get("delivered_power"), "bias"), 2, True, " kW")} |
| Stage 1 test MAE | 44.07 kW | {_fmt(_m(test.get("stage1_power"), "mae"), 2, False, " kW")} |
| Stage 1 test bias | +16.86 kW | {_fmt(_m(test.get("stage1_power"), "bias"), 2, True, " kW")} |
| Stage 1 bias at 6–8 m/s | +27.85 kW | {_fmt(_m(bins.get("6-8"), "bias"), 2, True, " kW")} |
| Stage 1 bias at 8–10 m/s | +32.34 kW | {_fmt(_m(bins.get("8-10"), "bias"), 2, True, " kW")} |
| Stage 1 bias above 11 m/s | −17.73 kW | {_fmt(_m(test.get("stage1_high_wind"), "bias"), 2, True, " kW")} |
| Predicted share of corrections above 1 | 27.9% | {_pct(_m(test.get("correction_share_gt_1"), "predicted"))} |
| Actual share of corrections above 1 | 31.6% | {_pct(_m(test.get("correction_share_gt_1"), "actual"))} |
| Stopped/derated MAE | 120.42 kW | {_fmt(_m(test.get("stopped_derated"), "mae"), 2, False, " kW")} |
| Stopped/derated bias | +105.17 kW | {_fmt(_m(test.get("stopped_derated"), "bias"), 2, True, " kW")} |
| Normal-production MAE | 32.04 kW | {_fmt(_m(test.get("normal_production"), "mae"), 2, False, " kW")} |

## Stage 1 bias by wind-speed bin (test, turbine 2, 2024)

Stage 1 range: {s1_range.get("min")}–{s1_range.get("max")} kW (mean {s1_range.get("mean")} kW).

{_ws_table(bins)}

## Stage 2 correction (test)

- Correction MAE: {_fmt(_m(test.get("stage2_availability_correction"), "mae"), 4)}
- Correction bias: {_fmt(_m(test.get("stage2_availability_correction"), "bias"), 4, True)}
- Predicted range: {pred_range.get("min")}–{pred_range.get("max")}
- Share at 1.25 ceiling: {_pct(pred_range.get("share_eq_1_25"))}

{_correction_table(test.get("predicted_correction"), test.get("actual_correction"))}

## Delivered MAE by actual power band (test)

{_power_band_table(test.get("by_power_band") or dict())}

## Validation results by turbine (2023)

{_turbine_table(val.get("by_turbine") or dict())}

## Decision notes

{chr(10).join(f"- {item}" for item in decision["reasons"])}

Caps, split, and seed were held fixed: RMSE stage 1 depth 5, monotone `ws_capped`, quantile stage 2 depth 6 with `p_stopped_or_derated_next`, no NESO, ratio cap 1.25, delivered cap 2,150 kW, seed 42. Sample weights were not applied to validation or test.

## Saved artefacts

- `models/stage1_model_weighted.joblib`
- `models/stage2_model_weighted.joblib`
- `output/stage1_sample_weighting/`
- `output/stage1_sample_weighting.md`
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    (RUN_DIR / "stage1_sample_weighting.md").write_text(md, encoding="utf-8")
    log.info("wrote %s", REPORT_PATH)


def _configure() -> None:
    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=RUN_NAME)
    SETTINGS.neso_features = list(NESO_PRESET_NONE)
    SETTINGS.stage2_extra_features = [PROB_COL]
    SETTINGS.use_stage1_calibrator = False
    SETTINGS.gated_correction = False
    SETTINGS.stage1_sample_weight = True
    save_inference_config(
        stage1_calibrator=False,
        outage_prob_feature=True,
        gated_correction=False,
        stage1_sample_weight=True,
        neso_preset="none",
        neso_features=[],
        stage2_extra_features=[PROB_COL],
        run_name=RUN_NAME,
    )


def run() -> int:
    setup_logging("run_stage1_sample_weighting")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_production()
    _configure()

    raw_before = RAW_PREDICTIONS_PATH.stat().st_mtime if RAW_PREDICTIONS_PATH.exists() else None
    if run_model_stage1():
        raise RuntimeError("Weighted stage 1 training failed")
    if not RAW_PREDICTIONS_PATH.exists():
        raise RuntimeError("OOF stage 1 predictions were not written")
    raw_after = RAW_PREDICTIONS_PATH.stat().st_mtime
    if raw_before is not None and raw_after <= raw_before:
        raise RuntimeError("OOF stage 1 predictions were not regenerated")

    if run_features_stage2():
        raise RuntimeError("Stage 2 feature rebuild failed")
    if run_split_stage2():
        raise RuntimeError("Stage 2 split failed")
    attach_probability()
    if run_model_stage2():
        raise RuntimeError("Stage 2 training failed")
    if run_prediction():
        raise RuntimeError("Prediction failed")
    if run_evaluating():
        raise RuntimeError("Evaluation failed")

    save_run_specific()
    eval_report = json.loads((RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    s1_report = json.loads((PREP_DIR / "model_report_stage1.json").read_text(encoding="utf-8"))
    s2_report = json.loads((PREP_DIR / "model_report_stage2.json").read_text(encoding="utf-8"))
    test_fc = pl.read_parquet(RESULTS_DIR / "forecast_test.parquet")
    test_s1 = pl.read_parquet(RESULTS_DIR / "stage1_test_predictions.parquet")
    pred_range = _pred_range(test_fc)
    s1_range = _s1_range(test_s1)
    oof_note = {
        "text": (
            "Out-of-fold stage 1 predictions were regenerated after the weighted fit "
            f"(raw mtime {raw_after} > previous {raw_before}). Stage 2 targets and any "
            "available-power-dependent features were rebuilt from the new OOF series, then clipped to [0, 2150] kW."
        ),
        "raw_path": "data/prep/power_available_raw.parquet",
        "capped_path": "data/prep/power_available.parquet",
    }
    (RUN_DIR / "features.json").write_text(
        json.dumps(
            {
                "stage1_features": s1_report.get("model_features"),
                "stage2_features": s2_report.get("model_features"),
                "sample_weight": s1_report.get("sample_weight"),
                "wind_speed_column": STAGE1_WEIGHT_COL,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    decision = decide(eval_report, s1_range, pred_range)
    (RUN_DIR / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    write_report(eval_report, decision, s1_report, s2_report, pred_range, s1_range, oof_note)
    if decision["accepted"]:
        save_inference_config(stage1_sample_weight=True, run_name=RUN_NAME)
        log.info("weighted stage 1 ACCEPTED; left as current stack")
    else:
        restore_production()
        SETTINGS.stage1_sample_weight = False
        log.info("weighted stage 1 REJECTED; production stack restored")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
