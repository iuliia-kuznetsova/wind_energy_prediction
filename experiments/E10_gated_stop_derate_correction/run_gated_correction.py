"""Train and evaluate the gated stop/derate correction against production.

Stage 1 is not retrained. The production stage 2 model is not overwritten.
The blend rule is chosen on validation 2023 only.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import (
    CATBOOST_PARAMS_ABNORMAL_STAGE2,
    CATBOOST_PARAMS_STAGE2,
    NESO_PRESET_NONE,
    SETTINGS,
    configure_run,
)
from src.data_preprocessing import PREP_DIR
from src.evaluating import _split_report, run as run_evaluating
from src.features_engineering_stage1 import FEATURES_PATH
from src.gated_stage2 import REPORT_PATH as GATED_REPORT_PATH
from src.gated_stage2 import run as run_gated
from src.inference_config import INFERENCE_CONFIG_PATH, load_inference_config, save_inference_config
from src.logging_setup import setup_logging
from src.outage_classifier import CLF_PATH, PROB_COL, REPORT_PATH as OUTAGE_REPORT
from src.prediction import run as run_prediction

log = logging.getLogger("run_gated_correction")

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "output"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
RUN_NAME = "gated_correction"
RUN_DIR = OUTPUT_DIR / RUN_NAME
SNAPSHOT_DIR = RUN_DIR / "production_snapshot"
REPORT_PATH = OUTPUT_DIR / "gated_stop_derate_correction.md"

PRODUCTION_TEST_MAE = 34.85
PRODUCTION_TEST_SKILL = 0.646
PRODUCTION_TEST_BIAS = 3.30
PRODUCTION_VAL_MAE = 34.21
PRODUCTION_VAL_SKILL = 0.648
PRODUCTION_VAL_STOPPED_MAE = 27.27
PRODUCTION_TEST_STOPPED_MAE = 120.42
PRODUCTION_TEST_STOPPED_BIAS = 105.17
PRODUCTION_TEST_NORMAL_MAE = 32.04
PRODUCTION_STAGE2_MAE = 0.0747
PRODUCTION_PRED_SHARE_GT_1 = 0.279
PRODUCTION_ACTUAL_SHARE_GT_1 = 0.316

RESULT_FILES = (
    "evaluation.json",
    "forecast_val.parquet",
    "forecast_test.parquet",
    "stage1_val_predictions.parquet",
    "stage1_test_predictions.parquet",
)
MODEL_FILES = (
    "inference_config.json",
    "stage2_model.joblib",
    "stage2_model.cbm",
    "outage_clf.joblib",
)


def _copy_if_exists(src: Path, dest: Path) -> None:
    if src.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def snapshot_production() -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    for name in RESULT_FILES:
        _copy_if_exists(RESULTS_DIR / name, SNAPSHOT_DIR / name)
    for name in MODEL_FILES:
        _copy_if_exists(MODELS_DIR / name, SNAPSHOT_DIR / name)
    _copy_if_exists(OUTPUT_DIR / "production_none" / "evaluation.json", SNAPSHOT_DIR / "production_none_evaluation.json")
    log.info("snapshotted production artefacts to %s", SNAPSHOT_DIR)


def restore_production() -> None:
    for name in RESULT_FILES:
        _copy_if_exists(SNAPSHOT_DIR / name, RESULTS_DIR / name)
    _copy_if_exists(SNAPSHOT_DIR / "inference_config.json", INFERENCE_CONFIG_PATH)
    log.info("restored production results and inference_config")


def save_run_specific_models() -> None:
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    copies = {
        MODELS_DIR / "stage2_normal.joblib": [
            MODELS_DIR / "stage2_normal_gated.joblib",
            RUN_DIR / "stage2_normal.joblib",
        ],
        MODELS_DIR / "stage2_abnormal.joblib": [
            MODELS_DIR / "stage2_abnormal_gated.joblib",
            RUN_DIR / "stage2_abnormal.joblib",
        ],
        MODELS_DIR / "stage2_normal.cbm": [
            MODELS_DIR / "stage2_normal_gated.cbm",
            RUN_DIR / "stage2_normal.cbm",
        ],
        MODELS_DIR / "stage2_abnormal.cbm": [
            MODELS_DIR / "stage2_abnormal_gated.cbm",
            RUN_DIR / "stage2_abnormal.cbm",
        ],
        MODELS_DIR / "gated_blend.json": [RUN_DIR / "gated_blend.json"],
        CLF_PATH: [RUN_DIR / "outage_clf.joblib", MODELS_DIR / "outage_clf_gated.joblib"],
        INFERENCE_CONFIG_PATH: [RUN_DIR / "inference_config.json"],
        GATED_REPORT_PATH: [RUN_DIR / "gated_stage2_report.json"],
        RESULTS_DIR / "evaluation.json": [RUN_DIR / "evaluation.json"],
    }
    for src, dests in copies.items():
        for dest in dests:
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
        stage1 = pl.read_parquet(SNAPSHOT_DIR / f"stage1_{split}_predictions.parquet")
        forecast = pl.read_parquet(SNAPSHOT_DIR / f"forecast_{split}.parquet")
        if "wind_speed" not in stage1.columns:
            extra = pl.read_parquet(PREP_DIR / f"stage1_{split}.parquet").select("timestamp", "turbine_id", "wind_speed")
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
    if isinstance(value, float) and digits == 4:
        text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    elif isinstance(value, float):
        text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    else:
        text = str(value)
    return f"{text}{unit}"


def _pct(value) -> str:
    if value is None:
        return "—"
    return f"{100.0 * float(value):.1f}%"


def _pair_row(prod, gated, key: str, digits: int = 2, signed: bool = False, unit: str = " kW") -> tuple[str, str]:
    return _fmt(_m(prod, key), digits, signed, unit), _fmt(_m(gated, key), digits, signed, unit)


def _ws_table(stage1_bins: dict) -> str:
    lines = ["| Wind-speed bin | Stage 1 MAE | Stage 1 bias |", "|---|---:|---:|"]
    for label in ("0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"):
        row = stage1_bins.get(label) or {}
        lines.append(
            f"| {label} m/s | {_fmt(row.get('mae'), 2, False, ' kW')} | {_fmt(row.get('bias'), 2, True, ' kW')} |"
        )
    return "\n".join(lines)


def _power_band_table(prod_bands: dict, gated_bands: dict) -> str:
    lines = [
        "| Actual power band | Production MAE | Gated MAE | Production bias | Gated bias |",
        "|---|---:|---:|---:|---:|",
    ]
    for label in ("<=50", "50-205", "205-500", "500-1000", "1000-1500", ">1500"):
        prod = prod_bands.get(label) or {}
        gated = gated_bands.get(label) or {}
        lines.append(
            f"| {label} kW | {_fmt(prod.get('mae'), 2, False, ' kW')} | {_fmt(gated.get('mae'), 2, False, ' kW')} | "
            f"{_fmt(prod.get('bias'), 2, True, ' kW')} | {_fmt(gated.get('bias'), 2, True, ' kW')} |"
        )
    return "\n".join(lines)


def _turbine_table(by_turbine: dict) -> str:
    lines = ["| Turbine | Delivered MAE | Bias | Rows |", "|---|---:|---:|---:|"]
    for tid in sorted(by_turbine, key=lambda x: int(x) if str(x).isdigit() else str(x)):
        row = by_turbine[tid]
        lines.append(
            f"| {tid} | {_fmt(row.get('mae'), 2, False, ' kW')} | {_fmt(row.get('bias'), 2, True, ' kW')} | {row.get('rows', '—')} |"
        )
    return "\n".join(lines)


def _correction_table(forecast: pl.DataFrame) -> str:
    actual = forecast.get_column("availability_correction").drop_nulls().to_numpy()
    pred = forecast.get_column("availability_correction_pred").drop_nulls().to_numpy()
    edges = np.linspace(0.0, 1.25, 6)
    labels = ["0–0.25", "0.25–0.50", "0.50–0.75", "0.75–1.00", "1.00–1.25"]
    lines = ["| Correction bin | Actual share | Predicted share |", "|---|---:|---:|"]
    for i, label in enumerate(labels):
        if i == len(labels) - 1:
            a = float(((actual >= edges[i]) & (actual <= edges[i + 1])).mean())
            p = float(((pred >= edges[i]) & (pred <= edges[i + 1])).mean())
        else:
            a = float(((actual >= edges[i]) & (actual < edges[i + 1])).mean())
            p = float(((pred >= edges[i]) & (pred < edges[i + 1])).mean())
        lines.append(f"| {label} | {100 * a:.1f}% | {100 * p:.1f}% |")
    lines.append(f"| share > 1 | {100 * float((actual > 1).mean()):.1f}% | {100 * float((pred > 1).mean()):.1f}% |")
    lines.append(f"| mean | {float(actual.mean()):.4f} | {float(pred.mean()):.4f} |")
    lines.append(f"| min / max | {float(actual.min()):.3f} / {float(actual.max()):.3f} | {float(pred.min()):.3f} / {float(pred.max()):.3f} |")
    return "\n".join(lines)


def _event_plot(prod_test: dict, gated_test: dict, path: Path) -> None:
    labels = ["Stopped", "Derated", "Stopped/derated", "Normal"]
    keys = ["stopped", "derated", "stopped_derated", "normal_production"]
    prod = [_m(prod_test.get(k), "mae") or 0 for k in keys]
    gated = [_m(gated_test.get(k), "mae") or 0 for k in keys]
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - width / 2, prod, width, label="Production", color="steelblue")
    ax.bar(x + width / 2, gated, width, label="Gated", color="darkorange")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Delivered MAE (kW)")
    ax.set_title("Test 2024 turbine 2: error by operating state")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def decide(gated_eval: dict, gated_report: dict, prod_slices: dict) -> dict:
    val = gated_eval.get("val") or {}
    test = gated_eval.get("test") or {}
    selected = (gated_report.get("selected") or {})
    delivered_val = _m(val.get("delivered_power"), "mae")
    delivered_test = _m(test.get("delivered_power"), "mae")
    stopped_val = _m(val.get("stopped_derated"), "mae")
    stopped_test = _m(test.get("stopped_derated"), "mae")
    stopped_bias = _m(test.get("stopped_derated"), "bias")
    normal_test = _m(test.get("normal_production"), "mae")
    prod_normal = _m((prod_slices.get("test") or {}).get("normal_production"), "mae") or PRODUCTION_TEST_NORMAL_MAE
    pred_min = selected.get("pred_min")
    pred_max = selected.get("pred_max")
    blend = selected.get("blend")
    threshold = selected.get("threshold")
    reasons = []
    ok = True
    if stopped_test is None or stopped_test >= PRODUCTION_TEST_STOPPED_MAE:
        ok = False
        reasons.append(
            f"Stopped/derated test MAE {stopped_test} did not improve from {PRODUCTION_TEST_STOPPED_MAE} kW."
        )
    else:
        reasons.append(
            f"Stopped/derated test MAE improved from {PRODUCTION_TEST_STOPPED_MAE} to {stopped_test} kW."
        )
    if stopped_bias is None or abs(stopped_bias) >= abs(PRODUCTION_TEST_STOPPED_BIAS):
        ok = False
        reasons.append(
            f"Stopped/derated test bias {stopped_bias} did not move toward zero from +{PRODUCTION_TEST_STOPPED_BIAS} kW."
        )
    else:
        reasons.append(
            f"Stopped/derated test bias moved from +{PRODUCTION_TEST_STOPPED_BIAS} toward {stopped_bias:+.2f} kW."
        )
    if normal_test is None or normal_test > prod_normal + 0.5:
        ok = False
        reasons.append(f"Normal-production test MAE {normal_test} materially worsened from {prod_normal} kW.")
    else:
        reasons.append(f"Normal-production test MAE {normal_test} vs production {prod_normal} kW.")
    if delivered_test is None or delivered_test > PRODUCTION_TEST_MAE:
        ok = False
        reasons.append(f"Delivered test MAE {delivered_test} is worse than {PRODUCTION_TEST_MAE} kW.")
    else:
        reasons.append(f"Delivered test MAE {delivered_test} is no worse than {PRODUCTION_TEST_MAE} kW.")
    if delivered_val is None or delivered_val > PRODUCTION_VAL_MAE:
        ok = False
        reasons.append(f"Delivered validation MAE {delivered_val} is worse than {PRODUCTION_VAL_MAE} kW.")
    else:
        reasons.append(f"Delivered validation MAE {delivered_val} is no worse than {PRODUCTION_VAL_MAE} kW.")
    if (
        stopped_test is not None
        and stopped_test < PRODUCTION_TEST_STOPPED_MAE
        and delivered_test is not None
        and delivered_test > PRODUCTION_TEST_MAE + 0.3
    ):
        ok = False
        reasons.append(
            f"Trade-off: stopped/derated MAE improved but delivered MAE worsened by "
            f"{delivered_test - PRODUCTION_TEST_MAE:.2f} kW (> 0.3 kW). Not promoted."
        )
    extreme = blend != "soft" and threshold in (0.2, 0.8)
    if extreme:
        ok = False
        reasons.append(f"Selected threshold {threshold} is extreme; not treated as stable.")
    else:
        reasons.append(f"Selected blend {blend} / threshold {threshold} is not extreme.")
    if pred_min is not None and pred_min < -0.01:
        ok = False
        reasons.append(f"Predicted corrections go negative ({pred_min}).")
    if pred_max is not None and pred_max > 1.25 + 1e-6:
        ok = False
        reasons.append(f"Predicted corrections exceed the 1.25 cap before clipping ({pred_max}).")
    if not selected.get("eligible", False):
        reasons.append("No blend rule preserved both validation delivered MAE and stopped/derated MAE.")
    return {
        "accepted": ok,
        "reasons": reasons,
        "blend": blend,
        "threshold": threshold,
        "delivered_test_mae": delivered_test,
        "stopped_test_mae": stopped_test,
        "normal_test_mae": normal_test,
    }


def write_report(
    gated_eval: dict,
    gated_report: dict,
    prod_slices: dict,
    decision: dict,
    clf_report: dict,
) -> None:
    val = gated_eval.get("val") or {}
    test = gated_eval.get("test") or {}
    prod_val = prod_slices.get("val") or {}
    prod_test = prod_slices.get("test") or {}
    selected = gated_report.get("selected") or {}
    grid = gated_report.get("blend_grid") or []
    features = gated_report.get("features") or []

    prod_val_mae = _m(prod_val.get("delivered_power"), "mae") or PRODUCTION_VAL_MAE
    prod_val_skill = _m(prod_val.get("delivered_power"), "skill_vs_persistence") or PRODUCTION_VAL_SKILL
    prod_test_mae = _m(prod_test.get("delivered_power"), "mae") or PRODUCTION_TEST_MAE
    prod_test_skill = _m(prod_test.get("delivered_power"), "skill_vs_persistence") or PRODUCTION_TEST_SKILL
    prod_test_bias = _m(prod_test.get("delivered_power"), "bias") or PRODUCTION_TEST_BIAS
    prod_stopped_val = _m(prod_val.get("stopped_derated"), "mae") or PRODUCTION_VAL_STOPPED_MAE
    prod_stopped_test = _m(prod_test.get("stopped_derated"), "mae") or PRODUCTION_TEST_STOPPED_MAE
    prod_stopped_bias = _m(prod_test.get("stopped_derated"), "bias") or PRODUCTION_TEST_STOPPED_BIAS
    prod_normal = _m(prod_test.get("normal_production"), "mae") or PRODUCTION_TEST_NORMAL_MAE
    prod_s2 = _m(prod_test.get("stage2_availability_correction"), "mae") or PRODUCTION_STAGE2_MAE
    prod_pred_gt1 = _m(prod_test.get("correction_share_gt_1"), "predicted") or PRODUCTION_PRED_SHARE_GT_1
    prod_act_gt1 = _m(prod_test.get("correction_share_gt_1"), "actual") or PRODUCTION_ACTUAL_SHARE_GT_1

    gated_val_mae = _m(val.get("delivered_power"), "mae")
    gated_val_skill = _m(val.get("delivered_power"), "skill_vs_persistence")
    gated_test_mae = _m(test.get("delivered_power"), "mae")
    gated_test_skill = _m(test.get("delivered_power"), "skill_vs_persistence")
    gated_test_bias = _m(test.get("delivered_power"), "bias")
    gated_stopped_val = _m(val.get("stopped_derated"), "mae")
    gated_stopped_test = _m(test.get("stopped_derated"), "mae")
    gated_stopped_bias = _m(test.get("stopped_derated"), "bias")
    gated_normal = _m(test.get("normal_production"), "mae")
    gated_s2 = _m(test.get("stage2_availability_correction"), "mae")
    gated_pred_gt1 = _m(test.get("correction_share_gt_1"), "predicted")
    gated_act_gt1 = _m(test.get("correction_share_gt_1"), "actual")

    verdict = "ACCEPTED" if decision["accepted"] else "REJECTED"
    keep = (
        "Promote the gated correction."
        if decision["accepted"]
        else "Keep the current production stack: RMSE stage 1 + quantile stage 2 with the outage-probability feature and no NESO."
    )
    clf_sel = clf_report.get("selected_val_metrics") or {}
    grid_lines = [
        "| Rule | Threshold | Val delivered MAE | Val stopped/derated MAE | Val normal MAE |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in grid:
        mark = " ← selected" if row.get("blend") == selected.get("blend") and row.get("threshold") == selected.get("threshold") else ""
        grid_lines.append(
            f"| {row.get('blend')}{mark} | {row.get('threshold')} | "
            f"{_fmt(row.get('val_delivered_mae'), 2, False, ' kW')} | "
            f"{_fmt(row.get('val_stopped_mae'), 2, False, ' kW')} | "
            f"{_fmt(row.get('val_normal_mae'), 2, False, ' kW')} |"
        )

    test_forecast = pl.read_parquet(RESULTS_DIR / "forecast_test.parquet") if (RESULTS_DIR / "forecast_test.parquet").exists() else None
    correction_table = _correction_table(test_forecast) if test_forecast is not None else "_Forecast file missing._"
    normal_params = {key: CATBOOST_PARAMS_STAGE2[key] for key in CATBOOST_PARAMS_STAGE2 if key != "verbose"}
    abnormal_params = {
        key: CATBOOST_PARAMS_ABNORMAL_STAGE2[key] for key in CATBOOST_PARAMS_ABNORMAL_STAGE2 if key != "verbose"
    }
    power_band_table = _power_band_table(prod_test.get("by_power_band") or dict(), test.get("by_power_band") or dict())
    turbine_table = _turbine_table(val.get("by_turbine") or dict())
    reason_list = "\n".join(f"- {item}" for item in decision["reasons"])
    grid_md = "\n".join(grid_lines)

    files_changed = """
1. `src/gated_stage2.py` — three blend rules (`soft`, `hard`, `gated_soft`); validation-only selection; does not overwrite `models/stage2_model.joblib`.
2. `src/outage_classifier.py` — `predict_proba` restores the original row order after sorting.
3. `src/evaluating.py` — stopped-only, derated-only, normal-production, and actual-power-band slices; test correction-distribution plot.
4. `src/run_gated_correction.py` — snapshot, train, evaluate, accept/reject, and this report.
""".strip()

    md = f"""# Gated stop/derate correction

The hypothesis was that a separate abnormal-operation correction model, blended with the existing outage probability, would reduce stopped/derated error without damaging normal-production accuracy.

**Decision: {verdict}.** {keep}

## Files changed

{files_changed}

## Model configurations

Stage 1 was not changed: CatBoost RMSE, depth 5, monotone increasing on `ws_capped`, seed 42.

### Normal correction model

Trained on rows that are **not** stopped or derated at the target time.

```python
CatBoostRegressor(
    loss_function="Quantile:alpha=0.5",
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=3.0,
    random_seed=42,
    cat_features=["turbine_id", "state_label_lag1"],
    grow_policy="SymmetricTree",
    od_type="Iter",
    od_wait=100,
    verbose=100,
)
```

- Rows: {gated_report.get("normal_rows")}
- Best iteration: {gated_report.get("normal_best_iteration")}
- Target: `availability_correction` clipped to [0, 1.25]
- Features ({len(features)}): `{features}`
- Actual params: `{normal_params}`

### Abnormal correction model

Trained only on rows that are stopped or derated at the target time, using all five training turbines (1, 2, 3, 5, 6). No monotone constraint.

```python
CatBoostRegressor(
    loss_function="RMSE",
    iterations=1000,
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=5.0,
    random_seed=42,
    cat_features=["turbine_id", "state_label_lag1"],
    grow_policy="SymmetricTree",
    od_type="Iter",
    od_wait=50,
    verbose=100,
)
```

- Rows: {gated_report.get("abnormal_rows")}
- Turbines: {gated_report.get("abnormal_turbines")}
- Best iteration: {gated_report.get("abnormal_best_iteration")}
- Target: `availability_correction` clipped to [0, 1.25]
- Actual params: `{abnormal_params}`

The label `is_stopped_or_derated_next = 1` if `target_state ∈ {{stopped, derated}}` else `0` is used only for training and evaluation. It is not a feature. Event-based and power-based labels remain separate.

## Selected blending rule

Rule **{selected.get("blend")}**, threshold **{selected.get("threshold")}**, chosen on validation 2023.

```python
p_abnormal = outage_clf.predict_proba(X)[:, 1]
correction_normal = normal_stage2.predict(X)
correction_abnormal = abnormal_stage2.predict(X)
# soft: (1 - p) * normal + p * abnormal
# hard: abnormal if p >= threshold else normal
# gated_soft: soft if p >= threshold else normal
correction = np.clip(correction, 0, 1.25)
power_pred = np.clip(power_available * correction, 0, 2150)
```

{selected.get("note")}

Eligible on validation: **{selected.get("eligible")}**.

### Validation blend grid

{grid_md}

## Comparison versus current production

Current production: RMSE stage 1 + quantile stage 2 with `p_stopped_or_derated_next`, no NESO.

| Metric | Current production | Gated correction |
|---|---:|---:|
| Delivered validation MAE | {_fmt(prod_val_mae, 2, False, " kW")} | {_fmt(gated_val_mae, 2, False, " kW")} |
| Delivered validation skill | {_fmt(prod_val_skill, 3)} | {_fmt(gated_val_skill, 3)} |
| Delivered test MAE | {_fmt(prod_test_mae, 2, False, " kW")} | {_fmt(gated_test_mae, 2, False, " kW")} |
| Delivered test skill | {_fmt(prod_test_skill, 3)} | {_fmt(gated_test_skill, 3)} |
| Delivered test bias | {_fmt(prod_test_bias, 2, True, " kW")} | {_fmt(gated_test_bias, 2, True, " kW")} |
| Stopped/derated validation MAE | {_fmt(prod_stopped_val, 2, False, " kW")} | {_fmt(gated_stopped_val, 2, False, " kW")} |
| Stopped/derated test MAE | {_fmt(prod_stopped_test, 2, False, " kW")} | {_fmt(gated_stopped_test, 2, False, " kW")} |
| Stopped/derated test bias | {_fmt(prod_stopped_bias, 2, True, " kW")} | {_fmt(gated_stopped_bias, 2, True, " kW")} |
| Normal-production test MAE | {_fmt(prod_normal, 2, False, " kW")} | {_fmt(gated_normal, 2, False, " kW")} |
| Stage 2 correction MAE | {_fmt(prod_s2, 4)} | {_fmt(gated_s2, 4)} |
| Predicted share of corrections above 1 | {_pct(prod_pred_gt1)} | {_pct(gated_pred_gt1)} |
| Actual share of corrections above 1 | {_pct(prod_act_gt1)} | {_pct(gated_act_gt1)} |

## Stage 1 (unchanged)

Test, turbine 2, 2024.

- Overall MAE: {_fmt(_m(test.get("stage1_power"), "mae"), 2, False, " kW")}
- Overall bias: {_fmt(_m(test.get("stage1_power"), "bias"), 2, True, " kW")}
- Bias above 11 m/s: {_fmt(_m(test.get("stage1_high_wind"), "bias"), 2, True, " kW")}
- MAE above 11 m/s: {_fmt(_m(test.get("stage1_high_wind"), "mae"), 2, False, " kW")}

{_ws_table(test.get("stage1_by_ws_bin") or {})}

## Classifier (unchanged)

The existing outage classifier was not retrained.

- PR-AUC (validation): {clf_report.get("val_pr_auc")}
- Selected threshold: {clf_report.get("selected_threshold")}
- Precision: {clf_sel.get("precision")}
- Recall: {clf_sel.get("recall")}
- F1: {clf_sel.get("f1")}
- False-alarm rate: {clf_sel.get("false_alarm_rate")}
- Stopped recall (validation): {clf_report.get("val_recall_stopped")}
- Derated recall (validation): {clf_report.get("val_recall_derated")}

The classifier threshold is used as a reporting reference. Blend selection above is independent and uses validation delivered MAE.

## Stopped/derated error by event type

Test, turbine 2, 2024. Labels are the event/state labels; they are not merged with the power-based backup labels.

| Slice | Production MAE | Gated MAE | Production bias | Gated bias | Rows |
|---|---:|---:|---:|---:|---:|
| Stopped | {_fmt(_m(prod_test.get("stopped"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("stopped"), "mae"), 2, False, " kW")} | {_fmt(_m(prod_test.get("stopped"), "bias"), 2, True, " kW")} | {_fmt(_m(test.get("stopped"), "bias"), 2, True, " kW")} | {_m(test.get("stopped"), "rows")} |
| Derated | {_fmt(_m(prod_test.get("derated"), "mae"), 2, False, " kW")} | {_fmt(_m(test.get("derated"), "mae"), 2, False, " kW")} | {_fmt(_m(prod_test.get("derated"), "bias"), 2, True, " kW")} | {_fmt(_m(test.get("derated"), "bias"), 2, True, " kW")} | {_m(test.get("derated"), "rows")} |
| Stopped or derated | {_fmt(prod_stopped_test, 2, False, " kW")} | {_fmt(gated_stopped_test, 2, False, " kW")} | {_fmt(prod_stopped_bias, 2, True, " kW")} | {_fmt(gated_stopped_bias, 2, True, " kW")} | {_m(test.get("stopped_derated"), "rows")} |
| Normal production | {_fmt(prod_normal, 2, False, " kW")} | {_fmt(gated_normal, 2, False, " kW")} | {_fmt(_m(prod_test.get("normal_production"), "bias"), 2, True, " kW")} | {_fmt(_m(test.get("normal_production"), "bias"), 2, True, " kW")} | {_m(test.get("normal_production"), "rows")} |

![Error by operating state](gated_correction/stopped_derated_mae_by_event.png)

## Delivered MAE by actual power band

Test, turbine 2, 2024.

{power_band_table}

## Validation results by turbine

2023, turbines 1, 2, 3, 5, 6.

{turbine_table}

## Stage 2 correction distribution (test)

![Predicted vs actual correction](gated_correction/stage2_correction_distribution_test.png)

{correction_table}

## Decision notes

{reason_list}

Caps, split, and seed were held fixed: stage 2 ratio cap 1.25, delivered-power cap 2,150 kW, train through 2022, validation 2023, test turbine 2 in 2024, seed 42. Target-time state, availability, and actual power were not used as features.

## Saved artefacts

- `models/stage2_normal_gated.joblib`
- `models/stage2_abnormal_gated.joblib`
- `models/outage_clf_gated.joblib`
- `models/gated_blend.json`
- `output/gated_correction/`
- `output/gated_stop_derate_correction.md`
"""
    REPORT_PATH.write_text(md, encoding="utf-8")
    (RUN_DIR / "gated_stop_derate_correction.md").write_text(md, encoding="utf-8")
    log.info("wrote %s", REPORT_PATH)


def finalize(prod_slices: dict) -> int:
    save_run_specific_models()
    gated_eval = json.loads((RESULTS_DIR / "evaluation.json").read_text(encoding="utf-8"))
    gated_report = json.loads(GATED_REPORT_PATH.read_text(encoding="utf-8")) if GATED_REPORT_PATH.exists() else {}
    clf_report = json.loads(OUTAGE_REPORT.read_text(encoding="utf-8")) if OUTAGE_REPORT.exists() else {}
    _event_plot(prod_slices.get("test") or {}, gated_eval.get("test") or {}, RUN_DIR / "stopped_derated_mae_by_event.png")
    (RUN_DIR / "features.json").write_text(
        json.dumps({"features": gated_report.get("features"), "blend": gated_report.get("selected")}, indent=2),
        encoding="utf-8",
    )
    decision = decide(gated_eval, gated_report, prod_slices)
    (RUN_DIR / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    write_report(gated_eval, gated_report, prod_slices, decision, clf_report)
    if decision["accepted"]:
        save_inference_config(gated_correction=True, run_name="gated_correction")
        log.info("gated correction ACCEPTED; left as current inference stack")
    else:
        restore_production()
        log.info("gated correction REJECTED; production stack restored")
    return 0


def run(*, from_eval: bool = False) -> int:
    setup_logging("run_gated_correction")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    if from_eval:
        slices_path = SNAPSHOT_DIR / "production_slices.json"
        if not slices_path.exists() or not (RESULTS_DIR / "evaluation.json").exists():
            raise FileNotFoundError("Cannot resume: production snapshot or gated evaluation is missing")
        prod_slices = json.loads(slices_path.read_text(encoding="utf-8"))
        return finalize(prod_slices)

    snapshot_production()
    prod_slices = production_slices()
    (SNAPSHOT_DIR / "production_slices.json").write_text(json.dumps(prod_slices, indent=2), encoding="utf-8")

    configure_run(apply_stage1_cap=True, ratio_max=1.25, run_name=RUN_NAME)
    SETTINGS.neso_features = list(NESO_PRESET_NONE)
    SETTINGS.stage2_extra_features = [PROB_COL]
    SETTINGS.use_stage1_calibrator = False
    SETTINGS.gated_correction = False
    save_inference_config(
        stage1_calibrator=False,
        outage_prob_feature=True,
        gated_correction=False,
        neso_preset="none",
        neso_features=[],
        stage2_extra_features=[PROB_COL],
        run_name=RUN_NAME,
    )

    if run_gated():
        raise RuntimeError("Gated stage 2 training failed")
    SETTINGS.gated_correction = True
    if run_prediction():
        raise RuntimeError("Gated prediction failed")
    if run_evaluating():
        raise RuntimeError("Gated evaluation failed")
    return finalize(prod_slices)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the gated stop/derate correction.")
    parser.add_argument("--from-eval", action="store_true", help="Write the report from existing gated evaluation files")
    args = parser.parse_args()
    return run(from_eval=args.from_eval)


if __name__ == "__main__":
    raise SystemExit(main())
