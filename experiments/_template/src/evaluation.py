"""

Score the validation and test predictions.

Stage 1 is scored on available power versus actual power on normal rows.
Stage 2 is scored on the availability correction.
The product of the two predictions is scored against actual power on every stage 2 row
that has a measured power.

"""

from __future__ import annotations

import json
import logging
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
    HIGH_WIND_EVAL_MS,
    LOW_POWER_FRAC,
    RANDOM_STATE,
    RATED_KW,
    RESIDUAL_WS_LABELS,
    SETTINGS,
    require_columns,
)
from src.data_preprocessing import PREP_DIR
from src.features_engineering_s1 import FEATURES_PATH
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_evaluation
from src.wind_bins import ws_bin_expr

log = logging.getLogger("evaluating")

from src.paths import ROOT, RESULTS_DIR
OUTPUT_DIR = RESULTS_DIR


def regression_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    error = predicted - actual
    return {
        "rows": int(actual.size),
        "mae": round(float(np.mean(np.abs(error))), 4),
        "rmse": round(float(np.sqrt(np.mean(error**2))), 4),
        "bias": round(float(np.mean(error)), 4),
    }


def _pair(frame: pl.DataFrame, actual: str, predicted: str) -> dict | None:
    clean = frame.filter(pl.col(actual).is_not_null() & pl.col(predicted).is_not_null())
    if clean.height == 0:
        return None
    return regression_metrics(clean.get_column(actual).to_numpy(), clean.get_column(predicted).to_numpy())


def _skill(model_mae: float | None, persist_mae: float | None) -> float | None:
    if model_mae is None or persist_mae is None or persist_mae == 0:
        return None
    return round(float(1.0 - model_mae / persist_mae), 4)


def _group_metrics(frame: pl.DataFrame, key: str) -> dict:
    out = {}
    for part in frame.partition_by(key, maintain_order=True):
        label = str(part.get_column(key)[0])
        metrics = _pair(part, "power_actual", "power_pred")
        if metrics:
            out[label] = metrics
    return dict(sorted(out.items()))


def _correction_histogram(series: pl.Series) -> dict:
    values = series.drop_nulls().to_numpy()
    if values.size == 0:
        return {"rows": 0}
    bins = np.linspace(0.0, max(float(SETTINGS.ratio_max), 1.0), 26)
    counts, edges = np.histogram(values, bins=bins)
    return {
        "rows": int(values.size),
        "mean": round(float(values.mean()), 4),
        "share_gt_1": round(float((values > 1.0).mean()), 6),
        "share_eq_ratio_max": round(float(np.isclose(values, SETTINGS.ratio_max).mean()), 6),
        "bins": edges.round(4).tolist(),
        "counts": counts.astype(int).tolist(),
    }


def _write_plots(run_dir: Path, stage1: dict[str, pl.DataFrame], forecast: dict[str, pl.DataFrame]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    test_s1 = stage1.get("test")
    if test_s1 is not None and test_s1.height:
        fig, ax = plt.subplots(figsize=(6, 5))
        sample = test_s1.sample(n=min(8000, test_s1.height), seed=42)
        ax.hexbin(
            sample.get_column("power_actual").to_numpy(),
            sample.get_column("power_pred").to_numpy(),
            gridsize=40,
            mincnt=1,
            cmap="viridis",
            bins="log",
        )
        lim = max(
            float(sample.get_column("power_actual").max()),
            float(sample.get_column("power_pred").max()),
        )
        ax.plot([0, lim], [0, lim], color="white", linestyle="--", lw=1)
        ax.set_xlabel("power_actual (kW)")
        ax.set_ylabel("stage 1 power_pred (kW)")
        ax.set_title(f"{SETTINGS.run_name}: stage 1 calibration (test)")
        fig.tight_layout()
        fig.savefig(run_dir / "stage1_calibration_test.png", dpi=120)
        plt.close(fig)

        if "wind_speed" in test_s1.columns:
            ws = test_s1.get_column("wind_speed").to_numpy()
            residual = test_s1.get_column("power_pred").to_numpy() - test_s1.get_column("power_actual").to_numpy()
            edges = np.arange(0.0, 26.0, 2.0)
            index = np.digitize(ws, edges, right=False) - 1
            labels = [f"{int(edges[i])}-{int(edges[i+1])}" for i in range(len(edges) - 1)]
            means = []
            names = []
            for i, label in enumerate(labels):
                mask = (index == i) & np.isfinite(residual) & np.isfinite(ws)
                if mask.any():
                    names.append(label)
                    means.append(float(residual[mask].mean()))
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.bar(names, means, color="steelblue")
            ax.axhline(0, color="black", lw=0.8)
            ax.set_xlabel("wind speed (m/s)")
            ax.set_ylabel("mean residual (kW)")
            ax.set_title(f"{SETTINGS.run_name}: stage 1 residual by wind-speed bin (test)")
            plt.xticks(rotation=30)
            fig.tight_layout()
            fig.savefig(run_dir / "stage1_residual_by_ws_test.png", dpi=120)
            plt.close(fig)

    train_path = PREP_DIR / "stage2_train.parquet"
    if train_path.exists():
        train = pl.read_parquet(train_path)
        if "availability_correction" in train.columns:
            values = train.get_column("availability_correction").drop_nulls().to_numpy()
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(values, bins=40, color="darkorange", range=(0, max(SETTINGS.ratio_max, 1.0)))
            ax.axvline(1.0, color="black", linestyle="--", lw=1, label="1.0")
            ax.set_xlabel("availability_correction")
            ax.set_ylabel("rows")
            ax.set_title(f"{SETTINGS.run_name}: train availability_correction (ratio_max={SETTINGS.ratio_max})")
            ax.legend()
            fig.tight_layout()
            fig.savefig(run_dir / "availability_correction_hist.png", dpi=120)
            plt.close(fig)

    test_fc = forecast.get("test")
    if (
        test_fc is not None
        and "availability_correction" in test_fc.columns
        and "availability_correction_pred" in test_fc.columns
    ):
        actual = test_fc.get_column("availability_correction").drop_nulls().to_numpy()
        pred = test_fc.get_column("availability_correction_pred").drop_nulls().to_numpy()
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(actual, bins=40, range=(0, max(SETTINGS.ratio_max, 1.0)), alpha=0.55, color="steelblue", label="actual")
        ax.hist(pred, bins=40, range=(0, max(SETTINGS.ratio_max, 1.0)), alpha=0.55, color="darkorange", label="predicted")
        ax.axvline(1.0, color="black", linestyle="--", lw=1)
        ax.set_xlabel("availability_correction")
        ax.set_ylabel("rows")
        ax.set_title(f"{SETTINGS.run_name}: stage 2 correction distribution (test)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(run_dir / "stage2_correction_distribution_test.png", dpi=120)
        plt.close(fig)


def _stage1_by_ws_bin(stage1: pl.DataFrame) -> dict:
    if "wind_speed" not in stage1.columns:
        return {}
    binned = stage1.with_columns(ws_bin_expr(pl.col("wind_speed")).alias("ws_bin"))
    out = {}
    for part in binned.partition_by("ws_bin", maintain_order=True):
        label = str(part.get_column("ws_bin")[0])
        metrics = _pair(part, "power_actual", "power_pred")
        if metrics:
            out[label] = metrics
    return {label: out[label] for label in RESIDUAL_WS_LABELS if label in out}


POWER_BANDS = [
    (None, 50.0, "<=50"),
    (50.0, 205.0, "50-205"),
    (205.0, 500.0, "205-500"),
    (500.0, 1000.0, "500-1000"),
    (1000.0, 1500.0, "1000-1500"),
    (1500.0, None, ">1500"),
]


def _power_band_metrics(frame: pl.DataFrame) -> dict:
    out = {}
    power = pl.col("power_actual")
    for lower, upper, label in POWER_BANDS:
        part = frame
        if lower is not None:
            part = part.filter(power > lower)
        if upper is not None:
            part = part.filter(power <= upper)
        metrics = _pair(part, "power_actual", "power_pred")
        if metrics:
            out[label] = metrics
    return out


def _share_gt_1(frame: pl.DataFrame, column: str) -> float | None:
    if column not in frame.columns:
        return None
    values = frame.get_column(column).drop_nulls().to_numpy()
    if values.size == 0:
        return None
    return round(float((values > 1.0).mean()), 6)


def _split_report(stage1: pl.DataFrame, forecast: pl.DataFrame, states: pl.DataFrame) -> dict:
    require_columns(forecast.columns, ["power_actual", "power_pred", "power_available"], "forecast")
    labelled = forecast.filter(pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null())
    delivered = _pair(labelled, "power_actual", "power_pred")
    persist = (
        labelled.sort(["turbine_id", "timestamp"])
        .with_columns(pl.col("power_actual").shift(1).over("turbine_id").alias("persist_pred"))
        .filter(pl.col("persist_pred").is_not_null())
    )
    persist_metrics = _pair(persist, "power_actual", "persist_pred")
    if delivered and persist_metrics:
        delivered["persist_mae"] = persist_metrics["mae"]
        delivered["skill_vs_persistence"] = _skill(delivered["mae"], persist_metrics["mae"])

    high_wind = None
    if "wind_speed" in stage1.columns:
        high = stage1.filter(pl.col("wind_speed") > HIGH_WIND_EVAL_MS)
        high_wind = _pair(high, "power_actual", "power_pred")

    above = labelled.filter(
        pl.col("power_available").is_not_null() & (pl.col("power_actual") > pl.col("power_available"))
    )
    low_cut = LOW_POWER_FRAC * RATED_KW
    low = labelled.filter(pl.col("power_actual") < low_cut)

    joined = labelled.join(states, on=["timestamp", "turbine_id"], how="left")
    stopped_derated = joined.filter(pl.col("state").is_in(["stopped", "derated"]))
    stopped_only = joined.filter(pl.col("state") == "stopped")
    derated_only = joined.filter(pl.col("state") == "derated")
    normal_production = joined.filter(~pl.col("state").is_in(["stopped", "derated"]))

    stage2_correction = None
    if "availability_correction" in forecast.columns and "availability_correction_pred" in forecast.columns:
        stage2_correction = _pair(forecast, "availability_correction", "availability_correction_pred")
    stage2_factor = None
    if "availability_factor" in forecast.columns and "availability_factor_pred" in forecast.columns:
        stage2_factor = _pair(forecast, "availability_factor", "availability_factor_pred")

    with_year = labelled.with_columns(pl.col("timestamp").dt.year().alias("year"))
    return {
        "stage1_power": _pair(stage1, "power_actual", "power_pred"),
        "stage1_high_wind": high_wind,
        "stage1_by_ws_bin": _stage1_by_ws_bin(stage1),
        "stage1_normal_production": _pair(
            stage1.with_columns(pl.col("turbine_id").cast(pl.Utf8))
            .join(states.with_columns(pl.col("turbine_id").cast(pl.Utf8)), on=["timestamp", "turbine_id"], how="left")
            .filter(~pl.col("state").is_in(["stopped", "derated"])),
            "power_actual",
            "power_pred",
        ),
        "stage2_availability_correction": stage2_correction,
        "stage2_availability_factor": stage2_factor,
        "correction_share_gt_1": {
            "actual": _share_gt_1(forecast, "availability_correction"),
            "predicted": _share_gt_1(forecast, "availability_correction_pred"),
        },
        "predicted_correction": (
            _correction_histogram(forecast.get_column("availability_correction_pred"))
            if "availability_correction_pred" in forecast.columns
            else None
        ),
        "actual_correction": (
            _correction_histogram(forecast.get_column("availability_correction"))
            if "availability_correction" in forecast.columns
            else None
        ),
        "delivered_power": delivered,
        "delivered_excluding_turbine_4": _pair(
            labelled.filter(pl.col("turbine_id").cast(pl.Utf8) != "4"),
            "power_actual",
            "power_pred",
        ),
        "frac_actual_above_available": {
            "rows": labelled.height,
            "count": above.height,
            "share": round(above.height / max(labelled.height, 1), 6),
        },
        "low_power": _pair(low, "power_actual", "power_pred"),
        "stopped_derated": _pair(stopped_derated, "power_actual", "power_pred"),
        "stopped": _pair(stopped_only, "power_actual", "power_pred"),
        "derated": _pair(derated_only, "power_actual", "power_pred"),
        "normal_production": _pair(normal_production, "power_actual", "power_pred"),
        "by_power_band": _power_band_metrics(labelled),
        "by_turbine": _group_metrics(labelled, "turbine_id"),
        "by_year": _group_metrics(with_year, "year"),
    }


def run() -> int:
    setup_logging("evaluating")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}")
    states = pl.read_parquet(FEATURES_PATH).select(
        "timestamp",
        pl.col("turbine").cast(pl.Utf8).alias("turbine_id"),
        "state",
    )
    report: dict = {
        "run_name": SETTINGS.run_name,
        "apply_stage1_cap": SETTINGS.apply_stage1_cap,
        "ratio_max": SETTINGS.ratio_max,
        "rated_kw": RATED_KW,
        "high_wind_ms": HIGH_WIND_EVAL_MS,
        "low_power_kw": LOW_POWER_FRAC * RATED_KW,
        "random_state": RANDOM_STATE,
    }
    stage1_frames: dict[str, pl.DataFrame] = {}
    forecast_frames: dict[str, pl.DataFrame] = {}
    for split in ("val", "test"):
        stage1_path = RESULTS_DIR / f"stage1_{split}_predictions.parquet"
        forecast_path = RESULTS_DIR / f"forecast_{split}.parquet"
        if not stage1_path.exists() or not forecast_path.exists():
            raise FileNotFoundError(f"Missing predictions for {split}. Run src/prediction.py first.")
        stage1 = pl.read_parquet(stage1_path)
        forecast = pl.read_parquet(forecast_path)
        require_columns(stage1.columns, ["power_actual", "power_pred"], f"stage1_{split}_predictions")
        if "wind_speed" not in stage1.columns:
            split_file = PREP_DIR / f"stage1_{split}.parquet"
            if not split_file.exists() or "wind_speed" not in pl.read_parquet(split_file).columns:
                raise RuntimeError(f"wind_speed is missing from stage 1 {split} predictions and the split file")
            extra = pl.read_parquet(split_file).select("timestamp", "turbine_id", "wind_speed")
            stage1 = stage1.join(extra, on=["timestamp", "turbine_id"], how="left")
        stage1_frames[split] = stage1
        forecast_frames[split] = forecast
        report[split] = _split_report(stage1, forecast, states)
        log.info("%s delivered %s", split, report[split]["delivered_power"])

    train_path = PREP_DIR / "stage2_train.parquet"
    if train_path.exists():
        train = pl.read_parquet(train_path)
        if "availability_correction" in train.columns:
            report["train_availability_correction"] = _correction_histogram(train.get_column("availability_correction"))

    run_dir = OUTPUT_DIR / SETTINGS.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_plots(run_dir, stage1_frames, forecast_frames)
    path = RESULTS_DIR / "evaluation.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (run_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    split_report = PREP_DIR / "split_report.json"
    if split_report.exists():
        (run_dir / "split_report.json").write_bytes(split_report.read_bytes())
    log_evaluation(report, path)
    log.info("wrote %s", path.name)
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
