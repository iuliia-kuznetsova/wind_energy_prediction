"""Three persistence rules. The primary one matches the template shift inside the split."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from src.config import EXCLUDE_TEST, NAIVE_LAG_MINUTES, RATED_KW, RESIDUAL_WS_LABELS, TECH_MAX_KW
from src.data_preprocessing import TRAIN_END, VAL_END
from src.evaluation import POWER_BANDS, _group_metrics, _pair, _power_band_metrics
from src.features_engineering_s1 import FEATURES_PATH
from src.logging_setup import setup_logging
from src.mlflow_tracking import log_evaluation
from src.paths import RESULTS_DIR
from src.wind_bins import ws_bin_expr

log = logging.getLogger("modelling_persistence")

GRID_ROWS = {"val": 315_360, "test": 52_704}
TEMPLATE_ROWS = {"val": 314_302, "test": 52_603}
TEMPLATE_MAE = {"val": 94.2661, "test": 98.3977}
TOLERANCE_KW = 0.01
STAGE_NOTE = "not applicable, single stage"
POPULATION = {
    "val": {
        "non_null_target": 314_308,
        "stopped": 6_476,
        "derated": 217,
        "stopped_derated": 6_693,
        "normal_production": 305_481,
        "low_power": 106_162,
    },
    "test": {
        "non_null_target": 52_604,
        "stopped": 379,
        "derated": 44,
        "stopped_derated": 423,
        "normal_production": 52_181,
        "low_power": 16_283,
    },
}
TRANSITIONS = (
    ("normal_to_normal", "normal", "normal"),
    ("normal_to_stopped", "normal", "stopped"),
    ("normal_to_derated", "normal", "derated"),
    ("stopped_to_normal", "stopped", "normal"),
    ("derated_to_normal", "derated", "normal"),
)
RAMP_BANDS = (
    (None, 50.0, "0-50"),
    (50.0, 200.0, "50-200"),
    (200.0, 500.0, "200-500"),
    (500.0, 1000.0, "500-1000"),
    (1000.0, None, ">1000"),
)


def _assign_split(frame: pl.DataFrame) -> pl.DataFrame:
    labelled = frame.with_columns(
        pl.when(pl.col("timestamp") < pl.lit(TRAIN_END))
        .then(pl.lit("train"))
        .when(pl.col("timestamp") < pl.lit(VAL_END))
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )
    excluded = (pl.col("split") == "test") & pl.col("turbine").is_in(list(EXCLUDE_TEST))
    return labelled.filter(~excluded)


def _with_strict_origin(frame: pl.DataFrame) -> pl.DataFrame:
    return (
        frame.sort(["turbine", "timestamp"])
        .with_columns(pl.col("turbine").cast(pl.Utf8).alias("turbine_id"))
        .with_columns(
            pl.col("power_actual").shift(1).over("turbine_id").alias("strict_origin"),
            pl.col("timestamp").shift(1).over("turbine_id").alias("strict_origin_timestamp"),
        )
        .with_columns(
            pl.col("strict_origin").clip(lower_bound=0.0, upper_bound=TECH_MAX_KW).alias("clipped_origin")
        )
    )


def _template_shift(split_df: pl.DataFrame) -> pl.DataFrame:
    labelled = split_df.filter(pl.col("power_actual").is_not_null()).sort(["turbine_id", "timestamp"])
    return labelled.with_columns(
        pl.col("power_actual").shift(1).over("turbine_id").alias("power_pred"),
        pl.col("timestamp").shift(1).over("turbine_id").alias("origin_timestamp"),
        pl.col("ws").shift(1).over("turbine_id").alias("origin_ws"),
        pl.col("wind_dir").shift(1).over("turbine_id").alias("origin_wind_dir"),
        pl.col("state").shift(1).over("turbine_id").alias("origin_state"),
    )


def _strict_mask() -> pl.Expr:
    lag = (pl.col("timestamp") - pl.col("strict_origin_timestamp")).dt.total_minutes()
    return (
        pl.col("power_actual").is_not_null()
        & pl.col("strict_origin").is_not_null()
        & (lag == NAIVE_LAG_MINUTES)
    )


def _population(frame: pl.DataFrame) -> dict:
    labelled = frame.filter(pl.col("power_actual").is_not_null())
    low_cut = 0.10 * RATED_KW
    return {
        "non_null_target": labelled.height,
        "stopped": labelled.filter(pl.col("state") == "stopped").height,
        "derated": labelled.filter(pl.col("state") == "derated").height,
        "stopped_derated": labelled.filter(pl.col("state").is_in(["stopped", "derated"])).height,
        "normal_production": labelled.filter(~pl.col("state").is_in(["stopped", "derated"])).height,
        "low_power": labelled.filter(pl.col("power_actual") < low_cut).height,
    }


def _with_norm(metrics: dict | None) -> dict | None:
    if not metrics:
        return None
    out = dict(metrics)
    out["mae_over_rated"] = round(out["mae"] / RATED_KW, 6)
    return out


def _by_ws(scored: pl.DataFrame) -> dict:
    binned = scored.filter(pl.col("origin_ws").is_not_null()).with_columns(
        ws_bin_expr(pl.col("origin_ws")).alias("ws_bin")
    )
    found = {}
    for part in binned.partition_by("ws_bin", maintain_order=True):
        label = str(part.get_column("ws_bin")[0])
        found[label] = _with_norm(_pair(part, "power_actual", "power_pred"))
    return {label: found[label] for label in RESIDUAL_WS_LABELS if label in found}


def _state_slices(scored: pl.DataFrame) -> dict:
    return {
        "stopped": _pair(scored.filter(pl.col("state") == "stopped"), "power_actual", "power_pred"),
        "derated": _pair(scored.filter(pl.col("state") == "derated"), "power_actual", "power_pred"),
        "stopped_derated": _pair(
            scored.filter(pl.col("state").is_in(["stopped", "derated"])),
            "power_actual",
            "power_pred",
        ),
        "normal_production": _pair(
            scored.filter(~pl.col("state").is_in(["stopped", "derated"])),
            "power_actual",
            "power_pred",
        ),
        "low_power": _pair(scored.filter(pl.col("power_actual") < 0.10 * RATED_KW), "power_actual", "power_pred"),
    }


def _sectors(scored: pl.DataFrame) -> tuple[dict, int]:
    null_rows = int(scored.select(pl.col("origin_wind_dir").is_null().sum()).item())
    wrapped = ((pl.col("origin_wind_dir") % 360.0) + 360.0) % 360.0
    sector = (wrapped / 30.0).floor().cast(pl.Int32)
    labelled = scored.filter(pl.col("origin_wind_dir").is_not_null()).with_columns(
        (
            sector.cast(pl.Utf8)
            + pl.lit(": ")
            + (sector * 30).cast(pl.Utf8)
            + pl.lit("-")
            + (sector * 30 + 30).cast(pl.Utf8)
        ).alias("sector")
    )
    return _group_metrics(labelled, "sector"), null_rows


def _transitions(scored: pl.DataFrame) -> tuple[dict, int]:
    out = {}
    covered = 0
    for name, origin, target in TRANSITIONS:
        part = scored.filter((pl.col("origin_state") == origin) & (pl.col("state") == target))
        metrics = _pair(part, "power_actual", "power_pred")
        out[name] = metrics
        covered += 0 if metrics is None else metrics["rows"]
    return out, scored.height - covered


def _ramps(scored: pl.DataFrame) -> dict:
    change = (pl.col("power_actual") - pl.col("power_pred")).abs()
    out = {}
    for lower, upper, label in RAMP_BANDS:
        part = scored
        if lower is not None:
            part = part.filter(change > lower)
        if upper is not None:
            part = part.filter(change <= upper)
        metrics = _pair(part, "power_actual", "power_pred")
        if metrics is None:
            continue
        metrics = dict(metrics)
        metrics["share"] = round(metrics["rows"] / max(scored.height, 1), 6)
        out[label] = metrics
    return out


def _error_distribution(scored: pl.DataFrame) -> dict:
    actual = scored.get_column("power_actual").to_numpy()
    predicted = scored.get_column("power_pred").to_numpy()
    absolute = np.abs(predicted - actual)
    residual = actual - predicted
    total = float(np.sum((actual - actual.mean()) ** 2))
    r2 = None if total == 0 else round(float(1.0 - np.sum(residual**2) / total), 4)
    if actual.size < 2 or float(np.std(actual)) == 0 or float(np.std(predicted)) == 0:
        pearson = None
    else:
        pearson = round(float(np.corrcoef(actual, predicted)[0, 1]), 4)
    return {
        "rows": int(actual.size),
        "median_abs_error": round(float(np.median(absolute)), 4),
        "p90_abs_error": round(float(np.percentile(absolute, 90)), 4),
        "p95_abs_error": round(float(np.percentile(absolute, 95)), 4),
        "p99_abs_error": round(float(np.percentile(absolute, 99)), 4),
        "max_abs_error": round(float(np.max(absolute)), 4),
        "r2": r2,
        "pearson": pearson,
        "mae_over_rated": round(float(np.mean(absolute)) / RATED_KW, 6),
    }


def _bootstrap(scored: pl.DataFrame) -> dict:
    weekly = (
        scored.with_columns(pl.col("timestamp").dt.strftime("%G-%V").alias("week"))
        .group_by("week")
        .agg(
            (pl.col("power_pred") - pl.col("power_actual")).abs().sum().alias("abs_sum"),
            pl.len().alias("rows"),
        )
        .sort("week")
    )
    sums = weekly.get_column("abs_sum").to_numpy()
    counts = weekly.get_column("rows").to_numpy().astype(np.float64)
    drawn = np.random.default_rng(42).integers(0, sums.size, size=(1000, sums.size))
    sample_mae = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    low, high = np.percentile(sample_mae, [2.5, 97.5])
    return {
        "n_weeks": int(sums.size),
        "n_boot": 1000,
        "seed": 42,
        "weighting": "row",
        "ci95": [round(float(low), 4), round(float(high), 4)],
    }


def _stale(scored: pl.DataFrame) -> dict:
    lag = (pl.col("timestamp") - pl.col("origin_timestamp")).dt.total_minutes()
    counted = scored.with_columns(lag.alias("lag_min"))
    exact = counted.filter(pl.col("lag_min") == NAIVE_LAG_MINUTES).height
    stale = counted.filter(pl.col("lag_min") > NAIVE_LAG_MINUTES)
    distribution = {
        str(int(row["lag_min"])): int(row["len"])
        for row in stale.group_by("lag_min").len().sort("lag_min").iter_rows(named=True)
    }
    return {
        "rows_lag_over_10": stale.height,
        "rows_lag_eq_10": exact,
        "lag_minutes_counts": distribution,
    }


def _headline(frame: pl.DataFrame, column: str) -> dict:
    metrics = _pair(frame, "power_actual", column)
    if metrics is None:
        raise RuntimeError(f"no scored rows for {column}")
    return metrics


def _split_metrics(scored: pl.DataFrame, split: str) -> dict:
    delivered = dict(_headline(scored, "power_pred"))
    delivered["persist_mae"] = delivered["mae"]
    delivered["skill_vs_persistence"] = 0.0
    scored = scored.with_columns(pl.col("timestamp").dt.year().alias("year"))
    sectors, sector_null = _sectors(scored)
    transitions, other = _transitions(scored)
    report = {
        "stage_note": STAGE_NOTE,
        "stage1_power": None,
        "stage1_high_wind": None,
        "stage1_by_ws_bin": None,
        "stage1_normal_production": None,
        "stage2_availability_correction": None,
        "stage2_availability_factor": None,
        "frac_actual_above_available": None,
        "persistence_template": {key: delivered[key] for key in ("rows", "mae", "rmse", "bias")},
        "delivered_power": delivered,
        "by_origin_ws_bin": _by_ws(scored),
        "by_power_band": _power_band_metrics(scored),
        "by_turbine": _group_metrics(scored, "turbine_id"),
        "by_year": _group_metrics(scored, "year"),
        "by_month": _group_metrics(scored, "month"),
        "by_hour": _group_metrics(scored, "hour"),
        "by_wind_direction_sector": sectors,
        "wind_direction_sector_null_rows": sector_null,
        "by_origin_state": _group_metrics(
            scored.with_columns(pl.col("origin_state").fill_null("null")),
            "origin_state",
        ),
        "by_state_transition": transitions,
        "other_transition_rows": other,
        "by_ramp": _ramps(scored),
        "error_distribution": _error_distribution(scored),
        "weekly_block_bootstrap": _bootstrap(scored),
        "stale_origin": _stale(scored),
    }
    if split == "val":
        report["delivered_excluding_turbine_4"] = _pair(
            scored.filter(pl.col("turbine_id") != "4"),
            "power_actual",
            "power_pred",
        )
    report.update(_state_slices(scored))
    return report


def _forecast(split_df: pl.DataFrame, shifted: pl.DataFrame) -> pl.DataFrame:
    origin = shifted.select("timestamp", "turbine_id", "power_pred", "origin_ws")
    joined = split_df.select("timestamp", "turbine_id", "power_actual", "state").join(
        origin, on=["timestamp", "turbine_id"], how="left"
    )
    scored = pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null()
    return joined.select(
        "timestamp",
        "turbine_id",
        "power_actual",
        "power_pred",
        pl.when(pl.col("power_pred").is_not_null()).then(pl.col("origin_ws")).otherwise(None).alias("wind_speed"),
        "state",
        pl.when(scored).then((pl.col("power_pred") - pl.col("power_actual")).abs()).otherwise(None).alias("abs_error"),
    )


def _variant_line(name: str, metrics: dict) -> str:
    return f"| {name} | {metrics['rows']} | {metrics['mae']} | {metrics['rmse']} | {metrics['bias']} |"


def _summary(report: dict) -> None:
    lines = [
        "# exp_00",
        "",
        "Status: REFERENCE. No parent. No model. Primary prediction: persistence_template.",
        "",
        "## Acceptance",
        "",
        report["acceptance"]["message"],
        "",
    ]
    for split in ("val", "test"):
        lines.extend(
            [
                f"## {split}",
                "",
                "| Variant | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |",
                "| --- | ---: | ---: | ---: | ---: |",
                _variant_line("persistence_template", report[split]["persistence_template"]),
                _variant_line("persistence_strict", report[split]["persistence_strict"]),
                _variant_line("persistence_clipped", report[split]["persistence_clipped"]),
                "",
            ]
        )
        stale = report[split]["stale_origin"]
        lines.append(
            f"Stale origin rows (lag over 10 min): {stale['rows_lag_over_10']}. "
            f"Lag exactly 10 min: {stale['rows_lag_eq_10']}."
        )
        lines.append("")
        lines.append("| Lag (min) | Rows |")
        lines.append("| ---: | ---: |")
        for lag, count in stale["lag_minutes_counts"].items():
            lines.append(f"| {lag} | {count} |")
        lines.append("")
    excluding = report["val"]["delivered_excluding_turbine_4"]
    lines.extend(
        [
            "## Validation delivered_excluding_turbine_4",
            "",
            f"Rows {excluding['rows']}, MAE {excluding['mae']}, RMSE {excluding['rmse']}, bias {excluding['bias']}.",
            "",
        ]
    )
    (RESULTS_DIR / "run_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _bars(path: Path, labels: list[str], val: list[float], test: list[float], title: str) -> None:
    fig, ax = plt.subplots(figsize=(10, 4))
    positions = np.arange(len(labels))
    width = 0.4
    ax.bar(positions - width / 2, val, width, label="val")
    ax.bar(positions + width / 2, test, width, label="test")
    ax.set_xticks(positions, labels, rotation=45, ha="right")
    ax.set_ylabel("MAE (kW)")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot(report: dict) -> list[Path]:
    paths = []
    labels = list(RESIDUAL_WS_LABELS)
    ws_path = RESULTS_DIR / "mae_by_origin_ws_bin.png"
    _bars(
        ws_path,
        labels,
        [report["val"]["by_origin_ws_bin"].get(label, {}).get("mae", 0.0) for label in labels],
        [report["test"]["by_origin_ws_bin"].get(label, {}).get("mae", 0.0) for label in labels],
        "Persistence MAE by origin wind-speed bin",
    )
    paths.append(ws_path)
    names = [name for name, _, _ in TRANSITIONS]
    tr_path = RESULTS_DIR / "mae_by_transition.png"
    _bars(
        tr_path,
        names,
        [(report["val"]["by_state_transition"].get(name) or {}).get("mae", 0.0) for name in names],
        [(report["test"]["by_state_transition"].get(name) or {}).get("mae", 0.0) for name in names],
        "Persistence MAE by state transition",
    )
    paths.append(tr_path)
    return paths


def _acceptance(report: dict) -> dict:
    problems = []
    template = {}
    for split in ("val", "test"):
        got = report[split]["persistence_template"]
        row_delta = got["rows"] - TEMPLATE_ROWS[split]
        mae_delta = round(got["mae"] - TEMPLATE_MAE[split], 4)
        template[split] = {"rows": got["rows"], "mae": got["mae"], "row_delta": row_delta, "mae_delta": mae_delta}
        if row_delta != 0 or abs(mae_delta) > TOLERANCE_KW:
            problems.append(
                f"{split} persistence_template rows {got['rows']} (expected {TEMPLATE_ROWS[split]}, delta {row_delta}), "
                f"MAE {got['mae']} (reference {TEMPLATE_MAE[split]}, delta {mae_delta})"
            )
        population = report[split]["target_population"]
        mismatches = {
            key: (population[key], POPULATION[split][key])
            for key in POPULATION[split]
            if population[key] != POPULATION[split][key]
        }
        template[split]["population"] = population
        if mismatches:
            problems.append(f"{split} non-null-target slices differ: {mismatches}")
        if report[split]["grid_rows"] != GRID_ROWS[split]:
            problems.append(f"{split} grid rows {report[split]['grid_rows']} (expected {GRID_ROWS[split]})")
    message = "persistence_template and non-null-target checks passed" if not problems else "; ".join(problems)
    return {
        "tolerance_kw": TOLERANCE_KW,
        "template_rows_expected": TEMPLATE_ROWS,
        "template_mae_reference": TEMPLATE_MAE,
        "population_expected": POPULATION,
        "details": template,
        "passed": not problems,
        "message": message,
    }


def run() -> dict:
    setup_logging("modelling_persistence")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}")
    prepared = _assign_split(_with_strict_origin(pl.read_parquet(FEATURES_PATH)))
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {
        "run_name": "exp_00",
        "status": "REFERENCE",
        "parent": None,
        "naive_lag_minutes": NAIVE_LAG_MINUTES,
        "rated_kw": RATED_KW,
        "tech_max_kw": TECH_MAX_KW,
        "stage_note": STAGE_NOTE,
    }
    for split in ("val", "test"):
        part = prepared.filter(pl.col("split") == split)
        shifted = _template_shift(part)
        scored = shifted.filter(pl.col("power_pred").is_not_null())
        strict = part.filter(_strict_mask())
        _forecast(part, shifted).write_parquet(RESULTS_DIR / f"forecast_{split}.parquet")
        block = _split_metrics(scored, split)
        block["persistence_strict"] = _headline(strict, "strict_origin")
        block["persistence_clipped"] = _headline(strict, "clipped_origin")
        block["target_population"] = _population(part)
        block["grid_rows"] = part.height
        report[split] = block
        log.info(
            "%s template %s strict %s clipped %s population %s",
            split,
            block["persistence_template"],
            block["persistence_strict"],
            block["persistence_clipped"],
            block["target_population"],
        )
    report["acceptance"] = _acceptance(report)
    log.info("acceptance %s", report["acceptance"]["message"])
    metrics_path = RESULTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _summary(report)
    plots = _plot(report)
    log_evaluation(report, metrics_path)
    import mlflow

    for path in plots:
        mlflow.log_artifact(str(path))
    return report["acceptance"]
