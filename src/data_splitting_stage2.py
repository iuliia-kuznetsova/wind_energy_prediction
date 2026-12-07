"""

Split the stage 2 feature table into train, validation and test.

Every timestamp is kept. Years and turbines are filtered the same way as stage 1:
train through 2022, validation 2023, test 2024. Turbines excluded from training are
also excluded from validation.

Usage:
    python src/data_splitting_stage2.py

"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import MIN_DENOM_FRAC, NESO_PRESET_FULL, RATED_KW, SETTINGS
from src.data_preprocessing import (
    DEFAULT_EXCLUDE_TEST,
    DEFAULT_EXCLUDE_TRAIN,
    PREP_DIR,
    TRAIN_END,
    VAL_END,
    turbine_id_list,
)
from src.features_engineering_stage1 import turbine_id, year_list
from src.features_engineering_stage2 import FEATURES_STAGE2_PATH, STAGE2_COLUMNS
from src.logging_setup import setup_logging

log = logging.getLogger("data_splitting_stage2")

DEFAULT_EXCLUDE_YEARS = (2016, 2017)


def stage2_frame(df: pl.DataFrame) -> pl.DataFrame:
    return df.select(
        pl.col("timestamp"),
        turbine_id(),
        "availability_factor",
        "availability_correction",
        "month",
        "week",
        "hour",
        "day_of_week",
        "is_weekend",
        "is_holiday",
        "is_daytime",
        pl.col("_ws_origin").alias("wind_speed"),
        pl.col("_wd_sin_origin").alias("wind_direction_sin"),
        pl.col("_wd_cos_origin").alias("wind_direction_cos"),
        pl.col("_temp_origin").alias("air_temperature"),
        pl.col("_density_origin").alias("air_density"),
        pl.col("_gust_origin").alias("wind_gust"),
        "wind_speed_std_30m",
        pl.col("_rotor_origin").alias("rotor_speed"),
        pl.col("_pitch_origin").alias("pitch_angle"),
        pl.col("_yaw_origin").alias("yaw_error"),
        "availability_lag1",
        "availability_lag6",
        "availability_lag144",
        "availability_roll_6h_mean",
        "availability_roll_6h_std",
        "availability_roll_24h_mean",
        "availability_roll_24h_std",
        "state_label_lag1",
        "farm_availability_others",
        "farm_power_others_total",
        "turbine_availability_rank_lag1",
        "farm_wind_speed_mean",
        "farm_wind_direction_sin",
        "farm_wind_direction_cos",
        pl.col("_ws_origin").alias("wind_speed_forecast_t1"),
        "wind_speed_ramp_1h",
        "temperature_min_6h",
        "icing_risk_flag",
        "high_wind_flag",
        "maintenance_flag",
        "constraint_flag",
        "days_since_last_stop",
        "recent_stop_count_6h",
        "recent_stop_count_24h",
        "current_stop_duration_hours",
        "time_since_last_curtailment",
        *NESO_PRESET_FULL,
    ).select(STAGE2_COLUMNS)


def drop_years(df: pl.DataFrame, years: tuple[int, ...]) -> pl.DataFrame:
    if not years:
        return df
    return df.filter(~pl.col("year").is_in(list(years)))


def assign_split(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.when(pl.col("timestamp") < pl.lit(TRAIN_END))
        .then(pl.lit("train"))
        .when(pl.col("timestamp") < pl.lit(VAL_END))
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def filter_excluded_turbines(
    df: pl.DataFrame,
    exclude_train: tuple[int, ...],
    exclude_test: tuple[int, ...],
) -> pl.DataFrame:
    excluded = (
        (pl.col("split").is_in(["train", "val"]) & pl.col("turbine").is_in(list(exclude_train)))
        | ((pl.col("split") == "test") & pl.col("turbine").is_in(list(exclude_test)))
    )
    return df.filter(~excluded)


def clipping_report(df: pl.DataFrame) -> dict:
    threshold = MIN_DENOM_FRAC * RATED_KW
    ratio_max = SETTINGS.ratio_max
    raw = pl.col("power_actual") / pl.col("power_available").clip(lower_bound=1e-6)
    above = (
        pl.col("power_available").is_not_null()
        & pl.col("power_actual").is_not_null()
        & (pl.col("power_available") >= threshold)
    )
    stats = df.select(
        pl.len().alias("rows"),
        above.sum().alias("rows_above_threshold"),
        (above & (raw < 0)).sum().alias("clipped_to_0"),
        (above & (raw > 1)).sum().alias("raw_above_1"),
        (above & (raw > ratio_max)).sum().alias("clipped_to_ratio_max"),
        (above & (pl.col("power_actual") > pl.col("power_available"))).sum().alias("actual_above_available"),
        (pl.col("power_available").is_not_null() & (pl.col("power_available") < threshold)).sum().alias("low_wind_guard"),
        pl.col("availability_correction").is_null().sum().alias("target_null"),
        (pl.col("availability_correction") > 1).sum().alias("correction_gt_1"),
    ).row(0, named=True)
    above_n = int(stats["rows_above_threshold"])
    labelled = max(df.height - int(stats["target_null"]), 1)
    return {
        "threshold_kw": threshold,
        "ratio_max": ratio_max,
        "rows": int(stats["rows"]),
        "rows_above_threshold": above_n,
        "clipped_to_0": int(stats["clipped_to_0"]),
        "raw_above_1": int(stats["raw_above_1"]),
        "share_raw_above_1_among_stable_ratios": None if above_n == 0 else round(int(stats["raw_above_1"]) / above_n, 6),
        "clipped_to_ratio_max": int(stats["clipped_to_ratio_max"]),
        "actual_above_available": int(stats["actual_above_available"]),
        "share_actual_above_available": round(int(stats["actual_above_available"]) / max(df.height, 1), 6),
        "low_wind_guard_rows": int(stats["low_wind_guard"]),
        "target_null": int(stats["target_null"]),
        "correction_gt_1": int(stats["correction_gt_1"]),
        "share_correction_gt_1": round(int(stats["correction_gt_1"]) / labelled, 6),
        "power_available_source": "stage 1 model prediction (OOF on the training period)",
        "note": (
            "availability_factor is [0, 1] for reporting. availability_correction is "
            f"[0, {ratio_max}] and is the stage 2 target. Values above 1 correct "
            "stage 1 under-prediction, not physical availability above 100%."
        ),
    }


def run(
    exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS,
    exclude_train: tuple[int, ...] = DEFAULT_EXCLUDE_TRAIN,
    exclude_test: tuple[int, ...] = DEFAULT_EXCLUDE_TEST,
) -> int:
    setup_logging("data_splitting_stage2")
    if not FEATURES_STAGE2_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_STAGE2_PATH}. Run src/features_engineering_stage2.py first.")
    df = pl.read_parquet(FEATURES_STAGE2_PATH)
    before = df.height
    df = drop_years(df, exclude_years)
    removed = before - df.height
    df = assign_split(df)
    df = filter_excluded_turbines(df, exclude_train, exclude_test)
    if df.filter(pl.col("split") == "train").height == 0 or df.filter(pl.col("split") == "test").height == 0:
        log.error("Year or turbine exclusion left the training or test split empty")
        return 1
    counts = {}
    for split in ("train", "val", "test"):
        stage2 = stage2_frame(df.filter(pl.col("split") == split)).sort(["timestamp"])
        if stage2.columns != STAGE2_COLUMNS:
            raise RuntimeError("Stage 2 columns are not in the requested order")
        path = PREP_DIR / f"stage2_{split}.parquet"
        stage2.write_parquet(path)
        counts[split] = stage2.height
        log.info("wrote %s  %s rows", path.name, f"{stage2.height:,}")
    report = {
        "excluded_years": list(exclude_years),
        "rows_removed_by_year_exclusion": removed,
        "excluded_from_train_and_validation": list(exclude_train),
        "excluded_from_test": list(exclude_test),
        "rows": counts,
        "availability_factor": clipping_report(df),
        "time_split": {"train": "through 2022", "validation": "2023", "test": "2024"},
    }
    (PREP_DIR / "split_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("year exclusion removed %s rows", f"{removed:,}")
    log.info("availability factor: %s", report["availability_factor"])
    return 0


def main(
    exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS,
    exclude_train: tuple[int, ...] = DEFAULT_EXCLUDE_TRAIN,
    exclude_test: tuple[int, ...] = DEFAULT_EXCLUDE_TEST,
) -> int:
    return run(exclude_years=exclude_years, exclude_train=exclude_train, exclude_test=exclude_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split stage 2 Kelmarsh data into train, validation and test.")
    parser.add_argument("--exclude-years", type=year_list, default=DEFAULT_EXCLUDE_YEARS, metavar="YEARS")
    parser.add_argument("--exclude-train", type=turbine_id_list, default=DEFAULT_EXCLUDE_TRAIN, metavar="IDS")
    parser.add_argument("--exclude-test", type=turbine_id_list, default=DEFAULT_EXCLUDE_TEST, metavar="IDS")
    args = parser.parse_args()
    raise SystemExit(
        main(
            exclude_years=args.exclude_years,
            exclude_train=args.exclude_train,
            exclude_test=args.exclude_test,
        )
    )
