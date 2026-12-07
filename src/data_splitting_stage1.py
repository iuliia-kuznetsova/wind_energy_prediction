"""

Split the stage 1 feature table into train, validation and test.

Logical flow:
1. Read ``data/prep/features.parquet``
2. Keep normal, unconstrained intervals
3. Drop the selected years
4. Cut train through 2022, validation 2023, test 2024
5. Drop turbines excluded from training and validation, and turbines excluded from test
6. Write ``stage1_train.parquet``, ``stage1_val.parquet``, ``stage1_test.parquet``

Usage:
    python src/data_splitting_stage1.py
    python src/data_splitting_stage1.py --exclude-years "" --exclude-train "" --exclude-test ""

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

from src.data_preprocessing import (
    DEFAULT_EXCLUDE_TEST,
    DEFAULT_EXCLUDE_TRAIN,
    PREP_DIR,
    TRAIN_END,
    VAL_END,
    turbine_id_list,
)
from src.features_engineering_stage1 import (
    FEATURES_PATH,
    STAGE1_COLUMNS,
    turbine_id,
    year_list,
)
from src.logging_setup import setup_logging

log = logging.getLogger("data_splitting_stage1")

DEFAULT_EXCLUDE_YEARS = (2016, 2017)


def stage1_frame(df: pl.DataFrame) -> pl.DataFrame:
    unconstrained = (
        (pl.col("state") == "normal")
        & (pl.col("is_alarm") == 0)
        & (pl.col("is_stop") == 0)
        & (pl.col("is_curtailment") == 0)
        & (pl.col("maint_scheduled") == 0)
        & (pl.col("maint_forced") == 0)
        & pl.col("power_actual").is_not_null()
        & (pl.col("power_actual") >= 0)
        & pl.col("ws").is_not_null()
        & (pl.col("ws") >= 0)
    )
    return (
        df.filter(unconstrained)
        .select(
            pl.col("timestamp"),
            turbine_id(),
            "power_actual",
            "month_sin",
            "month_cos",
            "week",
            "day_of_year_sin",
            "day_of_year_cos",
            pl.col("ws").alias("wind_speed"),
            "ws_capped",
            "wind_direction_sin",
            "wind_direction_cos",
            pl.col("temp_c").alias("air_temperature"),
            "air_temperature_lag144",
            "air_pressure",
            "air_density",
            "air_turbulence",
            "wind_gust",
            "ws_week_clim",
            pl.col("rotor_rpm").alias("rotor_speed"),
            pl.col("pitch").alias("pitch_angle"),
            "nacelle_direction_sin",
            "nacelle_direction_cos",
            "yaw_error",
            "ws_lag1",
            "ws_lag2",
            "ws_lag3",
            "ws_lag6",
            "ws_lag144",
            "wd_changed_1d",
            "ws_vol_30m",
            "ws_mean_1h",
            "ws_trend_1h",
            "ws_ramp_3h",
            "ws_mean_6h",
            "ws_mean_24h",
        )
        .select(STAGE1_COLUMNS)
    )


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
    """Drop training exclusions from train and validation, and test exclusions from test."""
    excluded = (
        (pl.col("split").is_in(["train", "val"]) & pl.col("turbine").is_in(list(exclude_train)))
        | ((pl.col("split") == "test") & pl.col("turbine").is_in(list(exclude_test)))
    )
    return df.filter(~excluded)


def run(
    exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS,
    exclude_train: tuple[int, ...] = DEFAULT_EXCLUDE_TRAIN,
    exclude_test: tuple[int, ...] = DEFAULT_EXCLUDE_TEST,
) -> int:
    setup_logging("data_splitting_stage1")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}. Run src/features_engineering_stage1.py first.")
    df = pl.read_parquet(FEATURES_PATH)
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
        stage1 = stage1_frame(df.filter(pl.col("split") == split)).sort(["timestamp"])
        if stage1.columns != STAGE1_COLUMNS:
            raise RuntimeError("Stage 1 columns are not in the requested order")
        path = PREP_DIR / f"stage1_{split}.parquet"
        stage1.write_parquet(path)
        counts[split] = stage1.height
        log.info("wrote %s  %s rows", path.name, f"{stage1.height:,}")
    report = {
        "excluded_years": list(exclude_years),
        "rows_removed_by_year_exclusion": removed,
        "excluded_from_train_and_validation": list(exclude_train),
        "excluded_from_test": list(exclude_test),
        "rows": counts,
        "time_split": {"train": "through 2022", "validation": "2023", "test": "2024"},
    }
    (PREP_DIR / "split_report_stage1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("year exclusion removed %s rows", f"{removed:,}")
    return 0


def main(
    exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS,
    exclude_train: tuple[int, ...] = DEFAULT_EXCLUDE_TRAIN,
    exclude_test: tuple[int, ...] = DEFAULT_EXCLUDE_TEST,
) -> int:
    return run(exclude_years=exclude_years, exclude_train=exclude_train, exclude_test=exclude_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split stage 1 Kelmarsh data into train, validation and test.")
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
