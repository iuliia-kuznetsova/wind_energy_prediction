"""

Stage 2 features on the full series in ``data/prep/features.parquet``.

``power_available`` is the stage 1 prediction in ``data/prep/power_available.parquet``,
joined on turbine and timestamp. The availability factor is actual power divided by that
prediction. Availability lags, rolling windows, rank and the other turbines' availability
are computed from that factor, and they end at the forecast origin.

The written file is ``data/prep/features_stage2.parquet``.

Usage:
    python src/features_engineering_stage2.py

"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_preprocessing import PREP_DIR, RATED_KW
from src.features_engineering_stage1 import (
    FEATURES_PATH,
    ROLL_MIN_24H,
    ROLL_MIN_6H,
    STEPS_1H,
    STEPS_24H,
    STEPS_30M,
    STEPS_6H,
    trailing,
)
from src.logging_setup import setup_logging

log = logging.getLogger("features_engineering_stage2")

FEATURES_STAGE2_PATH = PREP_DIR / "features_stage2.parquet"
POWER_AVAILABLE_PATH = PREP_DIR / "power_available.parquet"
AVAIL_MIN_FRACTION = 0.05
HIGH_WIND_MS = 15.0
ICING_TEMP_C = 2.0

STAGE2_COLUMNS = [
    "timestamp",
    "turbine_id",
    "availability_factor",
    "month",
    "week",
    "hour",
    "day_of_week",
    "is_weekend",
    "is_holiday",
    "is_daytime",
    "wind_speed",
    "wind_direction_sin",
    "wind_direction_cos",
    "air_temperature",
    "air_density",
    "wind_gust",
    "wind_speed_std_30m",
    "rotor_speed",
    "pitch_angle",
    "yaw_error",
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
    "wind_speed_forecast_t1",
    "wind_speed_ramp_1h",
    "temperature_min_6h",
    "icing_risk_flag",
    "high_wind_flag",
    "maintenance_flag",
    "constraint_flag",
    "days_since_last_stop",
    "recent_stop_count_24h",
    "time_since_last_curtailment",
]

STAGE2_MODEL_FEATURES = [column for column in STAGE2_COLUMNS if column not in {"timestamp", "availability_factor"}]

HELPER_COLUMNS = [
    "_stop_ts",
    "_curtail_ts",
    "_stop_flag",
    "_stop_shifted",
    "_curtail_shifted",
    "_stop_origin",
    "_last_stop",
    "_last_curtail",
    "_avail_rank",
    "_avail_sum",
    "_avail_n",
    "_avail_self",
    "_power_sum",
    "_ws_sum",
    "_ws_n",
    "_ws_self",
    "_sin_sum",
    "_cos_sum",
    "_dir_n",
    "_dir_self",
]


def add_availability_factor(df: pl.DataFrame) -> pl.DataFrame:
    """Actual power divided by the stage 1 prediction, with a low-wind guard and a clip to [0, 1]."""
    threshold = AVAIL_MIN_FRACTION * RATED_KW
    raw = pl.col("power_actual") / pl.col("power_available")
    above = pl.col("power_available") > threshold
    known = above & pl.col("power_actual").is_not_null() & pl.col("power_available").is_not_null()
    low = pl.col("power_available").is_not_null() & ~above & pl.col("state").is_not_null()
    return df.with_columns(
        pl.when(known & (raw < 0))
        .then(0.0)
        .when(known & (raw > 1))
        .then(1.0)
        .when(known)
        .then(raw)
        .when(low & (pl.col("state") == "normal"))
        .then(1.0)
        .otherwise(pl.when(low).then(0.0).otherwise(None))
        .alias("availability_factor")
    )


def add_origin_features(df: pl.DataFrame) -> pl.DataFrame:
    """Features known at t, stored on the row whose timestamp is the target t+1."""
    stop_now = (pl.col("is_stop") == 1) | (pl.col("state") == "stopped")
    curtail_now = pl.col("is_curtailment") == 1
    factor = pl.col("availability_factor")
    df = df.with_columns(
        pl.when(stop_now).then(pl.col("timestamp")).otherwise(None).alias("_stop_ts"),
        pl.when(curtail_now).then(pl.col("timestamp")).otherwise(None).alias("_curtail_ts"),
        stop_now.cast(pl.Int16).alias("_stop_flag"),
    )
    df = df.with_columns(
        pl.col("_stop_ts").shift(1).over("turbine").alias("_stop_shifted"),
        pl.col("_curtail_ts").shift(1).over("turbine").alias("_curtail_shifted"),
        pl.col("_stop_flag").shift(1).over("turbine").alias("_stop_origin"),
    )
    df = df.with_columns(
        pl.col("_stop_shifted").forward_fill().over("turbine").alias("_last_stop"),
        pl.col("_curtail_shifted").forward_fill().over("turbine").alias("_last_curtail"),
        pl.col("_stop_origin").rolling_sum(window_size=STEPS_24H, min_samples=1).over("turbine").alias("recent_stop_count_24h"),
        factor.shift(1).over("turbine").alias("availability_lag1"),
        factor.shift(STEPS_1H).over("turbine").alias("availability_lag6"),
        factor.shift(STEPS_24H).over("turbine").alias("availability_lag144"),
        factor.rolling_mean(window_size=STEPS_6H, min_samples=ROLL_MIN_6H).shift(1).over("turbine").alias("availability_roll_6h_mean"),
        factor.rolling_std(window_size=STEPS_6H, min_samples=ROLL_MIN_6H).shift(1).over("turbine").alias("availability_roll_6h_std"),
        factor.rolling_mean(window_size=STEPS_24H, min_samples=ROLL_MIN_24H).shift(1).over("turbine").alias("availability_roll_24h_mean"),
        factor.rolling_std(window_size=STEPS_24H, min_samples=ROLL_MIN_24H).shift(1).over("turbine").alias("availability_roll_24h_std"),
        pl.col("state").shift(1).over("turbine").alias("state_label_lag1"),
        pl.col("ws").shift(1).over("turbine").alias("_ws_origin"),
        pl.col("wind_direction_sin").shift(1).over("turbine").alias("_wd_sin_origin"),
        pl.col("wind_direction_cos").shift(1).over("turbine").alias("_wd_cos_origin"),
        pl.col("temp_c").shift(1).over("turbine").alias("_temp_origin"),
        pl.col("air_density").shift(1).over("turbine").alias("_density_origin"),
        pl.col("wind_gust").shift(1).over("turbine").alias("_gust_origin"),
        pl.col("rotor_rpm").shift(1).over("turbine").alias("_rotor_origin"),
        pl.col("pitch").shift(1).over("turbine").alias("_pitch_origin"),
        pl.col("yaw_error").shift(1).over("turbine").alias("_yaw_origin"),
        pl.col("ws").rolling_std(window_size=STEPS_30M, min_samples=STEPS_30M).shift(1).over("turbine").alias("wind_speed_std_30m"),
        (pl.col("ws") - trailing("ws", STEPS_1H)).shift(1).over("turbine").alias("wind_speed_ramp_1h"),
        pl.col("temp_c").rolling_min(window_size=STEPS_6H, min_samples=ROLL_MIN_6H).shift(1).over("turbine").alias("temperature_min_6h"),
        pl.col("maint_scheduled").shift(1).over("turbine").alias("maintenance_flag"),
        pl.col("is_curtailment").shift(1).over("turbine").alias("constraint_flag"),
        factor.rank(method="average", descending=True).over("timestamp").alias("_avail_rank"),
    )
    df = df.with_columns(
        pl.col("_avail_rank").shift(1).over("turbine").alias("turbine_availability_rank_lag1"),
    )
    observed_avail = factor.is_not_null().cast(pl.Float64)
    observed_ws = pl.col("ws").is_not_null().cast(pl.Float64)
    observed_dir = pl.col("wind_dir").is_not_null().cast(pl.Float64)
    df = df.with_columns(
        ((pl.col("timestamp") - pl.col("_last_stop")).dt.total_hours() / 24.0).alias("days_since_last_stop"),
        (pl.col("timestamp") - pl.col("_last_curtail")).dt.total_hours().alias("time_since_last_curtailment"),
        factor.sum().over("timestamp").alias("_avail_sum"),
        observed_avail.sum().over("timestamp").alias("_avail_n"),
        observed_avail.alias("_avail_self"),
        pl.col("power_actual").sum().over("timestamp").alias("_power_sum"),
        pl.col("ws").sum().over("timestamp").alias("_ws_sum"),
        observed_ws.sum().over("timestamp").alias("_ws_n"),
        observed_ws.alias("_ws_self"),
        pl.col("wind_direction_sin").fill_null(0.0).sum().over("timestamp").alias("_sin_sum"),
        pl.col("wind_direction_cos").fill_null(0.0).sum().over("timestamp").alias("_cos_sum"),
        observed_dir.sum().over("timestamp").alias("_dir_n"),
        observed_dir.alias("_dir_self"),
    )
    others_avail = pl.col("_avail_n") - pl.col("_avail_self")
    others_ws = pl.col("_ws_n") - pl.col("_ws_self")
    others_dir = pl.col("_dir_n") - pl.col("_dir_self")
    df = df.with_columns(
        pl.when(others_avail > 0)
        .then((pl.col("_avail_sum") - factor.fill_null(0.0)) / others_avail)
        .otherwise(None)
        .shift(1)
        .over("turbine")
        .alias("farm_availability_others"),
        (pl.col("_power_sum") - pl.col("power_actual").fill_null(0.0)).shift(1).over("turbine").alias("farm_power_others_total"),
        pl.when(others_ws > 0)
        .then((pl.col("_ws_sum") - pl.col("ws").fill_null(0.0)) / others_ws)
        .otherwise(None)
        .shift(1)
        .over("turbine")
        .alias("farm_wind_speed_mean"),
        pl.when(others_dir > 0)
        .then((pl.col("_sin_sum") - pl.col("wind_direction_sin").fill_null(0.0)) / others_dir)
        .otherwise(None)
        .shift(1)
        .over("turbine")
        .alias("farm_wind_direction_sin"),
        pl.when(others_dir > 0)
        .then((pl.col("_cos_sum") - pl.col("wind_direction_cos").fill_null(0.0)) / others_dir)
        .otherwise(None)
        .shift(1)
        .over("turbine")
        .alias("farm_wind_direction_cos"),
    )
    return df.with_columns(
        pl.when(pl.col("_temp_origin").is_not_null() & pl.col("_ws_origin").is_not_null())
        .then(((pl.col("_temp_origin") <= ICING_TEMP_C) & (pl.col("_ws_origin") >= 1.0)).cast(pl.Int8))
        .otherwise(None)
        .alias("icing_risk_flag"),
        pl.when(pl.col("_ws_origin").is_not_null())
        .then((pl.col("_ws_origin") >= HIGH_WIND_MS).cast(pl.Int8))
        .otherwise(None)
        .alias("high_wind_flag"),
    )


def verify(df: pl.DataFrame) -> None:
    origin_mismatch = df.filter(
        pl.col("_ws_origin").is_not_null() & (pl.col("_ws_origin") != trailing("ws", 1))
    ).height
    if origin_mismatch:
        raise RuntimeError(f"{origin_mismatch} stage-2 wind speeds are not the wind at the forecast origin")
    avail_mismatch = df.filter(
        pl.col("availability_lag1").is_not_null()
        & (pl.col("availability_lag1") != trailing("availability_factor", 1))
    ).height
    if avail_mismatch:
        raise RuntimeError(f"{avail_mismatch} availability_lag1 values are not the factor at the origin")
    log.info("stage 2 feature checks passed")


def run() -> int:
    """Join the stage 1 prediction and engineer stage 2 features. Do not split the table."""
    setup_logging("features_engineering_stage2")
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(f"Missing {FEATURES_PATH}. Run src/features_engineering_stage1.py first.")
    if not POWER_AVAILABLE_PATH.exists():
        raise FileNotFoundError(f"Missing {POWER_AVAILABLE_PATH}. Run stage 1 modelling first.")
    df = pl.read_parquet(FEATURES_PATH).sort(["turbine", "timestamp"])
    predicted = pl.read_parquet(POWER_AVAILABLE_PATH).select(["turbine", "timestamp", "power_available"])
    before = df.height
    df = df.join(predicted, on=["turbine", "timestamp"], how="left")
    if df.height != before:
        raise RuntimeError("The stage 1 prediction join duplicated rows")
    missing = int(df.select(pl.col("power_available").is_null().sum()).item())
    if missing:
        log.warning("power_available is null on %s rows", f"{missing:,}")
    df = add_availability_factor(df)
    df = add_origin_features(df)
    verify(df)
    drop = [column for column in HELPER_COLUMNS if column in df.columns]
    published = df.drop(drop).sort(["turbine", "timestamp"])
    published.write_parquet(FEATURES_STAGE2_PATH)
    report = {
        "rows": published.height,
        "power_available_source": "stage 1 model prediction",
        "power_available_null_rows": missing,
        "availability_lags": "computed from availability_factor, shifted to the forecast origin",
        "outputs": ["data/prep/features_stage2.parquet", "data/prep/feature_report_stage2.json"],
    }
    (PREP_DIR / "feature_report_stage2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s  %s rows", FEATURES_STAGE2_PATH.name, f"{published.height:,}")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
