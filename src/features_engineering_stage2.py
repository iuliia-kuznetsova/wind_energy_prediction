"""

Stage 2 features on the full series in ``data/prep/features.parquet``.

``power_available`` is the stage 1 prediction in ``data/prep/power_available.parquet``,
joined on turbine and timestamp. ``availability_correction`` is actual power divided by
that prediction, clipped to ``[0, ratio_max]``. ``availability_factor`` is the same
ratio clipped to ``[0, 1]`` for reporting. Availability lags, rolling windows, rank
and the other turbines' availability are computed from the correction, and they end
at the forecast origin.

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

from src.add_neso_demand import attach_demand_features
from src.config import (
    MIN_DENOM_FRAC,
    NESO_PRESET_FULL,
    RATED_KW,
    SETTINGS,
    active_neso_features,
    require_columns,
    unique_keep_order,
    validate_neso_features,
)
from src.data_preprocessing import PREP_DIR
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
AVAIL_MIN_FRACTION = MIN_DENOM_FRAC
HIGH_WIND_MS = 15.0
ICING_TEMP_C = 2.0

STAGE2_COLUMNS = [
    "timestamp",
    "turbine_id",
    "availability_factor",
    "availability_correction",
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
    "recent_stop_count_6h",
    "recent_stop_count_24h",
    "current_stop_duration_hours",
    "time_since_last_curtailment",
    *NESO_PRESET_FULL,
]

BASE_STAGE2_FEATURES = [
    column
    for column in STAGE2_COLUMNS
    if column
    not in {
        "timestamp",
        "availability_factor",
        "availability_correction",
        "recent_stop_count_6h",
        "current_stop_duration_hours",
        *NESO_PRESET_FULL,
    }
]
LEAKAGE_COLUMNS = {
    "timestamp",
    "availability_factor",
    "availability_correction",
    "power_actual",
    "state",
    "is_stop",
    "is_alarm",
    "is_curtailment",
}


def stage2_model_features() -> list[str]:
    extras = list(SETTINGS.stage2_extra_features)
    if not extras:
        from src.inference_config import load_inference_config

        extras = list(load_inference_config().get("stage2_extra_features") or [])
    neso = active_neso_features()
    banned = [name for name in extras + neso if name in LEAKAGE_COLUMNS]
    if banned:
        raise RuntimeError(f"Stage 2 extra/NESO list contains leakage or target columns: {banned}")
    return unique_keep_order(BASE_STAGE2_FEATURES + neso + extras)


STAGE2_MODEL_FEATURES = stage2_model_features()

HELPER_COLUMNS = [
    "_stop_ts",
    "_curtail_ts",
    "_stop_flag",
    "_stop_shifted",
    "_curtail_shifted",
    "_stop_origin",
    "_stop_run_id",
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
    """Build reporting availability and the stage 2 correction target.

    ``availability_factor`` is clipped to [0, 1] and is for reporting only.
    ``availability_correction`` is clipped to [0, ratio_max] and is the training
    target. Values above 1 correct stage 1 under-prediction; they are not physical
    availability above 100%.
    """
    require_columns(df.columns, ["power_actual", "power_available"], "availability target")
    threshold = MIN_DENOM_FRAC * RATED_KW
    denom = pl.col("power_available").clip(lower_bound=1e-6)
    raw = pl.col("power_actual") / denom
    low = pl.col("power_available").is_not_null() & (pl.col("power_available") < threshold)
    known_low = low & pl.col("power_actual").is_not_null()
    known_high = (~low) & pl.col("power_actual").is_not_null() & pl.col("power_available").is_not_null()
    guarded = (
        pl.when(known_low & (pl.col("power_actual") <= 0))
        .then(0.0)
        .when(known_low & (pl.col("power_actual") > 0))
        .then(1.0)
        .when(known_high)
        .then(raw)
        .otherwise(None)
    )
    ratio_max = SETTINGS.ratio_max
    return df.with_columns(
        guarded.clip(lower_bound=0.0, upper_bound=1.0).alias("availability_factor"),
        guarded.clip(lower_bound=0.0, upper_bound=ratio_max).alias("availability_correction"),
    )


def add_origin_features(df: pl.DataFrame) -> pl.DataFrame:
    """Features known at t, stored on the row whose timestamp is the target t+1."""
    stop_now = (pl.col("is_stop") == 1) | (pl.col("state") == "stopped")
    curtail_now = pl.col("is_curtailment") == 1
    # Lags/rolls use the training target. Column names stay availability_lag*.
    factor = pl.col("availability_correction")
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
        pl.col("_stop_origin").rolling_sum(window_size=STEPS_6H, min_samples=1).over("turbine").alias("recent_stop_count_6h"),
        (
            (pl.col("_stop_origin") != pl.col("_stop_origin").shift(1).over("turbine"))
            .fill_null(True)
            .cast(pl.UInt32)
            .cum_sum()
            .over("turbine")
        ).alias("_stop_run_id"),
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
        (pl.col("_stop_origin").cum_sum().over(["turbine", "_stop_run_id"]) * (10.0 / 60.0)).alias(
            "current_stop_duration_hours"
        ),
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
        & (pl.col("availability_lag1") != trailing("availability_correction", 1))
    ).height
    if avail_mismatch:
        raise RuntimeError(f"{avail_mismatch} availability_lag1 values are not the correction at the origin")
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
    published = attach_demand_features(published)
    require_columns(published.columns, NESO_PRESET_FULL, "features_stage2 NESO join")
    validate_neso_features(published.columns, "features_stage2")
    published.write_parquet(FEATURES_STAGE2_PATH)
    report = {
        "rows": published.height,
        "power_available_source": "stage 1 model prediction (OOF on the training period)",
        "power_available_null_rows": missing,
        "ratio_max": SETTINGS.ratio_max,
        "min_denom_frac": MIN_DENOM_FRAC,
        "availability_factor": "clipped to [0, 1], reporting only",
        "availability_correction": (
            f"clipped to [0, {SETTINGS.ratio_max}], stage 2 training target. "
            "Values above 1 correct stage 1 under-prediction, not physical availability above 100%."
        ),
        "availability_lags": "computed from availability_correction, shifted to the forecast origin",
        "neso_demand_features_joined": NESO_PRESET_FULL,
        "neso_demand_features_in_model": active_neso_features(),
        "neso_demand_note": (
            "Joined at forecast origin (timestamp - 10min) with a backward as-of merge. "
            "Percentiles fit on 2018-01-01 through 2021-12-31 only."
        ),
        "outputs": ["data/prep/features_stage2.parquet", "data/prep/feature_report_stage2.json"],
    }
    (PREP_DIR / "feature_report_stage2.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s  %s rows", FEATURES_STAGE2_PATH.name, f"{published.height:,}")
    return 0


def main() -> int:
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
