"""

Stage 1 features on the full merged SCADA series.

The script reads ``data/prep/scada_merged.parquet`` and writes ``data/prep/features.parquet``.
That file is the input of the stage 1 split and of stage 2 feature engineering.
It holds every turbine and year, with the stage 1 weather and calendar features and the
operating-state label. It does not contain ``power_available``. The median power curve is
used only to mark derated intervals, so those rows stay out of stage 1 training.

Usage:
    python src/features_engineering_stage1.py
    python src/features_engineering_stage1.py --exclude-years ""

"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RATED_WS
from src.data_preprocessing import (
    DEFAULT_EXCLUDE_YEARS,
    ENGLAND_HOLIDAYS,
    PREP_DIR,
    TRAIN_END,
    assign_state,
    fit_power_curve,
)
from src.logging_setup import setup_logging

log = logging.getLogger("features_engineering_stage1")

from src.paths import ROOT
MERGED_PATH = PREP_DIR / "scada_merged.parquet"
FEATURES_PATH = PREP_DIR / "features.parquet"

STEP_MINUTES = 10
STEPS_30M = 3
STEPS_1H = 6
STEPS_3H = 18
STEPS_6H = 36
STEPS_24H = 144
DIR_CHANGE_DEG = 30.0
ROLL_MIN_6H = 18
ROLL_MIN_24H = 72
TURBULENCE_MIN_WS = 0.5
FARM_LAT_DEG = 52.40
FARM_LON_DEG = -0.95

STAGE1_COLUMNS = [
    "timestamp",
    "turbine_id",
    "power_actual",
    "month_sin",
    "month_cos",
    "week",
    "day_of_year_sin",
    "day_of_year_cos",
    "wind_speed",
    "ws_capped",
    "wind_direction_sin",
    "wind_direction_cos",
    "air_temperature",
    "air_temperature_lag144",
    "air_pressure",
    "air_density",
    "air_turbulence",
    "wind_gust",
    "ws_week_clim",
    "rotor_speed",
    "pitch_angle",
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
]

# Weather and calendar only. Rotor, pitch, nacelle direction and yaw error stay in the
# stage 1 table, but they already reflect stops and derating, so the available-power
# model does not see them.
STAGE1_MODEL_FEATURES = [
    "turbine_id",
    "month_sin",
    "month_cos",
    "week",
    "day_of_year_sin",
    "day_of_year_cos",
    "wind_speed",
    "ws_capped",
    "wind_direction_sin",
    "wind_direction_cos",
    "air_temperature",
    "air_temperature_lag144",
    "air_pressure",
    "air_density",
    "air_turbulence",
    "wind_gust",
    "ws_week_clim",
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
]


def year_list(text: str) -> tuple[int, ...]:
    """Parse a comma-separated year list. An empty string keeps every year."""
    years: list[int] = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if not (piece.isdigit() and len(piece) == 4):
            raise argparse.ArgumentTypeError(f"{piece!r} is not a four-digit year")
        year = int(piece)
        if year not in years:
            years.append(year)
    return tuple(years)


def local_time() -> pl.Expr:
    return pl.col("timestamp").dt.convert_time_zone("Europe/London")


def trailing(column: str, steps_back: int) -> pl.Expr:
    value = pl.col(column)
    if steps_back:
        value = value.shift(steps_back).over("turbine")
    return value


def circular_abs(left: pl.Expr, right: pl.Expr) -> pl.Expr:
    delta = (left - right).abs()
    return pl.min_horizontal(delta, (360.0 - delta).abs())


def signed_circular(left: pl.Expr, right: pl.Expr) -> pl.Expr:
    """Smallest signed angle from ``right`` to ``left``, in degrees, range [-180, 180]."""
    delta = left - right
    return (
        pl.when(delta > 180)
        .then(delta - 360)
        .when(delta < -180)
        .then(delta + 360)
        .otherwise(delta)
    )


def trend_per_hour(column: str, steps: int) -> pl.Expr:
    """Least-squares slope over the trailing window, in column units per hour."""
    values = [trailing(column, steps - 1 - index) for index in range(steps)]
    indices = list(range(steps))
    sum_i = sum(indices)
    sum_i2 = sum(index * index for index in indices)
    denom = steps * sum_i2 - sum_i**2
    sum_x = pl.sum_horizontal(values)
    sum_ix = pl.sum_horizontal([value * index for value, index in zip(values, indices)])
    complete = pl.all_horizontal([value.is_not_null() for value in values])
    per_step = (steps * sum_ix - sum_i * sum_x) / denom
    return pl.when(complete).then(per_step * (60 / STEP_MINUTES)).otherwise(None)


def turbine_id() -> pl.Expr:
    return pl.col("turbine").cast(pl.Utf8).cast(pl.Categorical).alias("turbine_id")


def add_calendar(df: pl.DataFrame) -> pl.DataFrame:
    local = local_time()
    ordinal = local.dt.ordinal_day()
    year = local.dt.year()
    leap = (year % 4 == 0) & ((year % 100 != 0) | (year % 400 == 0))
    year_length = pl.when(leap).then(366.0).otherwise(365.0)
    doy_angle = (ordinal.cast(pl.Float64) - 1.0) / year_length * (2.0 * math.pi)
    month = local.dt.month()
    month_angle = (month.cast(pl.Float64) - 1.0) / 12.0 * (2.0 * math.pi)
    weekday = local.dt.weekday()
    doy_utc = pl.col("timestamp").dt.ordinal_day().cast(pl.Float64)
    hours_utc = pl.col("timestamp").dt.hour().cast(pl.Float64) + pl.col("timestamp").dt.minute().cast(pl.Float64) / 60.0
    decl = pl.lit(math.radians(23.44)) * ((2.0 * math.pi / 365.0) * (doy_utc - 81.0)).sin()
    hour_angle = (hours_utc + FARM_LON_DEG / 15.0 - 12.0) * math.radians(15.0)
    latitude = math.radians(FARM_LAT_DEG)
    sin_alt = math.sin(latitude) * decl.sin() + math.cos(latitude) * decl.cos() * hour_angle.cos()
    return df.with_columns(
        local.dt.iso_year().alias("_iso_year"),
        local.dt.week().cast(pl.Int8).alias("week"),
        month.cast(pl.Int8).alias("month"),
        month_angle.sin().alias("month_sin"),
        month_angle.cos().alias("month_cos"),
        doy_angle.sin().alias("day_of_year_sin"),
        doy_angle.cos().alias("day_of_year_cos"),
        local.dt.hour().cast(pl.Int8).alias("hour"),
        weekday.cast(pl.Int8).alias("day_of_week"),
        (weekday >= 6).cast(pl.Int8).alias("is_weekend"),
        local.dt.date().is_in(list(ENGLAND_HOLIDAYS)).cast(pl.Int8).alias("is_holiday"),
        (sin_alt > 0).cast(pl.Int8).alias("is_daytime"),
    )


def add_week_climatology(df: pl.DataFrame) -> pl.DataFrame:
    """Mean wind speed for this turbine and ISO week, using earlier ISO years only."""
    yearly = df.group_by(["turbine", "_iso_year", "week"]).agg(
        pl.col("ws").sum().alias("ws_sum"),
        pl.col("ws").is_not_null().sum().alias("ws_n"),
    )
    history = yearly.select(
        "turbine",
        "week",
        pl.col("_iso_year").alias("_hist_year"),
        pl.col("ws_sum").alias("hist_ws_sum"),
        pl.col("ws_n").alias("hist_ws_n"),
    )
    pooled = (
        yearly.join(history, on=["turbine", "week"], how="inner")
        .filter(pl.col("_hist_year") < pl.col("_iso_year"))
        .group_by(["turbine", "_iso_year", "week"])
        .agg(
            pl.when(pl.col("hist_ws_n").sum() > 0)
            .then(pl.col("hist_ws_sum").sum() / pl.col("hist_ws_n").sum())
            .otherwise(None)
            .alias("ws_week_clim")
        )
    )
    return df.join(pooled, on=["turbine", "_iso_year", "week"], how="left")


def add_same_time_wind_features(df: pl.DataFrame) -> pl.DataFrame:
    """Stage-1 wind history. Windows end at the row timestamp."""
    direction = pl.col("wind_dir") * math.pi / 180.0
    nacelle = pl.col("nacelle_pos") * math.pi / 180.0
    past_dir = trailing("wind_dir", STEPS_24H)
    changed = circular_abs(pl.col("wind_dir"), past_dir)
    delta = pl.col("ws") - trailing("ws", 1)
    return df.with_columns(
        direction.sin().alias("wind_direction_sin"),
        direction.cos().alias("wind_direction_cos"),
        nacelle.sin().alias("nacelle_direction_sin"),
        nacelle.cos().alias("nacelle_direction_cos"),
        pl.when(pl.col("wind_dir").is_not_null() & pl.col("nacelle_pos").is_not_null())
        .then(signed_circular(pl.col("wind_dir"), pl.col("nacelle_pos")))
        .otherwise(None)
        .alias("yaw_error"),
        pl.when(pl.col("ws") >= TURBULENCE_MIN_WS)
        .then(pl.col("ws_std") / pl.col("ws"))
        .otherwise(None)
        .alias("air_turbulence"),
        pl.col("ws_max").alias("wind_gust"),
        trailing("temp_c", STEPS_24H).alias("air_temperature_lag144"),
        trailing("ws", 1).alias("ws_lag1"),
        trailing("ws", 2).alias("ws_lag2"),
        trailing("ws", 3).alias("ws_lag3"),
        trailing("ws", 6).alias("ws_lag6"),
        trailing("ws", STEPS_24H).alias("ws_lag144"),
        pl.when(pl.col("wind_dir").is_not_null() & past_dir.is_not_null())
        .then((changed >= DIR_CHANGE_DEG).cast(pl.Int8))
        .otherwise(None)
        .alias("wd_changed_1d"),
        delta.rolling_std(window_size=STEPS_30M, min_samples=STEPS_30M).over("turbine").alias("ws_vol_30m"),
        pl.col("ws").rolling_mean(window_size=STEPS_1H, min_samples=STEPS_1H).over("turbine").alias("ws_mean_1h"),
        trend_per_hour("ws", STEPS_1H).alias("ws_trend_1h"),
        (pl.col("ws") - trailing("ws", STEPS_3H)).alias("ws_ramp_3h"),
        pl.col("ws").rolling_mean(window_size=STEPS_6H, min_samples=ROLL_MIN_6H).over("turbine").alias("ws_mean_6h"),
        pl.col("ws").rolling_mean(window_size=STEPS_24H, min_samples=ROLL_MIN_24H).over("turbine").alias("ws_mean_24h"),
        # Same timestamp as wind_speed / power target. No future values.
        pl.col("ws").clip(upper_bound=RATED_WS).alias("ws_capped"),
    )


def stage1_model_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Same feature names as the stage 1 files, on every row, for available-power prediction."""
    return df.select(
        "timestamp",
        "turbine",
        "year",
        turbine_id(),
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
        "month_sin",
        "month_cos",
        "week",
        "day_of_year_sin",
        "day_of_year_cos",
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


def verify(df: pl.DataFrame) -> None:
    first_iso = int(df.select(pl.col("_iso_year").min()).item())
    leaked = df.filter((pl.col("_iso_year") == first_iso) & pl.col("ws_week_clim").is_not_null()).height
    if leaked:
        raise RuntimeError(f"{leaked} climatology values in ISO year {first_iso} have no earlier year")
    # 3 January 2016 falls in ISO year 2015, which has no week 10 in this export.
    week10_years = [
        int(year)
        for year in df.filter((pl.col("week") == 10) & pl.col("ws").is_not_null())
        .select(pl.col("_iso_year").unique().sort())
        .get_column("_iso_year")
        .to_list()
    ]
    if len(week10_years) < 2:
        raise RuntimeError("Need two ISO years with week 10 to check climatology")
    base, nxt = week10_years[0], week10_years[1]
    sample_turbine = int(df.select(pl.col("turbine").min()).item())
    sample = df.filter((pl.col("_iso_year") == nxt) & (pl.col("week") == 10) & (pl.col("turbine") == sample_turbine))
    prior = df.filter((pl.col("_iso_year") < nxt) & (pl.col("week") == 10) & (pl.col("turbine") == sample_turbine))
    expected = prior.select(pl.col("ws").mean()).item()
    got = sample.select(pl.col("ws_week_clim").drop_nulls().first()).item()
    if expected is None or got is None or abs(float(got) - float(expected)) > 1e-5:
        raise RuntimeError(f"ISO {nxt} week-10 climatology is {got}, expected the mean of ISO years before it ({expected})")
    if base >= nxt:
        raise RuntimeError(f"Week-10 baseline ISO year {base} is not before {nxt}")
    mismatch = df.filter(pl.col("ws_lag1").is_not_null() & (pl.col("ws_lag1") != trailing("ws", 1))).height
    if mismatch:
        raise RuntimeError(f"{mismatch} stage-1 wind lags are not the previous interval")
    log.info("stage 1 feature checks passed")


def run(exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS) -> int:
    """Engineer stage 1 features for every turbine and year. Do not split the table."""
    setup_logging("features_engineering_stage1")
    if not MERGED_PATH.exists():
        raise FileNotFoundError(f"Missing {MERGED_PATH}. Run src/data_preprocessing.py first.")
    df = pl.read_parquet(MERGED_PATH).sort(["turbine", "timestamp"])
    present_years = [int(year) for year in df["year"].unique().sort().to_list()]
    df = add_calendar(df)
    df = add_same_time_wind_features(df)
    df = add_week_climatology(df)
    train_mask = (~pl.col("year").is_in(list(exclude_years))) & (pl.col("timestamp") < pl.lit(TRAIN_END))
    curve = fit_power_curve(df, train_mask)
    df = assign_state(df, curve)
    if "power_available" in df.columns:
        df = df.drop("power_available")
    verify(df)
    published = df.drop("_iso_year").sort(["turbine", "timestamp"])
    from src.utils import apply_smoke_window

    published = apply_smoke_window(published)
    published.write_parquet(FEATURES_PATH)
    curve_path = PREP_DIR / "power_curve_train.parquet"
    curve.write_parquet(curve_path)
    report = {
        "rows": published.height,
        "years": present_years,
        "curve_excluded_years": list(exclude_years),
        "curve_fit": "timestamp before 2023-01-01, excluding curve_excluded_years",
        "curve_role": "operating-state label only; power_available is the stage 1 model prediction",
        "outputs": [
            "data/prep/features.parquet",
            "data/prep/power_curve_train.parquet",
            "data/prep/feature_report_stage1.json",
        ],
    }
    (PREP_DIR / "feature_report_stage1.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s  %s rows, years %s", FEATURES_PATH.name, f"{published.height:,}", present_years)
    return 0


def main(exclude_years: tuple[int, ...] = DEFAULT_EXCLUDE_YEARS) -> int:
    return run(exclude_years=exclude_years)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Engineer stage 1 features on the merged Kelmarsh series.")
    parser.add_argument(
        "--exclude-years",
        type=year_list,
        default=DEFAULT_EXCLUDE_YEARS,
        metavar="YEARS",
        help="Years left out of the state-labelling power curve. Default: none. The rows stay in features.parquet.",
    )
    args = parser.parse_args()
    raise SystemExit(main(exclude_years=args.exclude_years))
