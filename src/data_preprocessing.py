"""

This script cleans and merges the Kelmarsh Zenodo v4 SCADA export.

The local files under ``data/raw`` are the Cubico / Greenbyte release
(Plumley and Takeuchi, 2025, https://doi.org/10.5281/zenodo.16807551),
years 2018-2024. Two published companions are applied as-is:

* signal onset manifest and per-interval flag table from
  https://doi.org/10.5281/zenodo.23171808
* the 2023-2024 reconstruction rule from that same deposit: each year is
  stored as 81 cumulative blocks, and only the first copy of a timestamp
  holds measurements. Keeping the first copy is the reconstruction.

Logical flow:
1. Read all years from ``data/raw``
2. Merge all years into a single dataframe
3. Write the merged dataframe to ``data/prep/scada_merged.parquet``
4. Write the onset manifest to ``data/prep/onset_manifest.parquet``
5. Write the flag table to ``data/prep/flag_table.parquet``
6. Write the preprocessing report to ``data/prep/preprocessing_report.json``

Outputs in ``data/prep`` (all Polars, no pandas):
* ``scada_merged.parquet`` — cleaned 10-minute rows, all turbines and years
* ``onset_manifest.parquet``, ``flag_table.parquet``
* ``preprocessing_report.json``

No gap is imputed: structural gaps stay null.

Usage:
python src/data_preprocessing.py

Options:
  -r, --rebuild   Rebuild the cache
  -h, --help      Show this help message and exit
  
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RATED_KW
from src.logging_setup import setup_logging

log = logging.getLogger("data_preprocessing")

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PREP_DIR = ROOT / "data" / "prep"
CACHE_DIR = PREP_DIR / "_cache"
DERIVED_DIR = RAW_DIR / "kelmarsh_v4_derived" / "unpacked" / "derived"
ONSET_PATH = DERIVED_DIR / "onset_manifest.csv"
STATIC_PATH = RAW_DIR / "Kelmarsh_WT_static.csv"

SOURCE_DOI = "10.5281/zenodo.16807551"
FLAG_DOI = "10.5281/zenodo.23171808"
CACHE_VERSION = "2"

CUT_IN_MS = 3.0
CUT_OUT_MS = 24.0
NEAR_ZERO_KW = 0.0
# Primary wind speed is the mean of the two sensors up to and including
# 2018-04-10, and a single sensor afterwards (Zenodo 23171808 README).
REGIME_CHANGE = datetime(2018, 4, 11, tzinfo=timezone.utc)
TRAIN_END = datetime(2023, 1, 1, tzinfo=timezone.utc)
VAL_END = datetime(2024, 1, 1, tzinfo=timezone.utc)
WS_BIN_MS = 0.5
CURVE_MIN_BIN = 30
DERATE_RATIO = 0.5
DERATE_MIN_SHORTFALL_KW = 300.0
DERATE_MIN_EXPECTED_KW = 400.0
ROLL_STEPS = 36  # 6 hours at 10 minutes
ROLL_MIN_SAMPLES = 18
GAS_CONSTANT = 287.058
LEAKAGE_CORR = 0.99
# Default row filters for the written files. Training exclusions also apply to validation.
DEFAULT_EXCLUDE_YEARS = ()
DEFAULT_EXCLUDE_TRAIN = ()
DEFAULT_EXCLUDE_TEST = (1, 3, 4, 5, 6)
KELMARSH_TURBINES = frozenset(range(1, 7))

# England bank holidays, 2018-2024 (observed days). Kelmarsh is in Northamptonshire.
ENGLAND_HOLIDAYS: frozenset[date] = frozenset(
    {
        date(2016, 1, 1),
        date(2016, 3, 25),
        date(2016, 3, 28),
        date(2016, 5, 2),
        date(2016, 5, 30),
        date(2016, 8, 29),
        date(2016, 12, 26),
        date(2016, 12, 27),
        date(2017, 1, 2),
        date(2017, 4, 14),
        date(2017, 4, 17),
        date(2017, 5, 1),
        date(2017, 5, 29),
        date(2017, 8, 28),
        date(2017, 12, 25),
        date(2017, 12, 26),
        date(2018, 1, 1),
        date(2018, 3, 30),
        date(2018, 4, 2),
        date(2018, 5, 7),
        date(2018, 5, 28),
        date(2018, 8, 27),
        date(2018, 12, 25),
        date(2018, 12, 26),
        date(2019, 1, 1),
        date(2019, 4, 19),
        date(2019, 4, 22),
        date(2019, 5, 6),
        date(2019, 5, 27),
        date(2019, 8, 26),
        date(2019, 12, 25),
        date(2019, 12, 26),
        date(2020, 1, 1),
        date(2020, 4, 10),
        date(2020, 4, 13),
        date(2020, 5, 8),
        date(2020, 5, 25),
        date(2020, 8, 31),
        date(2020, 12, 25),
        date(2020, 12, 28),
        date(2021, 1, 1),
        date(2021, 4, 2),
        date(2021, 4, 5),
        date(2021, 5, 3),
        date(2021, 5, 31),
        date(2021, 8, 30),
        date(2021, 12, 27),
        date(2021, 12, 28),
        date(2022, 1, 3),
        date(2022, 4, 15),
        date(2022, 4, 18),
        date(2022, 5, 2),
        date(2022, 6, 2),
        date(2022, 6, 3),
        date(2022, 9, 19),
        date(2022, 12, 26),
        date(2022, 12, 27),
        date(2023, 1, 2),
        date(2023, 4, 7),
        date(2023, 4, 10),
        date(2023, 5, 1),
        date(2023, 5, 8),
        date(2023, 5, 29),
        date(2023, 8, 28),
        date(2023, 12, 25),
        date(2023, 12, 26),
        date(2024, 1, 1),
        date(2024, 3, 29),
        date(2024, 4, 1),
        date(2024, 5, 6),
        date(2024, 5, 27),
        date(2024, 8, 26),
        date(2024, 12, 25),
        date(2024, 12, 26),
    }
)

# Greenbyte header name -> short name. The header line itself starts with "# ".
RAW_COLUMNS: dict[str, str] = {
    "# Date and time": "timestamp_str",
    "Wind speed (m/s)": "ws",
    "Wind speed, Standard deviation (m/s)": "ws_std",
    "Wind speed, Maximum (m/s)": "ws_max",
    "Wind speed Sensor 1 (m/s)": "ws1",
    "Wind speed Sensor 2 (m/s)": "ws2",
    "Wind direction (°)": "wind_dir",
    "Nacelle position (°)": "nacelle_pos",
    "Nacelle ambient temperature (°C)": "temp_c",
    "Power (kW)": "power_actual",
    "Rotor speed (RPM)": "rotor_rpm",
    "Blade angle (pitch position) A (°)": "pitch",
    "Time-based System Avail.": "availability",
    "Grid voltage (V)": "grid_voltage",
    "Voltage L1 / U (V)": "voltage_l1",
    "Transformer temperature (°C)": "transformer_temp",
}

# Short name -> header name used in onset_manifest.csv (no leading "# ").
ONSET_COLUMNS: dict[str, str] = {
    short: raw
    for raw, short in RAW_COLUMNS.items()
    if short != "timestamp_str"
}

# Flag-table columns that invalidate one signal outright.
# Temperature is handled separately: the published flag is "any of 15 channels",
# so only the channel that is itself outside the published range is cleared.
FLAG_NULLS: dict[str, tuple[str, ...]] = {
    "ws2": ("flag_s2_sentinel_exact", "flag_s2_negative"),
    "ws1": ("flag_s1_negative",),
    "ws": ("flag_ws_out_of_range",),
    "power_actual": ("flag_power_out_of_range",),
    "rotor_rpm": ("flag_rotor_out_of_range",),
    "pitch": ("flag_pitch_out_of_range",),
    "grid_voltage": ("flag_voltage_scale_sqrt3", "flag_voltage_level_gt550"),
}

STAGE1_FEATURES = ["ws", "wind_dir", "temp_c", "air_density", "turbine", "ws_regime"]
STAGE1_TARGET = "power_actual"
STAGE1_COLUMNS = ["timestamp", *STAGE1_FEATURES, STAGE1_TARGET, "capacity_factor"]

STAGE2_FEATURES = [
    "turbine",
    "hour",
    "dow",
    "month",
    "is_holiday",
    "ws",
    "wind_dir",
    "temp_c",
    "ws_regime",
    "avail_lag1",
    "avail_roll6h",
    "farm_avail_others",
    "maint_scheduled",
    "maint_forced",
]
STAGE2_TARGETS = ["state", "availability"]
STAGE2_COLUMNS = [
    "timestamp",
    *STAGE2_FEATURES,
    *STAGE2_TARGETS,
    "power_actual",
    "capacity_factor",
]

SIGNAL_FOR_NAN_CHECK = ["ws", "ws1", "ws2", "wind_dir", "temp_c", "power_actual", "availability"]
TURBINE_FILE = re.compile(r"Turbine_Data_Kelmarsh_(\d+)_(\d{4})-")
STATUS_FILE = re.compile(r"Status_Kelmarsh_(\d+)_(\d{4})-")


def expected_intervals(year: int) -> int:
    """10-minute slots in a civil year. Leap years have 52,704, others 52,560."""
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    return (366 if leap else 365) * 24 * 6


def read_time_zone(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for _ in range(15):
            line = handle.readline()
            if "Time zone:" in line:
                return line.split("Time zone:", 1)[1].strip()
    raise ValueError(f"No time-zone line in the Greenbyte header of {path}")


def discover_turbine_files() -> list[tuple[int, int, Path]]:
    found: list[tuple[int, int, Path]] = []
    for path in sorted(RAW_DIR.glob("Kelmarsh_SCADA_*/Turbine_Data_Kelmarsh_*.csv")):
        match = TURBINE_FILE.search(path.name)
        if match is None:
            continue
        turbine = int(match.group(1))
        year = int(match.group(2))
        found.append((year, turbine, path))
    if not found:
        raise FileNotFoundError(f"No turbine SCADA files under {RAW_DIR}")
    return found


def discover_status_files() -> list[tuple[int, int, Path]]:
    found: list[tuple[int, int, Path]] = []
    for path in sorted(RAW_DIR.glob("Kelmarsh_SCADA_*/Status_Kelmarsh_*.csv")):
        match = STATUS_FILE.search(path.name)
        if match is None:
            continue
        found.append((int(match.group(2)), int(match.group(1)), path))
    if not found:
        raise FileNotFoundError(f"No status files under {RAW_DIR}")
    return found


def parse_timestamp(column: str, zone: str) -> pl.Expr:
    """Parse a naive Greenbyte timestamp and store it as UTC."""
    if zone.upper() == "UTC":
        return pl.col(column).str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC")
    return (
        pl.col(column)
        .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone=zone)
        .dt.convert_time_zone("UTC")
    )


def load_one_turbine_year(year: int, turbine: int, path: Path) -> tuple[pl.DataFrame, dict]:
    """Read one turbine-year, keeping the first row of each timestamp."""
    zone = read_time_zone(path)
    schema = {name: pl.Float64 for name in RAW_COLUMNS if name != "# Date and time"}
    schema["# Date and time"] = pl.Utf8
    frame = pl.read_csv(
        path,
        skip_rows=9,
        columns=list(RAW_COLUMNS),
        schema_overrides=schema,
        null_values=["NaN", "nan", ""],
    )
    rows_in = frame.height
    frame = frame.rename(RAW_COLUMNS)
    frame = frame.with_columns(
        parse_timestamp("timestamp_str", zone).alias("timestamp"),
        pl.lit(turbine).cast(pl.Int8).alias("turbine"),
        pl.lit(year).cast(pl.Int16).alias("year"),
    ).drop("timestamp_str")
    # File order matters: later copies of a 2023/2024 timestamp are empty.
    frame = frame.unique(subset=["turbine", "timestamp"], keep="first", maintain_order=True)
    frame = frame.sort("timestamp")
    ws_null = float(frame.select(pl.col("ws").is_null().mean()).item())
    stats = {
        "year": year,
        "turbine": turbine,
        "file": str(path.relative_to(ROOT)),
        "time_zone": zone,
        "rows_in": rows_in,
        "rows_out": frame.height,
        "duplicates_removed": rows_in - frame.height,
        "expected_rows": expected_intervals(year),
        "ws_null_fraction_after_dedupe": round(ws_null, 6),
    }
    log.info(
        "T%s %s  %s -> %s rows  dropped %s duplicates  ws null %.3f  zone %s",
        turbine,
        year,
        f"{rows_in:,}",
        f"{frame.height:,}",
        f"{rows_in - frame.height:,}",
        ws_null,
        zone,
    )
    return frame, stats


def _rename_cached_power(frame: pl.DataFrame) -> pl.DataFrame:
    """Older cache files stored the raw power column as power_kw."""
    if "power_kw" in frame.columns and "power_actual" not in frame.columns:
        return frame.rename({"power_kw": "power_actual"})
    return frame


def load_scada(rebuild: bool) -> tuple[pl.DataFrame, list[dict]]:
    files = discover_turbine_files()
    version_path = CACHE_DIR / "version.txt"
    if rebuild and CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if version_path.exists() and version_path.read_text(encoding="utf-8").strip() != CACHE_VERSION:
        shutil.rmtree(CACHE_DIR)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
    version_path.write_text(CACHE_VERSION, encoding="utf-8")

    stats: list[dict] = []
    frames: list[pl.DataFrame] = []
    for year, turbine, path in files:
        cache = CACHE_DIR / f"scada_{year}_T{turbine}.parquet"
        stats_path = CACHE_DIR / f"scada_{year}_T{turbine}.json"
        if cache.exists() and stats_path.exists():
            log.info("cache hit %s", cache.name)
            frames.append(_rename_cached_power(pl.read_parquet(cache)))
            stats.append(json.loads(stats_path.read_text(encoding="utf-8")))
            continue
        frame, file_stats = load_one_turbine_year(year, turbine, path)
        frame.write_parquet(cache)
        stats_path.write_text(json.dumps(file_stats), encoding="utf-8")
        frames.append(frame)
        stats.append(file_stats)
    scada = pl.concat(frames, how="vertical").sort(["turbine", "timestamp"])
    return scada, stats


def load_flags() -> pl.DataFrame:
    if not DERIVED_DIR.exists():
        raise FileNotFoundError(
            f"Flag table not found at {DERIVED_DIR}. "
            "Expected the Zenodo 23171808 derived_flags_and_onset_manifest.zip contents."
        )
    frames: list[pl.DataFrame] = []
    for path in sorted(DERIVED_DIR.glob("flags_*.csv.gz")):
        frames.append(pl.read_csv(path))
    flags = pl.concat(frames, how="vertical")
    flags = flags.with_columns(
        pl.col("timestamp").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC"),
        pl.col("turbine").cast(pl.Int8),
    )
    flags = flags.unique(subset=["turbine", "timestamp"], keep="first")
    return flags


def apply_flags(scada: pl.DataFrame, flags: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Set a flagged reading to null. The row stays, so stops are still visible."""
    flag_cols = [name for name in flags.columns if name.startswith("flag_")]
    merged = scada.join(flags.select(["turbine", "timestamp", *flag_cols]), on=["turbine", "timestamp"], how="left")
    matched = float(merged.select(pl.col("flag_any").is_not_null().mean()).item())
    cleared: dict[str, int] = {}
    expressions: list[pl.Expr] = []
    for column, flag_names in FLAG_NULLS.items():
        active = pl.any_horizontal([pl.col(name).fill_null(False) for name in flag_names])
        cleared[column] = int(merged.select(active.sum()).item())
        expressions.append(pl.when(active).then(None).otherwise(pl.col(column)).alias(column))

    temp_bad = pl.col("flag_temperature_out_of_range").fill_null(False) & (
        (pl.col("temp_c") < -40) | (pl.col("temp_c") > 150)
    )
    transformer_bad = pl.col("flag_transformer_temp_sentinel").fill_null(False) | (
        pl.col("flag_temperature_out_of_range").fill_null(False)
        & ((pl.col("transformer_temp") < -40) | (pl.col("transformer_temp") > 200))
    )
    cleared["temp_c"] = int(merged.select(temp_bad.sum()).item())
    cleared["transformer_temp"] = int(merged.select(transformer_bad.sum()).item())
    expressions.append(pl.when(temp_bad).then(None).otherwise(pl.col("temp_c")).alias("temp_c"))
    expressions.append(pl.when(transformer_bad).then(None).otherwise(pl.col("transformer_temp")).alias("transformer_temp"))
    merged = merged.with_columns(expressions).drop(flag_cols)
    summary = {"rows_matched_to_flag_table": round(matched, 6), "values_set_to_null": cleared}
    log.info("flag table matched %.4f of rows", matched)
    return merged, summary


def load_onset() -> pl.DataFrame:
    if not ONSET_PATH.exists():
        raise FileNotFoundError(f"Onset manifest not found at {ONSET_PATH}")
    onset = pl.read_csv(ONSET_PATH)
    return onset.with_columns(
        pl.col("turbine").cast(pl.Int8),
        pl.col("first_valid").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC"),
        pl.col("last_valid").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC"),
    )


def apply_onset(scada: pl.DataFrame, onset: pl.DataFrame) -> pl.DataFrame:
    """Null each signal before the turbine's first valid timestamp. Do not impute."""
    for short, raw_name in ONSET_COLUMNS.items():
        thresholds = onset.filter(pl.col("column") == raw_name).select(
            "turbine",
            pl.col("first_valid").alias("_onset"),
        )
        if thresholds.height == 0:
            raise ValueError(f"Onset manifest has no rows for {raw_name!r}")
        scada = scada.join(thresholds, on="turbine", how="left")
        scada = scada.with_columns(
            pl.when(pl.col("_onset").is_not_null() & (pl.col("timestamp") < pl.col("_onset")))
            .then(None)
            .otherwise(pl.col(short))
            .alias(short)
        ).drop("_onset")
    return scada


def load_elevations() -> pl.DataFrame:
    static = pl.read_csv(STATIC_PATH)
    elevations = static.select(
        pl.col("Title").str.extract(r"(\d+)$", 1).cast(pl.Int8).alias("turbine"),
        pl.col("Elevation (m)").cast(pl.Float64).alias("elevation_m"),
    )
    if elevations.height != 6 or elevations.get_column("elevation_m").null_count() != 0:
        raise ValueError(f"Expected six turbine elevations in {STATIC_PATH}")
    return elevations


def add_physics_columns(scada: pl.DataFrame, elevations: pl.DataFrame) -> pl.DataFrame:
    """Air density, air pressure, and the wind-speed regime bit."""
    regime_start = pl.lit(REGIME_CHANGE)
    scada = scada.join(elevations, on="turbine", how="left")
    temperature_k = pl.col("temp_c") + 273.15
    pressure_pa = 101325.0 * (1.0 - 2.25577e-5 * pl.col("elevation_m")).pow(5.25588)
    density = pressure_pa / (GAS_CONSTANT * temperature_k)
    scada = scada.with_columns(
        pl.when((pl.col("temp_c") > -40) & (pl.col("temp_c") < 60))
        .then(density)
        .otherwise(None)
        .alias("air_density"),
        # Standard-atmosphere pressure at hub elevation. The export has no barometer.
        (pressure_pa / 100.0).alias("air_pressure"),
        pl.when(pl.col("ws").is_null() | (pl.col("ws_std") < 0) | (pl.col("ws_std") > 20))
        .then(None)
        .otherwise(pl.col("ws_std"))
        .alias("ws_std"),
        pl.when(pl.col("ws").is_null() | (pl.col("ws_max") < 0) | (pl.col("ws_max") > 40))
        .then(None)
        .otherwise(pl.col("ws_max"))
        .alias("ws_max"),
        pl.when(pl.col("timestamp") >= regime_start).then(pl.lit(1)).otherwise(pl.lit(0)).cast(pl.Int8).alias("ws_regime"),
    ).drop("elevation_m")
    return scada


def load_events() -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    keep = ["Timestamp start", "Timestamp end", "Status", "IEC category", "Message"]
    for year, turbine, path in discover_status_files():
        zone = read_time_zone(path)
        frame = pl.read_csv(path, comment_prefix="#", infer_schema_length=0)
        missing = [name for name in keep if name not in frame.columns]
        if missing:
            raise ValueError(f"{path.name} is missing {missing}")
        frame = frame.select(keep).with_columns(
            pl.lit(turbine).cast(pl.Int8).alias("turbine"),
            pl.lit(year).cast(pl.Int16).alias("file_year"),
            pl.lit(zone).alias("time_zone"),
        )
        frames.append(frame)
    events = pl.concat(frames, how="vertical")
    # One expression per column: a file's zone is constant, so convert per zone below.
    zones = events.select("time_zone").unique().to_series().to_list()
    parsed: list[pl.DataFrame] = []
    for zone in zones:
        part = events.filter(pl.col("time_zone") == zone)
        part = part.with_columns(
            parse_timestamp("Timestamp start", zone).alias("start"),
            pl.col("Timestamp end").str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone="UTC", strict=False).alias("end_utc_naive"),
        )
        if zone.upper() == "UTC":
            part = part.with_columns(pl.col("end_utc_naive").alias("end"))
        else:
            part = part.with_columns(
                pl.col("Timestamp end")
                .str.to_datetime("%Y-%m-%d %H:%M:%S", time_zone=zone, strict=False)
                .dt.convert_time_zone("UTC")
                .alias("end")
            )
        parsed.append(part.drop("end_utc_naive"))
    events = pl.concat(parsed, how="vertical")
    return events


def intervals_overlapping(events: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Keep events that cover a positive duration. Instant messages (end missing) drop out."""
    n_in = events.height
    invalid = events.filter(pl.col("end").is_not_null() & (pl.col("end") < pl.col("start")))
    usable = events.filter(pl.col("end").is_not_null() & (pl.col("end") > pl.col("start")))
    summary = {
        "events_read": n_in,
        "events_with_positive_duration": usable.height,
        "events_end_before_start": invalid.height,
        "events_without_end": int(events.filter(pl.col("end").is_null()).height),
    }
    log.info(
        "events: %s read, %s with a duration, %s with end < start, %s instantaneous",
        f"{n_in:,}",
        f"{usable.height:,}",
        f"{invalid.height:,}",
        f"{summary['events_without_end']:,}",
    )
    return usable, summary


def cover_bins(events: pl.DataFrame) -> pl.DataFrame:
    """10-minute bin starts overlapped by each event: [timestamp, timestamp + 10 min)."""
    empty = pl.DataFrame(
        schema={
            "turbine": pl.Int8,
            "timestamp": pl.Datetime("us", "UTC"),
        }
    )
    if events.is_empty():
        return empty
    covered = (
        events.select(["turbine", "start", "end"])
        .with_columns(
            pl.datetime_ranges(
                pl.col("start").dt.truncate("10m"),
                pl.col("end"),
                interval="10m",
                closed="left",
            ).alias("timestamp")
        )
        .explode("timestamp")
        .filter(
            pl.col("timestamp").is_not_null()
            & (pl.col("timestamp") < pl.col("end"))
            & (pl.col("timestamp") + pl.duration(minutes=10) > pl.col("start"))
        )
        .select(["turbine", "timestamp"])
        .unique()
    )
    return covered


def attach_event_flags(scada: pl.DataFrame, events: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Mark curtailment and maintenance from the event log. Rows are not dropped."""
    curtailment = events.filter(pl.col("Status") == "Curtailment")
    scheduled = events.filter(
        (pl.col("Status") == "Stop") & (pl.col("IEC category") == "Scheduled Maintenance")
    )
    forced = events.filter((pl.col("Status") == "Stop") & (pl.col("IEC category") == "Forced outage"))
    alarm = events.filter(pl.col("Status") == "Warning")
    stop = events.filter(pl.col("Status") == "Stop")
    pieces = {
        "is_curtailment": cover_bins(curtailment),
        "is_alarm": cover_bins(alarm),
        "is_stop": cover_bins(stop),
        "maint_scheduled": cover_bins(scheduled),
        "maint_forced": cover_bins(forced),
    }
    counts = {name: frame.height for name, frame in pieces.items()}
    for name, frame in pieces.items():
        marked = frame.with_columns(pl.lit(1).cast(pl.Int8).alias(name))
        scada = scada.join(marked, on=["turbine", "timestamp"], how="left").with_columns(
            pl.col(name).fill_null(0).cast(pl.Int8)
        )
    log.info("event bins: %s", counts)
    return scada, {"bins": counts}


def turbine_id_list(text: str) -> tuple[int, ...]:
    """Parse a comma-separated turbine list. An empty string keeps every turbine."""
    turbines: list[int] = []
    for piece in text.split(","):
        piece = piece.strip()
        if not piece:
            continue
        if not piece.isdigit():
            raise argparse.ArgumentTypeError(f"{piece!r} is not a turbine id")
        turbine = int(piece)
        if turbine not in KELMARSH_TURBINES:
            raise argparse.ArgumentTypeError(f"turbine {turbine} is outside 1-6")
        if turbine not in turbines:
            turbines.append(turbine)
    return tuple(turbines)


def filter_excluded_turbines(
    scada: pl.DataFrame,
    exclude_train: tuple[int, ...],
    exclude_test: tuple[int, ...],
) -> pl.DataFrame:
    """Drop chosen turbines from training, validation and test.

    Every turbine in ``exclude_train`` is removed from both the training
    and validation files. Call this after the power curve, state labels,
    lags and farm context, so those are still computed from the whole farm.
    """
    excluded = (
        (pl.col("split").is_in(["train", "val"]) & pl.col("turbine").is_in(list(exclude_train)))
        | ((pl.col("split") == "test") & pl.col("turbine").is_in(list(exclude_test)))
    )
    return scada.filter(~excluded)


def assign_split(scada: pl.DataFrame) -> pl.DataFrame:
    """Train 2018-2023, validation 2024, test 2025. Never a random split."""
    train_end = pl.lit(TRAIN_END)
    val_end = pl.lit(VAL_END)
    return scada.with_columns(
        pl.when(pl.col("timestamp") < train_end)
        .then(pl.lit("train"))
        .when(pl.col("timestamp") < val_end)
        .then(pl.lit("val"))
        .otherwise(pl.lit("test"))
        .alias("split")
    )


def ws_bin_expr() -> pl.Expr:
    """0.5 m/s bin floor, rounded so the train curve joins back onto the same key."""
    return (pl.col("ws") / WS_BIN_MS).floor().mul(WS_BIN_MS).round(1).alias("ws_bin")


def fit_power_curve(scada: pl.DataFrame, train_mask: pl.Expr | None = None) -> pl.DataFrame:
    """Median power per 0.5 m/s bin, per turbine and wind-speed regime, train only."""
    if train_mask is None:
        train_mask = pl.col("split") == "train"
    fitting = scada.filter(
        train_mask
        & (pl.col("is_curtailment") == 0)
        & pl.col("power_actual").is_not_null()
        & pl.col("ws").is_not_null()
        & (pl.col("power_actual") > NEAR_ZERO_KW)
        & (pl.col("ws") > CUT_IN_MS)
        & (pl.col("ws") <= CUT_OUT_MS)
    ).with_columns(ws_bin_expr())
    curve = (
        fitting.group_by(["turbine", "ws_regime", "ws_bin"])
        .agg(
            pl.col("power_actual").median().alias("p_curve"),
            pl.len().alias("n_bin"),
        )
        .filter(pl.col("n_bin") >= CURVE_MIN_BIN)
    )
    log.info("power curve bins: %s", curve.height)
    return curve


def assign_state(scada: pl.DataFrame, curve: pl.DataFrame) -> pl.DataFrame:
    """Four operating states. Priority: curtailed, stopped, derated, normal.

    Normal includes ordinary production and available intervals outside the
    producing wind band (below cut-in, or above cut-out), where power near
    zero is the available-power value. Stopped is reserved for power at or
    below zero while the wind is between cut-in and cut-out.
    """
    scada = scada.with_columns(ws_bin_expr())
    scada = scada.join(curve.select(["turbine", "ws_regime", "ws_bin", "p_curve"]), on=["turbine", "ws_regime", "ws_bin"], how="left")
    in_band = (pl.col("ws") > CUT_IN_MS) & (pl.col("ws") <= CUT_OUT_MS)
    stopped = in_band & (pl.col("power_actual") <= NEAR_ZERO_KW)
    derated = (
        in_band
        & (pl.col("power_actual") > NEAR_ZERO_KW)
        & pl.col("p_curve").is_not_null()
        & (pl.col("p_curve") >= DERATE_MIN_EXPECTED_KW)
        & (pl.col("power_actual") < DERATE_RATIO * pl.col("p_curve"))
        & ((pl.col("p_curve") - pl.col("power_actual")) >= DERATE_MIN_SHORTFALL_KW)
    )
    known = pl.col("power_actual").is_not_null() & pl.col("ws").is_not_null()
    scada = scada.with_columns(
        pl.when(pl.col("is_curtailment") == 1)
        .then(pl.lit("curtailed"))
        .when(~known)
        .then(None)
        .when(stopped)
        .then(pl.lit("stopped"))
        .when(derated)
        .then(pl.lit("derated"))
        .otherwise(pl.lit("normal"))
        .alias("state")
    ).drop(["ws_bin", "p_curve"])
    return scada


def add_stage2_features(scada: pl.DataFrame) -> pl.DataFrame:
    """Lags are shifted by one step inside each turbine. Nothing is filled in."""
    local = pl.col("timestamp").dt.convert_time_zone("Europe/London")
    scada = scada.sort(["turbine", "timestamp"]).with_columns(
        local.dt.hour().cast(pl.Int8).alias("hour"),
        local.dt.weekday().cast(pl.Int8).alias("dow"),
        local.dt.month().cast(pl.Int8).alias("month"),
        local.dt.date().is_in(list(ENGLAND_HOLIDAYS)).cast(pl.Int8).alias("is_holiday"),
    )
    scada = scada.with_columns(
        pl.col("availability").shift(1).over("turbine").alias("avail_lag1"),
        pl.col("availability")
        .shift(1)
        .rolling_mean(window_size=ROLL_STEPS, min_samples=ROLL_MIN_SAMPLES)
        .over("turbine")
        .alias("avail_roll6h"),
    )
    observed = pl.col("availability").is_not_null().cast(pl.Float64)
    scada = scada.with_columns(
        pl.col("availability").sum().over("timestamp").alias("_avail_sum"),
        observed.sum().over("timestamp").alias("_avail_n"),
        observed.alias("_avail_self"),
    )
    others = pl.col("_avail_n") - pl.col("_avail_self")
    scada = scada.with_columns(
        pl.when(others > 0)
        .then((pl.col("_avail_sum") - pl.col("availability").fill_null(0.0)) / others)
        .otherwise(None)
        .alias("farm_avail_others")
    ).drop(["_avail_sum", "_avail_n", "_avail_self"])
    return scada


def row_count_check(scada: pl.DataFrame) -> list[dict]:
    """Accept a full civil year, or a shorter series that is continuous and reaches 31 December.

    The 2016 export starts on 3 January, so it has 52,416 rows rather than the
    52,704 slots in that leap year. A hole inside the span, or a series that
    stops before the last interval of the year, still fails.
    """
    counts = (
        scada.group_by(["turbine", "year"])
        .agg(
            pl.len().alias("rows"),
            pl.col("timestamp").min().alias("first_timestamp"),
            pl.col("timestamp").max().alias("last_timestamp"),
        )
        .sort(["year", "turbine"])
    )
    rows: list[dict] = []
    for record in counts.iter_rows(named=True):
        year = int(record["year"])
        observed = int(record["rows"])
        first = record["first_timestamp"]
        last = record["last_timestamp"]
        span = int((last - first).total_seconds() // 600) + 1
        full_year = expected_intervals(year)
        year_end = datetime(year, 12, 31, 23, 50, tzinfo=timezone.utc)
        continuous = observed == span
        reaches_year_end = last == year_end
        rows.append(
            {
                "turbine": int(record["turbine"]),
                "year": year,
                "rows": observed,
                "expected_full_year": full_year,
                "span_intervals": span,
                "first_timestamp": first.isoformat(),
                "last_timestamp": last.isoformat(),
                "match": continuous and reaches_year_end and span <= full_year,
            }
        )
    return rows


def nan_vs_onset(scada: pl.DataFrame, onset: pl.DataFrame) -> list[dict]:
    """Compare nulls with the onset manifest. Pre-onset values must not survive."""
    report: list[dict] = []
    for short in SIGNAL_FOR_NAN_CHECK:
        raw_name = ONSET_COLUMNS[short]
        thresholds = onset.filter(pl.col("column") == raw_name).select(
            "turbine",
            pl.col("first_valid").alias("_onset"),
            pl.col("n_valid").alias("manifest_n_valid_2016_2024"),
        )
        joined = scada.select(["turbine", "timestamp", short]).join(thresholds, on="turbine", how="left")
        before = pl.col("timestamp") < pl.col("_onset")
        stats = joined.select(
            pl.col(short).is_null().mean().alias("null_fraction"),
            before.sum().alias("rows_before_onset"),
            (before & pl.col(short).is_not_null()).sum().alias("non_null_before_onset"),
            pl.col(short).is_not_null().sum().alias("n_valid_in_window"),
        )
        record = stats.row(0, named=True)
        manifest_total = int(thresholds.get_column("manifest_n_valid_2016_2024").sum())
        report.append(
            {
                "signal": short,
                "source_column": raw_name,
                "null_fraction": round(float(record["null_fraction"]), 6),
                "rows_before_onset": int(record["rows_before_onset"]),
                "non_null_before_onset": int(record["non_null_before_onset"]),
                "n_valid_2018_2024": int(record["n_valid_in_window"]),
                "manifest_n_valid_2016_2024": manifest_total,
            }
        )
    return report


def regime_check(scada: pl.DataFrame) -> dict:
    """Confirm the April 2018 wind-speed definition change on the deduped series."""

    def _errors(part: pl.DataFrame) -> dict:
        if part.is_empty():
            return {"rows": 0}
        usable = part.drop_nulls(["ws", "ws1", "ws2"])
        summary = usable.select(
            (pl.col("ws") - (pl.col("ws1") + pl.col("ws2")) / 2).abs().median().alias("median_abs_vs_sensor_mean"),
            (pl.col("ws") - pl.col("ws2")).abs().median().alias("median_abs_vs_sensor2"),
            pl.len().alias("rows"),
        )
        row = summary.row(0, named=True)
        return {key: (round(float(value), 6) if key != "rows" else int(value)) for key, value in row.items()}

    return {
        "change_at_utc": "2018-04-11 00:00:00",
        "before_mean_of_sensors": _errors(scada.filter(pl.col("ws_regime") == 0)),
        "after_single_sensor": _errors(scada.filter(pl.col("ws_regime") == 1)),
    }


def state_distribution(scada: pl.DataFrame) -> list[dict]:
    totals = scada.group_by("split").agg(pl.len().alias("n_split"))
    counts = scada.group_by(["split", "state"]).agg(pl.len().alias("rows")).join(totals, on="split")
    counts = counts.with_columns((pl.col("rows") / pl.col("n_split")).alias("share")).sort(["split", "state"])
    rows = []
    for record in counts.iter_rows(named=True):
        rows.append(
            {
                "split": record["split"],
                "state": record["state"],
                "rows": int(record["rows"]),
                "share": round(float(record["share"]), 6),
            }
        )
    return rows


def correlation_check(frame: pl.DataFrame, features: list[str], target: str) -> list[dict]:
    rows: list[dict] = []
    if frame.height == 0 or target not in frame.columns:
        return rows
    for feature in features:
        if feature not in frame.columns or feature == target:
            continue
        value = frame.select(
            pl.corr(pl.col(feature).cast(pl.Float64), pl.col(target).cast(pl.Float64))
        ).item()
        rows.append(
            {
                "feature": feature,
                "target": target,
                "corr": None if value is None else round(float(value), 6),
            }
        )
    return rows


def hard_failures(report: dict) -> list[str]:
    problems: list[str] = []
    zones = {item["time_zone"] for item in report["file_stats"]}
    if zones != {"UTC"}:
        problems.append(f"Turbine files are not all UTC: {sorted(zones)}")
    for item in report["row_counts"]:
        if not item["match"]:
            problems.append(
                f"T{item['turbine']} {item['year']}: {item['rows']} rows from "
                f"{item['first_timestamp']} to {item['last_timestamp']}, "
                f"span {item['span_intervals']}, full year {item['expected_full_year']}"
            )
    if report["duplicate_timestamps_remaining"] != 0:
        problems.append(f"Duplicate timestamps remaining: {report['duplicate_timestamps_remaining']}")
    for item in report["nan_vs_onset"]:
        if item["non_null_before_onset"] != 0:
            problems.append(
                f"{item['signal']} has {item['non_null_before_onset']} values before its onset"
            )
    matched = report["flags"]["rows_matched_to_flag_table"]
    if matched < 0.99:
        problems.append(f"Flag table matched only {matched:.4f} of SCADA rows")
    for item in report["file_stats"]:
        if item["year"] in (2023, 2024) and item["ws_null_fraction_after_dedupe"] > 0.25:
            problems.append(
                f"T{item['turbine']} {item['year']} wind speed is "
                f"{item['ws_null_fraction_after_dedupe']:.1%} null after keep-first dedupe. "
                "The measured copy was not the one kept."
            )
    if report["stage1_good_wind_zeros"] != 0:
        problems.append(f"Stage 1 contains {report['stage1_good_wind_zeros']} good-wind zeros")
    return problems


def build_report(
    scada: pl.DataFrame,
    file_stats: list[dict],
    flag_summary: dict,
    event_summary: dict,
    event_bins: dict,
    onset: pl.DataFrame,
    curve: pl.DataFrame,
) -> dict:
    duplicate_remaining = int(scada.select(["turbine", "timestamp"]).is_duplicated().sum())
    stage1 = scada.filter(pl.col("state") == "normal")
    good_wind_zeros = int(
        stage1.filter(
            (pl.col("ws") > CUT_IN_MS) & (pl.col("ws") <= CUT_OUT_MS) & (pl.col("power_actual") <= NEAR_ZERO_KW)
        ).height
    )
    train = scada.filter(pl.col("split") == "train")
    stage1_train = stage1.filter(pl.col("split") == "train")
    same_time_stage2 = [
        feature
        for feature in STAGE2_FEATURES
        if feature not in {"avail_lag1", "avail_roll6h", "turbine"}
    ]
    report = {
        "source_doi": SOURCE_DOI,
        "flag_and_onset_doi": FLAG_DOI,
        "local_years": "2018-2024 (2016-2017 are not in data/raw)",
        "time_split": {"train": "2018-2021", "val": "2022", "test": "2023-2024"},
        "rated_kw": RATED_KW,
        "cut_in_m_s": CUT_IN_MS,
        "cut_out_m_s": CUT_OUT_MS,
        "derate_rule": {
            "ratio_of_train_median_curve": DERATE_RATIO,
            "min_shortfall_kw": DERATE_MIN_SHORTFALL_KW,
            "min_expected_kw": DERATE_MIN_EXPECTED_KW,
            "curve_fit_on": "train, not curtailed, power > 0, cut-in < wind <= cut-out",
        },
        "file_stats": file_stats,
        "duplicates_removed": int(sum(item["duplicates_removed"] for item in file_stats)),
        "duplicate_timestamps_remaining": duplicate_remaining,
        "row_counts": row_count_check(scada),
        "flags": flag_summary,
        "events": event_summary,
        "event_bins": event_bins,
        "nan_vs_onset": nan_vs_onset(scada, onset),
        "wind_speed_regime": regime_check(scada),
        "state_distribution": state_distribution(scada),
        "rows": {
            "all": scada.height,
            "stage1": stage1.height,
            "stage2": scada.height,
            "stage1_by_split": {
                name: stage1.filter(pl.col("split") == name).height for name in ("train", "val", "test")
            },
            "stage2_by_split": {
                name: scada.filter(pl.col("split") == name).height for name in ("train", "val", "test")
            },
        },
        "stage1_zero_power_share": round(
            float(stage1.select((pl.col("power_actual") <= 0).mean()).item() or 0.0), 6
        ),
        "stage1_good_wind_zeros": good_wind_zeros,
        "power_curve_bins": curve.height,
        "correlation_stage1_train_vs_power_actual": correlation_check(stage1_train, STAGE1_FEATURES, "power_actual"),
        "correlation_stage2_train_vs_availability": correlation_check(train, same_time_stage2, "availability"),
        "correlation_stage2_train_lags_vs_availability": correlation_check(
            train, ["avail_lag1", "avail_roll6h"], "availability"
        ),
        "stage1_features": STAGE1_FEATURES,
        "stage1_target": STAGE1_TARGET,
        "stage2_features": STAGE2_FEATURES,
        "stage2_targets": STAGE2_TARGETS,
        "stage2_columns_not_features": ["power_actual", "capacity_factor"],
        "imputation": "none",
        "scaling": "none; fit any future scaler on the training split only",
    }
    leaky = [
        item
        for item in report["correlation_stage1_train_vs_power_actual"]
        + report["correlation_stage2_train_vs_availability"]
        if item["corr"] is not None and abs(item["corr"]) >= LEAKAGE_CORR
    ]
    report["same_timestamp_correlations_at_or_above_0_99"] = leaky
    report["hard_failures"] = hard_failures(report)
    return report


def turbines_in_split(frame: pl.DataFrame, split: str) -> list[int]:
    return [int(turbine) for turbine in frame.filter(pl.col("split") == split)["turbine"].unique().sort().to_list()]


def apply_written_split_stats(
    report: dict,
    written: pl.DataFrame,
    exclude_train: tuple[int, ...],
    exclude_test: tuple[int, ...],
) -> None:
    """Point the report at the files that will be written, after turbine filters."""
    stage1 = written.filter(pl.col("state") == "normal")
    train = written.filter(pl.col("split") == "train")
    stage1_train = stage1.filter(pl.col("split") == "train")
    same_time_stage2 = [
        feature
        for feature in STAGE2_FEATURES
        if feature not in {"avail_lag1", "avail_roll6h", "turbine"}
    ]
    report["rows_before_turbine_exclusion"] = {
        "all": report["rows"]["all"],
        "stage1": report["rows"]["stage1"],
        "stage2": report["rows"]["stage2"],
        "stage1_by_split": report["rows"]["stage1_by_split"],
        "stage2_by_split": report["rows"]["stage2_by_split"],
    }
    report["turbine_exclusion"] = {
        "excluded_from_train": list(exclude_train),
        "excluded_from_val": list(exclude_train),
        "excluded_from_test": list(exclude_test),
        "train_turbines": turbines_in_split(written, "train"),
        "val_turbines": turbines_in_split(written, "val"),
        "test_turbines": turbines_in_split(written, "test"),
        "applied_after": (
            "Power curve, operating state, lags and farm context are computed "
            "on every turbine. Turbines excluded from training are then removed "
            "from the training and validation files, and turbines excluded from "
            "testing are removed from the test files."
        ),
    }
    report["state_distribution"] = state_distribution(written)
    report["rows"] = {
        "all": written.height,
        "stage1": stage1.height,
        "stage2": written.height,
        "stage1_by_split": {
            name: stage1.filter(pl.col("split") == name).height for name in ("train", "val", "test")
        },
        "stage2_by_split": {
            name: written.filter(pl.col("split") == name).height for name in ("train", "val", "test")
        },
    }
    report["correlation_stage1_train_vs_power_actual"] = correlation_check(stage1_train, STAGE1_FEATURES, "power_actual")
    report["correlation_stage2_train_vs_availability"] = correlation_check(train, same_time_stage2, "availability")
    report["correlation_stage2_train_lags_vs_availability"] = correlation_check(
        train, ["avail_lag1", "avail_roll6h"], "availability"
    )
    leaky = [
        item
        for item in report["correlation_stage1_train_vs_power_actual"]
        + report["correlation_stage2_train_vs_availability"]
        if item["corr"] is not None and abs(item["corr"]) >= LEAKAGE_CORR
    ]
    report["same_timestamp_correlations_at_or_above_0_99"] = leaky


def save_outputs(
    scada: pl.DataFrame,
    onset: pl.DataFrame,
    flags: pl.DataFrame,
    curve: pl.DataFrame,
    report: dict,
) -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for split in ("train", "val", "test"):
        part = scada.filter(pl.col("split") == split).sort(["turbine", "timestamp"])
        outputs = {
            f"stage1_{split}.parquet": part.filter(pl.col("state") == "normal").select(STAGE1_COLUMNS),
            f"stage2_{split}.parquet": part.select(STAGE2_COLUMNS),
        }
        for name, frame in outputs.items():
            path = PREP_DIR / name
            frame.write_parquet(path)
            written.append(str(path.relative_to(ROOT)))
            log.info("wrote %s  %s rows", path.name, f"{frame.height:,}")
    onset_path = PREP_DIR / "onset_manifest.parquet"
    onset.write_parquet(onset_path)
    flag_path = PREP_DIR / "flag_table.parquet"
    flags.write_parquet(flag_path)
    curve_path = PREP_DIR / "power_curve_train.parquet"
    curve.write_parquet(curve_path)
    report_path = PREP_DIR / "preprocessing_report.json"
    report["outputs"] = written + [
        str(onset_path.relative_to(ROOT)),
        str(flag_path.relative_to(ROOT)),
        str(curve_path.relative_to(ROOT)),
        str(report_path.relative_to(ROOT)),
    ]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s", report_path.name)


MERGED_COLUMNS = [
    "timestamp",
    "turbine",
    "year",
    "ws",
    "ws_std",
    "ws_max",
    "wind_dir",
    "nacelle_pos",
    "temp_c",
    "power_actual",
    "rotor_rpm",
    "pitch",
    "availability",
    "air_density",
    "air_pressure",
    "ws_regime",
    "is_curtailment",
    "is_alarm",
    "is_stop",
    "maint_scheduled",
    "maint_forced",
]


def save_merged(
    scada: pl.DataFrame,
    onset: pl.DataFrame,
    flags: pl.DataFrame,
    report: dict,
) -> None:
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    merged = scada.select(MERGED_COLUMNS).sort(["turbine", "timestamp"])
    merged_path = PREP_DIR / "scada_merged.parquet"
    merged.write_parquet(merged_path)
    onset_path = PREP_DIR / "onset_manifest.parquet"
    onset.write_parquet(onset_path)
    flag_path = PREP_DIR / "flag_table.parquet"
    flags.write_parquet(flag_path)
    report["outputs"] = [
        str(merged_path.relative_to(ROOT)),
        str(onset_path.relative_to(ROOT)),
        str(flag_path.relative_to(ROOT)),
        "data/prep/preprocessing_report.json",
    ]
    report["rows_written"] = merged.height
    report["years_written"] = [int(year) for year in merged["year"].unique().sort().to_list()]
    report_path = PREP_DIR / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("wrote %s  %s rows", merged_path.name, f"{merged.height:,}")


def run(rebuild: bool = False) -> int:
    setup_logging("data_preprocessing")
    if not ONSET_PATH.exists() or not any(DERIVED_DIR.glob("flags_*.csv.gz")):
        raise FileNotFoundError(
            "The v4 flag table and onset manifest are required in "
            f"{DERIVED_DIR}. Download derived_flags_and_onset_manifest.zip "
            f"from https://doi.org/{FLAG_DOI}."
        )
    scada, file_stats = load_scada(rebuild=rebuild)
    log.info("assembled %s rows", f"{scada.height:,}")
    flags = load_flags()
    scada, flag_summary = apply_flags(scada, flags)
    onset = load_onset()
    scada = apply_onset(scada, onset)
    scada = add_physics_columns(scada, load_elevations())
    events, event_summary = intervals_overlapping(load_events())
    scada, event_bins = attach_event_flags(scada, events)
    duplicate_remaining = int(scada.select(["turbine", "timestamp"]).is_duplicated().sum())
    report = {
        "source_doi": SOURCE_DOI,
        "flag_and_onset_doi": FLAG_DOI,
        "merged_years": "every year present in data/raw; stage and time splits happen after feature engineering",
        "file_stats": file_stats,
        "duplicates_removed": int(sum(item["duplicates_removed"] for item in file_stats)),
        "duplicate_timestamps_remaining": duplicate_remaining,
        "row_counts": row_count_check(scada),
        "flags": flag_summary,
        "events": event_summary,
        "event_bins": event_bins,
        "nan_vs_onset": nan_vs_onset(scada, onset),
        "wind_speed_regime": regime_check(scada),
        "imputation": "none",
    }
    problems = []
    if duplicate_remaining != 0:
        problems.append(f"Duplicate timestamps remaining: {duplicate_remaining}")
    for item in report["row_counts"]:
        if not item["match"]:
            problems.append(
                f"T{item['turbine']} {item['year']}: {item['rows']} rows from "
                f"{item['first_timestamp']} to {item['last_timestamp']}, "
                f"span {item['span_intervals']}, full year {item['expected_full_year']}"
            )
    for item in report["nan_vs_onset"]:
        if item["non_null_before_onset"] != 0:
            problems.append(f"{item['signal']} has {item['non_null_before_onset']} values before its onset")
    if report["flags"]["rows_matched_to_flag_table"] < 0.99:
        problems.append("Flag table matched less than 99% of SCADA rows")
    report["hard_failures"] = problems
    if problems:
        PREP_DIR.mkdir(parents=True, exist_ok=True)
        (PREP_DIR / "preprocessing_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for problem in problems:
            log.error("%s", problem)
        log.error("Merged file was not written. See data/prep/preprocessing_report.json")
        return 1
    save_merged(scada, onset, flags, report)
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Merge and clean every Kelmarsh year into data/prep/scada_merged.parquet."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Ignore cached per-file parquet and read the raw CSVs again.",
    )
    args = parser.parse_args()
    raise SystemExit(run(rebuild=args.rebuild))
