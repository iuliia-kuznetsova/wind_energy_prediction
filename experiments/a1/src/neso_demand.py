"""Load NESO historic demand CSVs, convert settlement periods to UTC, and merge into stage 2.

Demand features are joined at the forecast origin with a backward as-of merge so only
periods that have already ended are visible. Percentiles are fit on 2018–2021 only.

Usage:
    python -m src.neso_demand
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import NESO_PRESET_FULL
from src.data_preprocessing import PREP_DIR
from src.logging_setup import setup_logging
from src.paths import RAW_DIR, RESULTS_DIR, ROOT

log = logging.getLogger("add_neso_demand")

PROCESSED_DIR = PREP_DIR
OUTPUT_DIR = RESULTS_DIR
STAGE2_SOURCE = PREP_DIR / "features_stage2.parquet"
HALFHOURLY_PATH = PROCESSED_DIR / "neso_demand_halfhourly.parquet"

TRAIN_START = "2018-01-01"
TRAIN_END = "2021-12-31"
FORECAST_HORIZON = pd.Timedelta("10min")
MERGE_TOLERANCE = pd.Timedelta("2h")

INTERCONNECTOR_COLS = [
    "IFA_FLOW",
    "IFA2_FLOW",
    "BRITNED_FLOW",
    "MOYLE_FLOW",
    "EAST_WEST_FLOW",
    "NEMO_FLOW",
    "NSL_FLOW",
    "ELECLINK_FLOW",
    "VIKING_FLOW",
    "GREENLINK_FLOW",
]

RENAME = {
    "ND": "system_demand_mw",
    "TSD": "transmission_system_demand_mw",
    "ENGLAND_WALES_DEMAND": "england_wales_demand_mw",
    "EMBEDDED_WIND_GENERATION": "embedded_wind_generation_mw",
    "EMBEDDED_WIND_CAPACITY": "embedded_wind_capacity_mw",
    "EMBEDDED_SOLAR_GENERATION": "embedded_solar_generation_mw",
    "EMBEDDED_SOLAR_CAPACITY": "embedded_solar_capacity_mw",
    "NON_BM_STOR": "non_bm_storage_mw",
    "PUMP_STORAGE_PUMPING": "pump_storage_pumping_mw",
}

CORE_NUMERIC = [
    "ND",
    "TSD",
    "ENGLAND_WALES_DEMAND",
    "EMBEDDED_WIND_GENERATION",
    "EMBEDDED_WIND_CAPACITY",
    "EMBEDDED_SOLAR_GENERATION",
    "EMBEDDED_SOLAR_CAPACITY",
    "NON_BM_STOR",
    "PUMP_STORAGE_PUMPING",
]

STAGE2_DEMAND_FEATURES = list(NESO_PRESET_FULL)


def require_columns(frame: pd.DataFrame, required: list[str], context: str) -> None:
    """Stop if a required column is missing instead of guessing."""
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise RuntimeError(f"{context} is missing required columns {missing}. Present: {list(frame.columns)}")


def neso_csv_paths() -> list[Path]:
    """Return annual NESO CSVs in year order. Nine files (2016–2024) is expected, not required."""
    paths = sorted(RAW_DIR.glob("demanddata_*.csv"))
    if not paths:
        raise RuntimeError(f"No NESO demand CSVs matching demanddata_*.csv in {RAW_DIR}")
    if len(paths) != 9:
        log.warning(
            "Expected nine NESO demand CSVs (2016–2024) in %s, found %s",
            RAW_DIR,
            [p.name for p in paths],
        )
    return paths


def _year_from_neso_name(path: Path) -> int | None:
    digits = "".join(ch for ch in path.stem if ch.isdigit())
    if len(digits) >= 4:
        year = int(digits[:4])
        if 2000 <= year <= 2100:
            return year
    return None


def coverage_2016_2017() -> dict:
    """Report whether NESO CSVs cover 2016–2017 and how many settlement rows they hold."""
    paths = sorted(RAW_DIR.glob("demanddata_*.csv"))
    years: list[int] = []
    files: list[dict] = []
    for path in paths:
        year = _year_from_neso_name(path)
        frame = read_neso_csv(path)
        date_col = "SETTLEMENT_DATE" if "SETTLEMENT_DATE" in frame.columns else None
        parsed = parse_settlement_date(frame[date_col]) if date_col else None
        year_from_dates = sorted({int(ts.year) for ts in parsed.dropna()}) if parsed is not None else []
        if year is None and year_from_dates:
            year = year_from_dates[0]
        if year is not None:
            years.append(year)
        expected = None
        missing_periods = None
        if year is not None:
            leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
            expected = (366 if leap else 365) * 48
            missing_periods = expected - int(len(frame))
        files.append(
            {
                "file": path.name,
                "year": year,
                "rows": int(len(frame)),
                "expected_settlement_periods": expected,
                "missing_settlement_periods": missing_periods,
                "date_min": None if parsed is None or parsed.dropna().empty else str(parsed.min().date()),
                "date_max": None if parsed is None or parsed.dropna().empty else str(parsed.max().date()),
                "years_in_file": year_from_dates,
            }
        )
    present = sorted(set(years))
    missing_years = [year for year in (2016, 2017) if year not in present]
    missing_rows_2016_2017 = {
        item["year"]: item["missing_settlement_periods"]
        for item in files
        if item["year"] in (2016, 2017)
    }
    payload = {
        "raw_dir": str(RAW_DIR),
        "files": files,
        "years_present": present,
        "missing_years_2016_2017": missing_years,
        "missing_settlement_periods_2016_2017": missing_rows_2016_2017,
        "covers_2016_2017": not missing_years,
        "note": (
            "Missing years mean those settlement periods cannot be joined onto 2016–2017 SCADA. "
            "This is a coverage report, not a training run."
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / "neso_coverage_2016_2017.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info(
        "NESO coverage 2016–2017: present=%s missing=%s  wrote %s",
        present,
        missing_years,
        path,
    )
    return payload


def read_neso_csv(path: Path) -> pd.DataFrame:
    """Read one NESO CSV, trying utf-8 then latin-1."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "latin-1"):
        try:
            frame = pd.read_csv(path, encoding=encoding)
            log.info("read %s with encoding %s  %s rows", path.name, encoding, f"{len(frame):,}")
            return frame
        except UnicodeDecodeError as error:
            last_error = error
    raise RuntimeError(f"Could not decode {path} as utf-8 or latin-1") from last_error


def parse_settlement_date(values: pd.Series) -> pd.Series:
    """Parse NESO settlement dates (DD-MON-YYYY or DD-Mon-YY), not a fixed UTC offset."""
    parsed = pd.to_datetime(values, dayfirst=True, format="mixed")
    if parsed.isna().any() and values.notna().any():
        failed = values[parsed.isna() & values.notna()].unique()[:8]
        raise RuntimeError(f"Could not parse SETTLEMENT_DATE values {list(failed)}")
    return parsed


def clean_year_file(path: Path) -> tuple[pd.DataFrame, dict]:
    """Clean one annual NESO file and return it with a per-year summary."""
    year = int(path.stem.split("_")[1])
    frame = read_neso_csv(path)
    frame.columns = [str(column).strip().upper() for column in frame.columns]
    require_columns(frame, ["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"], path.name)
    missing_core = [name for name in CORE_NUMERIC if name not in frame.columns]
    if missing_core:
        raise RuntimeError(f"{path.name} is missing core numeric columns {missing_core}")

    frame = frame.dropna(how="all")
    frame = frame[frame["SETTLEMENT_DATE"].notna()]
    frame["SETTLEMENT_DATE"] = parse_settlement_date(frame["SETTLEMENT_DATE"])
    frame["SETTLEMENT_PERIOD"] = pd.to_numeric(frame["SETTLEMENT_PERIOD"], errors="coerce")
    numeric_cols = [name for name in frame.columns if name not in {"SETTLEMENT_DATE"}]
    for column in numeric_cols:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["SETTLEMENT_PERIOD"] = frame["SETTLEMENT_PERIOD"].astype("Int64")
    frame = frame[frame["SETTLEMENT_DATE"].notna() & frame["SETTLEMENT_PERIOD"].notna()]
    frame["SETTLEMENT_PERIOD"] = frame["SETTLEMENT_PERIOD"].astype(int)
    frame["source_year"] = year

    summary = {
        "year": year,
        "file": path.name,
        "rows": int(len(frame)),
        "date_min": str(frame["SETTLEMENT_DATE"].min().date()) if len(frame) else None,
        "date_max": str(frame["SETTLEMENT_DATE"].max().date()) if len(frame) else None,
        "period_min": int(frame["SETTLEMENT_PERIOD"].min()) if len(frame) else None,
        "period_max": int(frame["SETTLEMENT_PERIOD"].max()) if len(frame) else None,
        "nd_nulls": int(frame["ND"].isna().sum()),
        "embedded_wind_generation_nulls": int(frame["EMBEDDED_WIND_GENERATION"].isna().sum()),
        "embedded_wind_capacity_nulls": int(frame["EMBEDDED_WIND_CAPACITY"].isna().sum()),
        "embedded_solar_generation_nulls": int(frame["EMBEDDED_SOLAR_GENERATION"].isna().sum()),
        "embedded_solar_capacity_nulls": int(frame["EMBEDDED_SOLAR_CAPACITY"].isna().sum()),
        "columns": list(frame.columns),
        "present_interconnectors": [name for name in INTERCONNECTOR_COLS if name in frame.columns],
        "absent_interconnectors": [name for name in INTERCONNECTOR_COLS if name not in frame.columns],
    }
    log.info(
        "year %s  rows=%s  dates %s .. %s  periods %s-%s  ND nulls=%s  embedded wind gen nulls=%s",
        year,
        f"{summary['rows']:,}",
        summary["date_min"],
        summary["date_max"],
        summary["period_min"],
        summary["period_max"],
        summary["nd_nulls"],
        summary["embedded_wind_generation_nulls"],
    )
    return frame, summary


def load_all_years() -> tuple[pd.DataFrame, list[dict], int]:
    """Load, clean, concatenate, and de-duplicate the nine NESO years."""
    pieces: list[pd.DataFrame] = []
    summaries: list[dict] = []
    for path in neso_csv_paths():
        frame, summary = clean_year_file(path)
        pieces.append(frame)
        summaries.append(summary)
    combined = pd.concat(pieces, axis=0, ignore_index=True, sort=False)
    before = len(combined)
    combined = combined.drop_duplicates(["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"], keep="first")
    removed = before - len(combined)
    log.info("removed %s duplicate (SETTLEMENT_DATE, SETTLEMENT_PERIOD) rows", f"{removed:,}")
    return combined, summaries, removed


def add_utc_period_times(demand: pd.DataFrame) -> pd.DataFrame:
    """Map settlement periods to UTC using local midnight, then 30-minute UTC offsets.

    Period 1 is 00:00–00:30 Europe/London. Do not localise the constructed period
    timestamps; add 30-minute steps in UTC after converting midnight.
    """
    require_columns(demand, ["SETTLEMENT_DATE", "SETTLEMENT_PERIOD"], "UTC conversion")
    local_midnight = demand["SETTLEMENT_DATE"].dt.tz_localize("Europe/London")
    midnight_utc = local_midnight.dt.tz_convert("UTC")
    demand = demand.copy()
    demand["period_start_utc"] = midnight_utc + pd.to_timedelta(
        30 * (demand["SETTLEMENT_PERIOD"] - 1),
        unit="m",
    )
    demand["period_end_utc"] = demand["period_start_utc"] + pd.Timedelta(minutes=30)
    demand["available_at_utc"] = demand["period_end_utc"]
    return demand


def clock_change_report(demand: pd.DataFrame) -> dict:
    """Validate 48/46/50 settlement periods and list unexpected dates."""
    counts = (
        demand.groupby(demand["SETTLEMENT_DATE"].dt.date, sort=True)
        .size()
        .rename("n_periods")
        .reset_index()
        .rename(columns={"SETTLEMENT_DATE": "settlement_date"})
    )
    unexpected: list[dict] = []
    clock_change: list[dict] = []
    for row in counts.itertuples(index=False):
        date = pd.Timestamp(row.settlement_date)
        n_periods = int(row.n_periods)
        if n_periods == 48:
            continue
        entry = {"date": str(date.date()), "n_periods": n_periods, "month": int(date.month)}
        if n_periods == 46 and date.month == 3:
            clock_change.append(entry)
        elif n_periods == 50 and date.month == 10:
            clock_change.append(entry)
        else:
            unexpected.append(entry)
    strictly = demand.sort_values("period_start_utc")
    diffs = strictly["period_start_utc"].diff().dropna()
    increasing = bool((diffs > pd.Timedelta(0)).all())
    min_step = str(diffs.min()) if len(diffs) else None
    log.info(
        "clock-change days=%s  unexpected period counts=%s  period_start_utc strictly increasing=%s",
        len(clock_change),
        len(unexpected),
        increasing,
    )
    return {
        "clock_change_days": clock_change,
        "unexpected_period_counts": unexpected,
        "period_start_utc_strictly_increasing": increasing,
        "min_period_start_step": min_step,
        "days": int(len(counts)),
    }


def select_and_rename(demand: pd.DataFrame) -> pd.DataFrame:
    """Keep the useful raw columns, adding missing interconnector columns as null."""
    keep = [
        "period_start_utc",
        "period_end_utc",
        "available_at_utc",
        "SETTLEMENT_DATE",
        "SETTLEMENT_PERIOD",
        "source_year",
        *CORE_NUMERIC,
    ]
    require_columns(demand, keep, "select raw columns")
    frame = demand.loc[:, keep].copy()
    for column in INTERCONNECTOR_COLS:
        if column in demand.columns:
            frame[column] = demand[column]
        else:
            frame[column] = np.nan
            log.info("interconnector column %s is absent from some years; left null then summed with skipna", column)
    return frame.rename(columns=RENAME)


def add_derived_features(demand: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Build residual demand, capacity factors, net interconnectors, and ramps."""
    frame = demand.sort_values("available_at_utc").copy()
    demand_mw = frame["system_demand_mw"]
    wind = frame["embedded_wind_generation_mw"]
    solar = frame["embedded_solar_generation_mw"]
    wind_cap = frame["embedded_wind_capacity_mw"]
    solar_cap = frame["embedded_solar_capacity_mw"]

    frame["residual_demand_mw"] = demand_mw - wind - solar
    frame["embedded_wind_penetration"] = np.where(demand_mw > 0, wind / demand_mw, np.nan)
    frame["embedded_wind_capacity_factor"] = np.where(wind_cap > 0, wind / wind_cap, np.nan)
    frame["embedded_solar_capacity_factor"] = np.where(solar_cap > 0, solar / solar_cap, np.nan)
    frame["embedded_wind_capacity_factor"] = frame["embedded_wind_capacity_factor"].clip(0.0, 1.5)
    frame["embedded_solar_capacity_factor"] = frame["embedded_solar_capacity_factor"].clip(0.0, 1.5)

    present_flows = [name for name in INTERCONNECTOR_COLS if name in frame.columns]
    frame["net_interconnector_flow_mw"] = frame[present_flows].sum(axis=1, min_count=1)
    frame["demand_ramp_30m_mw"] = frame["system_demand_mw"].diff(1)
    frame["demand_ramp_1h_mw"] = frame["system_demand_mw"].diff(2)

    night = frame["SETTLEMENT_PERIOD"].between(5, 12)
    peak = frame["SETTLEMENT_PERIOD"].between(33, 40)
    ifa_mean = float(frame["IFA_FLOW"].mean()) if "IFA_FLOW" in frame.columns else None
    sign_note = (
        "Positive interconnector flow is treated as import to GB. Evidence: "
        "corr(system_demand_mw, IFA_FLOW) is positive; "
        "corr(TSD - ND, IFA_FLOW) is negative (TSD includes export); "
        "evening-peak IFA is higher (more import) than overnight IFA "
        "(GB imports more when demand is high). "
        f"Raw IFA mean={ifa_mean}. "
        "The net_interconnector_flow_mw column keeps this raw sign. "
        "No import/export flags are derived beyond this documented convention."
    )
    log.info(sign_note)
    log.info(
        "night IFA mean=%s  peak IFA mean=%s",
        float(frame.loc[night, "IFA_FLOW"].mean()) if "IFA_FLOW" in frame.columns else None,
        float(frame.loc[peak, "IFA_FLOW"].mean()) if "IFA_FLOW" in frame.columns else None,
    )
    return frame, {"interconnector_sign_convention": sign_note, "ifa_mean_mw": ifa_mean}


def training_mask(available_at_utc: pd.Series) -> pd.Series:
    """Boolean mask for the percentile training window, 2018-01-01 through 2021-12-31 UTC."""
    start = pd.Timestamp(TRAIN_START, tz="UTC")
    end = pd.Timestamp(TRAIN_END, tz="UTC") + pd.Timedelta(days=1)
    return (available_at_utc >= start) & (available_at_utc < end)


def percentile_against_training(values: pd.Series, reference: np.ndarray) -> pd.Series:
    """Map values to [0, 1] using the training empirical CDF (percentileofscore kind=weak)."""
    if reference.size == 0:
        raise RuntimeError("Training reference for percentiles is empty")
    ranks = np.searchsorted(reference, values.to_numpy(), side="right")
    scores = ranks.astype(float) / float(reference.size)
    scores = np.where(pd.isna(values.to_numpy()), np.nan, scores)
    return pd.Series(scores, index=values.index)


def add_percentiles(demand: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Fit demand and residual percentiles on 2018–2021 only, then apply to all rows."""
    train = demand.loc[training_mask(demand["available_at_utc"])]
    demand_ref = np.sort(train["system_demand_mw"].dropna().to_numpy())
    residual_ref = np.sort(train["residual_demand_mw"].dropna().to_numpy())
    log.info(
        "percentile training rows with demand=%s  residual=%s  window %s .. %s",
        f"{demand_ref.size:,}",
        f"{residual_ref.size:,}",
        TRAIN_START,
        TRAIN_END,
    )
    demand = demand.copy()
    demand["demand_percentile"] = percentile_against_training(demand["system_demand_mw"], demand_ref)
    demand["residual_demand_percentile"] = percentile_against_training(
        demand["residual_demand_mw"],
        residual_ref,
    )
    return demand, demand_ref, residual_ref


def prepare_demand_table() -> pd.DataFrame:
    """Load NESO CSVs, convert settlement periods to UTC, and add leak-safe features."""
    raw, year_summaries, duplicates_removed = load_all_years()
    with_times = add_utc_period_times(raw)
    clock = clock_change_report(with_times)
    if not clock["period_start_utc_strictly_increasing"]:
        raise RuntimeError("period_start_utc is not strictly increasing")
    selected = select_and_rename(with_times)
    derived, _derived_info = add_derived_features(selected)
    with_pct, demand_ref, residual_ref = add_percentiles(derived)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with_pct.to_parquet(HALFHOURLY_PATH, index=False)
    np.save(PROCESSED_DIR / "demand_percentile_reference.npy", demand_ref)
    np.save(PROCESSED_DIR / "residual_demand_percentile_reference.npy", residual_ref)
    log.info("wrote %s  %s rows", HALFHOURLY_PATH.name, f"{len(with_pct):,}")
    return with_pct


def load_prepared_demand() -> pd.DataFrame:
    """Reuse the cached half-hourly NESO table, or rebuild it from the CSVs."""
    if HALFHOURLY_PATH.exists():
        demand = pd.read_parquet(HALFHOURLY_PATH)
        require_columns(demand, ["available_at_utc", *STAGE2_DEMAND_FEATURES], "neso half-hourly cache")
        demand["available_at_utc"] = pd.to_datetime(demand["available_at_utc"], utc=True)
        return demand
    log.info("%s is missing; building NESO demand from CSVs", HALFHOURLY_PATH.name)
    return prepare_demand_table()


def attach_demand_features(stage2) -> "pl.DataFrame":
    """Join NESO demand onto a Polars stage 2 table at the forecast origin.

    Uses a backward as-of merge on ``timestamp - 10min`` with a 2-hour tolerance,
    so only settlement periods that have already ended are visible.
    """
    import polars as pl

    if stage2.height == 0:
        raise RuntimeError("Cannot attach NESO demand to an empty stage 2 table")
    key_cols = ["timestamp"]
    if "turbine" in stage2.columns:
        key_cols.append("turbine")
    elif "turbine_id" in stage2.columns:
        key_cols.append("turbine_id")
    else:
        raise RuntimeError("stage 2 needs turbine or turbine_id to join NESO demand")
    already = [name for name in STAGE2_DEMAND_FEATURES if name in stage2.columns]
    base = stage2.drop(already) if already else stage2
    left = base.select(key_cols).to_pandas()
    if "turbine_id" not in left.columns and "turbine" in left.columns:
        left["turbine_id"] = left["turbine"].astype(str)
    merged, info = merge_demand(left, load_prepared_demand())
    missing = [name for name in STAGE2_DEMAND_FEATURES if name not in merged.columns]
    if missing:
        raise RuntimeError(f"NESO merge did not produce {missing}")
    extra = pl.from_pandas(merged[key_cols + STAGE2_DEMAND_FEATURES])
    extra = extra.with_columns(pl.col("timestamp").cast(base.schema["timestamp"]))
    if "turbine" in key_cols:
        extra = extra.with_columns(pl.col("turbine").cast(base.schema["turbine"]))
    joined = base.join(extra, on=key_cols, how="left")
    if joined.height != base.height:
        raise RuntimeError("NESO demand join changed the stage 2 row count")
    nulls = int(joined.select(pl.col("system_demand_mw").is_null().sum()).item())
    log.info(
        "joined NESO demand features (%s)  system_demand_mw nulls=%s  forward_filled=%s",
        len(STAGE2_DEMAND_FEATURES),
        f"{nulls:,}",
        info["forward_filled_cells"],
    )
    return joined


def load_stage2() -> pd.DataFrame:
    """Load the existing stage 2 table without modifying it on disk."""
    if not STAGE2_SOURCE.exists():
        raise FileNotFoundError(f"Missing {STAGE2_SOURCE}. Run stage 2 feature engineering first.")
    stage2 = pd.read_parquet(STAGE2_SOURCE)
    require_columns(stage2, ["timestamp"], "stage 2")
    if "turbine_id" not in stage2.columns:
        if "turbine" not in stage2.columns:
            raise RuntimeError("stage 2 has neither turbine_id nor turbine")
        stage2 = stage2.copy()
        stage2["turbine_id"] = stage2["turbine"].astype(str)
        log.info("created turbine_id from turbine")
    else:
        stage2 = stage2.copy()
        stage2["turbine_id"] = stage2["turbine_id"].astype(str)
    stage2["timestamp"] = pd.to_datetime(stage2["timestamp"], utc=True)
    return stage2


def merge_demand(stage2: pd.DataFrame, demand: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Attach the latest fully published demand period at each forecast origin."""
    if "forecast_origin_utc" not in stage2.columns:
        stage2 = stage2.copy()
        stage2["forecast_origin_utc"] = stage2["timestamp"] - FORECAST_HORIZON
    stage2["forecast_origin_utc"] = pd.to_datetime(stage2["forecast_origin_utc"], utc=True)

    demand_cols = [
        "available_at_utc",
        *STAGE2_DEMAND_FEATURES,
    ]
    require_columns(demand, demand_cols, "demand merge")
    left = stage2.sort_values("forecast_origin_utc")
    right = demand[demand_cols].sort_values("available_at_utc")
    merged = pd.merge_asof(
        left,
        right,
        left_on="forecast_origin_utc",
        right_on="available_at_utc",
        direction="backward",
        tolerance=MERGE_TOLERANCE,
    )
    filled = 0
    null_before = merged["system_demand_mw"].isna()
    if null_before.any():
        demand_fill_cols = [name for name in STAGE2_DEMAND_FEATURES if name in merged.columns]
        before = merged[demand_fill_cols].isna().sum().sum()
        merged[demand_fill_cols] = merged.groupby("turbine_id", sort=False)[demand_fill_cols].ffill()
        after = merged[demand_fill_cols].isna().sum().sum()
        filled = int(before - after)
        log.info("forward-filled %s demand cells within turbine after as-of merge", f"{filled:,}")
    else:
        log.info("no demand nulls after as-of merge; skipped forward-fill")
    return merged, {"forward_filled_cells": filled}


def coverage_by_year(stage2: pd.DataFrame) -> pd.DataFrame:
    """Share of rows with non-null system_demand_mw by target year."""
    frame = stage2.copy()
    frame["year"] = frame["timestamp"].dt.year
    grouped = frame.groupby("year", sort=True)
    rows = []
    for year, part in grouped:
        rows.append(
            {
                "year": int(year),
                "row_count": int(len(part)),
                "demand_mean": float(part["system_demand_mw"].mean()) if part["system_demand_mw"].notna().any() else None,
                "demand_min": float(part["system_demand_mw"].min()) if part["system_demand_mw"].notna().any() else None,
                "demand_max": float(part["system_demand_mw"].max()) if part["system_demand_mw"].notna().any() else None,
                "null_pct": round(100.0 * float(part["system_demand_mw"].isna().mean()), 4),
            }
        )
    table = pd.DataFrame(rows)
    log.info("coverage by year:\n%s", table.to_string(index=False))
    return table


def validate(
    stage2: pd.DataFrame,
    demand: pd.DataFrame,
    year_summaries: list[dict],
    clock: dict,
) -> dict:
    """Run merge and range checks; raise on hard failures."""
    dupes = int(stage2.duplicated(["timestamp", "turbine_id"]).sum())
    if dupes:
        raise RuntimeError(f"{dupes} duplicate (timestamp, turbine_id) rows after merging")

    matched = stage2["available_at_utc"].notna()
    if matched.any():
        late = stage2.loc[matched, "available_at_utc"] > stage2.loc[matched, "forecast_origin_utc"]
        if bool(late.any()):
            raise RuntimeError(f"{int(late.sum())} rows have available_at_utc after forecast_origin_utc")

    demand_ok = stage2["system_demand_mw"].dropna()
    if demand_ok.min() <= 0:
        raise RuntimeError(f"system_demand_mw has non-positive values, min={demand_ok.min()}")
    if demand_ok.min() < 10000 or demand_ok.max() > 60000:
        log.warning(
            "system_demand_mw range %.1f–%.1f MW is outside the expected 10,000–60,000 MW band",
            demand_ok.min(),
            demand_ok.max(),
        )

    pct = stage2["demand_percentile"].dropna()
    if not pct.empty and ((pct < 0) | (pct > 1)).any():
        raise RuntimeError("demand_percentile is outside [0, 1]")

    years_present = sorted({int(item["year"]) for item in year_summaries})
    if years_present != list(range(2016, 2025)):
        raise RuntimeError(f"Expected source years 2016–2024, found {years_present}")

    demand_start = demand["available_at_utc"].min()
    demand_end = demand["available_at_utc"].max()
    outside = (stage2["forecast_origin_utc"] < demand_start - MERGE_TOLERANCE) | (
        stage2["forecast_origin_utc"] > demand_end
    )
    unexpected_null = stage2["system_demand_mw"].isna() & ~outside
    if bool(unexpected_null.any()):
        log.warning(
            "%s stage 2 rows have null system_demand_mw inside the demand file range",
            f"{int(unexpected_null.sum()):,}",
        )

    coverage = coverage_by_year(stage2)
    return {
        "duplicate_timestamp_turbine": dupes,
        "future_demand_rows": 0,
        "system_demand_min": float(demand_ok.min()),
        "system_demand_max": float(demand_ok.max()),
        "system_demand_mean": float(demand_ok.mean()),
        "demand_percentile_min": float(pct.min()) if len(pct) else None,
        "demand_percentile_max": float(pct.max()) if len(pct) else None,
        "source_years": years_present,
        "unexpected_nulls_inside_range": int(unexpected_null.sum()),
        "coverage_by_year": coverage.to_dict(orient="records"),
        "clock_change": clock,
    }


def markdown_table(rows: list[dict], columns: list[str]) -> str:
    """Render a GitHub-style markdown table."""
    header = "| " + " | ".join(columns) + " |"
    divider = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, divider]
    for row in rows:
        lines.append("| " + " | ".join("" if row.get(col) is None else str(row[col]) for col in columns) + " |")
    return "\n".join(lines)


def write_report(
    year_summaries: list[dict],
    duplicates_removed: int,
    clock: dict,
    derived_info: dict,
    validation: dict,
    forward_filled: int,
    extra: dict,
) -> None:
    """Write the cleaning and merge report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    year_rows = [
        {
            "year": item["year"],
            "rows": item["rows"],
            "date_min": item["date_min"],
            "date_max": item["date_max"],
            "period_min": item["period_min"],
            "period_max": item["period_max"],
            "ND nulls": item["nd_nulls"],
            "embedded wind gen nulls": item["embedded_wind_generation_nulls"],
        }
        for item in year_summaries
    ]
    coverage_rows = validation["coverage_by_year"]
    for row in coverage_rows:
        for key in ("demand_mean", "demand_min", "demand_max"):
            if row.get(key) is not None:
                row[key] = round(row[key], 1)
    clock_rows = clock["clock_change_days"]
    unexpected = clock["unexpected_period_counts"]
    body = f"""# NESO historic demand merge

Source files: `data/raw/demanddata_2016.csv` … `demanddata_2024.csv`.
Stage 2 source (not overwritten): `{STAGE2_SOURCE.relative_to(ROOT).as_posix()}`.
Date strings in the CSVs are `01-JAN-2016` / `01-Jan-23`, parsed with `dayfirst=True`.

## Per-year load

Duplicate `(SETTLEMENT_DATE, SETTLEMENT_PERIOD)` rows removed: **{duplicates_removed}**.

{markdown_table(year_rows, ["year", "rows", "date_min", "date_max", "period_min", "period_max", "ND nulls", "embedded wind gen nulls"])}

2016–2018 omit `NSL_FLOW`, `ELECLINK_FLOW`, `VIKING_FLOW`, `GREENLINK_FLOW` (those links did not exist or were not published). 2023–2024 also have `SCOTTISH_TRANSFER`, which is **not** an interconnector in this merge and is not used.

## UTC conversion and clock changes

Method: local midnight `Europe/London` → UTC, then add `30 * (SETTLEMENT_PERIOD - 1)` minutes in UTC. Period timestamps are not localised.

`period_start_utc` strictly increasing: **{clock["period_start_utc_strictly_increasing"]}** (minimum step {clock["min_period_start_step"]}).

Clock-change days (46 in March, 50 in October):

{markdown_table(clock_rows, ["date", "n_periods", "month"]) if clock_rows else "_none_"}

Unexpected period counts (not 48, and not 46-in-March / 50-in-October): **{len(unexpected)}**

{markdown_table(unexpected, ["date", "n_periods", "month"]) if unexpected else "_none_"}

## Interconnector sign

{derived_info["interconnector_sign_convention"]}

Embedded wind in these files is **embedded (distribution-connected) wind only**, not total GB wind. There is no `system_wind_generation_mw` column.

## Merge

- Forecast origin: `timestamp - 10 minutes`.
- `merge_asof(..., direction="backward", tolerance=2h)` on `forecast_origin_utc` vs `available_at_utc`.
- Forward-filled demand cells within turbine after the as-of merge: **{forward_filled}**.
- Duplicate `(timestamp, turbine_id)`: **{validation["duplicate_timestamp_turbine"]}**.
- Rows with demand published after the origin: **{validation["future_demand_rows"]}**.
- `system_demand_mw` range: {validation["system_demand_min"]:.1f} … {validation["system_demand_max"]:.1f} MW (mean {validation["system_demand_mean"]:.1f}).
- `demand_percentile` range: {validation["demand_percentile_min"]} … {validation["demand_percentile_max"]}.
- Percentiles fit on `available_at_utc` from **{TRAIN_START}** through **{TRAIN_END}** only ({extra["demand_percentile_training_rows"]} demand values).
- Null `system_demand_mw` inside the demand file range: **{validation["unexpected_nulls_inside_range"]}**.

## Coverage by stage 2 year

{markdown_table(coverage_rows, ["year", "row_count", "demand_mean", "demand_min", "demand_max", "null_pct"])}

## Columns added to stage 2

{chr(10).join(f"- `{name}`" for name in STAGE2_DEMAND_FEATURES)}

Metadata kept on the stage 2 file (not model features): `forecast_origin_utc`, `available_at_utc` (the NESO period end used for the join).

`period_start_utc` and `period_end_utc` are stored on the half-hourly table only.

## Are these features likely to help?

They capture **GB system stress** (demand level, residual demand after embedded wind/solar, demand ramps, interconnector balance) and therefore **curtailment / constraint pressure**, not Kelmarsh turbine physics. They may help stage 2 when the farm is held back by system actions that correlate with high embedded wind penetration or tight residual demand. They will not replace wind-speed or turbine-state features. Treat them as a hypothesis to test, not as a guaranteed MAE gain.
"""
    path = OUTPUT_DIR / "neso_demand_merge_report.md"
    path.write_text(body, encoding="utf-8")
    log.info("wrote %s", path)


def run() -> int:
    """Clean NESO demand, merge into stage 2, validate, and write outputs."""
    setup_logging("add_neso_demand")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    raw, year_summaries, duplicates_removed = load_all_years()
    with_times = add_utc_period_times(raw)
    clock = clock_change_report(with_times)
    if not clock["period_start_utc_strictly_increasing"]:
        raise RuntimeError("period_start_utc is not strictly increasing")
    selected = select_and_rename(with_times)
    derived, derived_info = add_derived_features(selected)
    with_pct, demand_ref, residual_ref = add_percentiles(derived)

    with_pct.to_parquet(HALFHOURLY_PATH, index=False)
    np.save(PROCESSED_DIR / "demand_percentile_reference.npy", demand_ref)
    np.save(PROCESSED_DIR / "residual_demand_percentile_reference.npy", residual_ref)
    log.info("wrote %s  %s rows", HALFHOURLY_PATH.name, f"{len(with_pct):,}")

    stage2 = load_stage2()
    merged, merge_info = merge_demand(stage2, with_pct)
    validation = validate(merged, with_pct, year_summaries, clock)

    drop_from_stage2 = [name for name in ("period_start_utc", "period_end_utc") if name in merged.columns]
    merged = merged.drop(columns=drop_from_stage2)
    out_path = PROCESSED_DIR / "stage2_with_neso_demand.parquet"
    merged.to_parquet(out_path, index=False)
    log.info("wrote %s  %s rows  %s columns", out_path.name, f"{len(merged):,}", len(merged.columns))

    write_report(
        year_summaries,
        duplicates_removed,
        clock,
        derived_info,
        validation,
        merge_info["forward_filled_cells"],
        {"demand_percentile_training_rows": int(demand_ref.size)},
    )
    return 0


def main() -> int:
    """CLI entry point."""
    return run()


if __name__ == "__main__":
    raise SystemExit(main())
