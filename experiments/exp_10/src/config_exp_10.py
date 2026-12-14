"""Canonical experiment config. Copied to config_<id>.py; this is the only intended diff."""

from __future__ import annotations

from dataclasses import dataclass, field

EXPERIMENT_ID = "exp_10"
PARENT = "exp_09"
SEED = 42
RANDOM_STATE = 42

SMOKE_TEST = False
SMOKE_MAX_TIMESTAMPS = 2016
CAP_RATIO_SWEEP = False
NESO_SWEEP = False
INHERIT_E01_WINNER = False
STATUS = "PENDING"

EXCLUDE_YEARS: tuple[int, ...] = ()
EXCLUDE_TRAIN: tuple[int, ...] = ()
EXCLUDE_TEST: tuple[int, ...] = (1, 3, 4, 5, 6)

RATED_KW = 2050.0
TECH_MAX_KW = 2150.0
RATED_WS = 12.5
RATIO_MAX = 1.25
MIN_DENOM_FRAC = 0.05
N_OOF_FOLDS = 5
HIGH_WIND_EVAL_MS = 11.0
LOW_POWER_FRAC = 0.10
APPLY_STAGE1_CAP = False

STAGE1_BACKEND = "catboost"
STAGE2_BACKEND = "catboost"
STAGE1_MONOTONE: dict[str, int] | None = None
STAGE1_SAMPLE_WEIGHT = False
STAGE1_REUSE_FROM: str | None = "exp_09"
STAGE1_PREPARED_HASH_WAIVER = True
STAGE2_TABLES_FROM_PARENT = True
STAGE2_VAL_FORECAST_FROM_PARENT = False
TUNING_SOURCE: str | None = "tune_s2"
TUNING_PARAMS_SHA256: str | None = "ed0f9b42f6359e25e95e7ea483d32a59662419e6ab65468d5a6bb4faf28f7c3b"
USE_STAGE1_CALIBRATOR = False
USE_OUTAGE_CLF = False
OUTAGE_MODE = "binary"
CLASSIFIER_OOF = True
PIN_THREADS = True
CLEANUP_PREPARED = True
THREAD_COUNT = 8
N_JOBS = 8
OUTAGE_THRESHOLD_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
NESO_PRESET = "none"
GATED_CORRECTION = False
STAGE2_EXTRA_FEATURES: list[str] = ["p_stopped_or_derated_next"]

STAGE1_WEIGHT_COL = "wind_speed"
STAGE1_WEIGHT_LOW_MS = 6.0
STAGE1_WEIGHT_HIGH_MS = 10.0
STAGE1_WEIGHT_IN_BAND = 2.0
STAGE1_WEIGHT_OUT_BAND = 1.0

CATBOOST_PARAMS_STAGE1 = {
    "loss_function": "RMSE",
    "iterations": 2000,
    "learning_rate": 0.03,
    "depth": 6,
    "l2_leaf_reg": 3.0,
    "random_seed": RANDOM_STATE,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_STAGE2 = {
    "loss_function": "RMSE",
    "iterations": 2000,
    "learning_rate": 0.05934850914813896,
    "depth": 4,
    "l2_leaf_reg": 1.218418650222176,
    "random_strength": 5.3994844097874335,
    "border_count": 254,
    "random_seed": RANDOM_STATE,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_RESIDUAL = {
    "loss_function": "RMSE",
    "iterations": 500,
    "learning_rate": 0.03,
    "depth": 4,
    "l2_leaf_reg": 5.0,
    "random_seed": RANDOM_STATE,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 50,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_OUTAGE_CLF = {
    "loss_function": "Logloss",
    "iterations": 2000,
    "learning_rate": 0.03,
    "depth": 5,
    "l2_leaf_reg": 3.0,
    "random_seed": RANDOM_STATE,
    "auto_class_weights": "Balanced",
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_MULTICLASS_CLF = {
    "loss_function": "MultiClass",
    "iterations": 2000,
    "learning_rate": 0.03,
    "depth": 5,
    "l2_leaf_reg": 3.0,
    "random_seed": RANDOM_STATE,
    "auto_class_weights": "Balanced",
    "classes_count": 3,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_ABNORMAL_STAGE2 = {
    "loss_function": "RMSE",
    "iterations": 1000,
    "learning_rate": 0.03,
    "depth": 5,
    "l2_leaf_reg": 5.0,
    "random_seed": RANDOM_STATE,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 50,
    "verbose": 100,
    "allow_writing_files": False,
}
LIGHTGBM_PARAMS = {
    "n_estimators": 120,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 50,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

RESIDUAL_WS_EDGES = [0.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.5, 15.0, 25.0]
RESIDUAL_WS_LABELS = ["0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"]
RESIDUAL_FEATURES = ["ws_bin", "wind_speed", "air_density", "season", "turbine_id"]

NESO_PRESET_NONE: list[str] = []
NESO_PRESET_SMALL: list[str] = [
    "residual_demand_mw",
    "embedded_wind_penetration",
    "demand_percentile",
]
NESO_PRESET_FULL: list[str] = [
    "system_demand_mw",
    "transmission_system_demand_mw",
    "england_wales_demand_mw",
    "embedded_wind_generation_mw",
    "embedded_wind_capacity_mw",
    "embedded_solar_generation_mw",
    "embedded_solar_capacity_mw",
    "residual_demand_mw",
    "embedded_wind_penetration",
    "embedded_wind_capacity_factor",
    "embedded_solar_capacity_factor",
    "non_bm_storage_mw",
    "pump_storage_pumping_mw",
    "net_interconnector_flow_mw",
    "demand_ramp_30m_mw",
    "demand_ramp_1h_mw",
    "demand_percentile",
    "residual_demand_percentile",
]
NESO_PRESETS = {
    "none": NESO_PRESET_NONE,
    "small": NESO_PRESET_SMALL,
    "full": NESO_PRESET_FULL,
}
NESO_FEATURES: list[str] = list(NESO_PRESET_NONE)

BLEND_THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
BLEND_MODES = ("soft", "hard", "gated_soft")

CAP_RATIO_PRESETS = {
    "A": {"apply_stage1_cap": False, "ratio_max": 1.00},
    "B": {"apply_stage1_cap": True, "ratio_max": 1.00},
    "C": {"apply_stage1_cap": False, "ratio_max": 1.25},
    "D": {"apply_stage1_cap": True, "ratio_max": 1.25},
}


@dataclass
class RuntimeSettings:
    apply_stage1_cap: bool = True
    ratio_max: float = RATIO_MAX
    run_name: str = "pipeline"
    neso_features: list[str] | None = None
    stage2_extra_features: list[str] = field(default_factory=list)
    use_stage1_calibrator: bool = False
    gated_correction: bool = False
    blend_mode: str = "soft"
    blend_threshold: float = 0.5
    stage1_sample_weight: bool = False
    classifier_oof: bool = True
    pin_threads: bool = True
    smoke_test: bool = False


SETTINGS = RuntimeSettings(
    apply_stage1_cap=APPLY_STAGE1_CAP,
    ratio_max=RATIO_MAX,
    run_name=EXPERIMENT_ID,
    neso_features=list(NESO_PRESETS[NESO_PRESET]),
    stage2_extra_features=list(STAGE2_EXTRA_FEATURES),
    use_stage1_calibrator=USE_STAGE1_CALIBRATOR,
    gated_correction=GATED_CORRECTION,
    stage1_sample_weight=STAGE1_SAMPLE_WEIGHT,
    classifier_oof=CLASSIFIER_OOF,
    pin_threads=PIN_THREADS,
    smoke_test=SMOKE_TEST,
)


def with_threads(params: dict) -> dict:
    out = dict(params)
    if SETTINGS.pin_threads:
        out["thread_count"] = THREAD_COUNT
    return out


def lightgbm_params() -> dict:
    out = dict(LIGHTGBM_PARAMS)
    if SETTINGS.pin_threads:
        out["n_jobs"] = N_JOBS
    return out


def active_neso_features() -> list[str]:
    if SETTINGS.neso_features is not None:
        return list(SETTINGS.neso_features)
    return list(NESO_PRESETS.get(NESO_PRESET, []))


def unique_keep_order(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def validate_neso_features(columns: list[str], context: str) -> None:
    configured = active_neso_features()
    missing = [name for name in configured if name not in columns]
    if not missing:
        return
    available = [name for name in columns if name in NESO_PRESET_FULL]
    raise RuntimeError(
        f"{context}: configured NESO feature(s) missing: {missing}. "
        f"Available NESO columns: {available}."
    )


def configure_run(*, apply_stage1_cap: bool, ratio_max: float, run_name: str) -> None:
    if ratio_max <= 0:
        raise ValueError(f"ratio_max must be positive, got {ratio_max}")
    SETTINGS.apply_stage1_cap = apply_stage1_cap
    SETTINGS.ratio_max = float(ratio_max)
    SETTINGS.run_name = run_name


def apply_preset(name: str) -> None:
    key = name.strip()
    if key in CAP_RATIO_PRESETS:
        spec = CAP_RATIO_PRESETS[key]
        configure_run(
            apply_stage1_cap=spec["apply_stage1_cap"],
            ratio_max=spec["ratio_max"],
            run_name=key,
        )
        return
    if key in NESO_PRESETS:
        SETTINGS.neso_features = list(NESO_PRESETS[key])
        SETTINGS.run_name = key
        return
    raise ValueError(f"Unknown preset {name!r}")


def stage1_upper() -> float | None:
    return TECH_MAX_KW if SETTINGS.apply_stage1_cap else None


def require_columns(columns: list[str], required: list[str], context: str) -> None:
    missing = [name for name in required if name not in columns]
    if missing:
        raise RuntimeError(
            f"{context} is missing required columns {missing}. "
            f"Present columns: {columns}"
        )
