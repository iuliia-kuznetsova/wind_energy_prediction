"""Shared physical constants and per-run experiment settings.

There is no per-turbine capacity lookup in this repository. All six Senvion MM92
turbines use the same nameplate.
"""

from __future__ import annotations

from dataclasses import dataclass, field

RATED_KW = 2050.0
TECH_MAX_KW = 2150.0
RATED_WS = 12.5
RATIO_MAX = 1.25
MIN_DENOM_FRAC = 0.05
RANDOM_STATE = 42
N_OOF_FOLDS = 5
HIGH_WIND_EVAL_MS = 11.0
LOW_POWER_FRAC = 0.10

CATBOOST_PARAMS_STAGE1 = {
    "loss_function": "RMSE",
    "iterations": 2000,
    "learning_rate": 0.03,
    "depth": 5,
    "l2_leaf_reg": 3.0,
    "random_seed": RANDOM_STATE,
    "grow_policy": "SymmetricTree",
    "od_type": "Iter",
    "od_wait": 100,
    "verbose": 100,
    "allow_writing_files": False,
}
CATBOOST_PARAMS_STAGE2 = {
    "loss_function": "Quantile:alpha=0.5",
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

RESIDUAL_WS_EDGES = [0.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.5, 15.0, 25.0]
RESIDUAL_WS_LABELS = ["0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"]
RESIDUAL_FEATURES = ["ws_bin", "wind_speed", "air_density", "season", "turbine_id"]
STAGE1_WEIGHT_COL = "wind_speed"
STAGE1_WEIGHT_LOW_MS = 6.0
STAGE1_WEIGHT_HIGH_MS = 10.0
STAGE1_WEIGHT_IN_BAND = 2.0
STAGE1_WEIGHT_OUT_BAND = 1.0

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
# Default: no NESO in the stage 2 model. The four-step runner enables FULL for
# Parts 1–3 so residual/outage work is not mixed with the NESO ablation.
NESO_FEATURES: list[str] = list(NESO_PRESET_NONE)


@dataclass
class RuntimeSettings:
    """Mutable flags for cap/ratio experiments and the four-step improvements."""

    apply_stage1_cap: bool = True
    ratio_max: float = RATIO_MAX
    run_name: str = "pipeline"
    neso_features: list[str] | None = None
    stage2_extra_features: list[str] = field(default_factory=list)
    use_stage1_calibrator: bool = True
    gated_correction: bool = False
    blend_mode: str = "soft"
    blend_threshold: float = 0.5
    stage1_sample_weight: bool = False


SETTINGS = RuntimeSettings()


def active_neso_features() -> list[str]:
    if SETTINGS.neso_features is not None:
        return list(SETTINGS.neso_features)
    return list(NESO_FEATURES)


def unique_keep_order(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


def validate_neso_features(columns: list[str], context: str) -> None:
    """Fail if a configured NESO feature is missing from the table. Never drop silently."""
    configured = active_neso_features()
    missing = [name for name in configured if name not in columns]
    if not missing:
        return
    available = [name for name in columns if name in NESO_PRESET_FULL]
    raise RuntimeError(
        f"{context}: configured NESO feature(s) missing from the stage 2 table: {missing}. "
        f"Available NESO columns: {available}. "
        f"Configured NESO_FEATURES: {configured}."
    )


def configure_run(*, apply_stage1_cap: bool, ratio_max: float, run_name: str) -> None:
    if ratio_max <= 0:
        raise ValueError(f"ratio_max must be positive, got {ratio_max}")
    SETTINGS.apply_stage1_cap = apply_stage1_cap
    SETTINGS.ratio_max = float(ratio_max)
    SETTINGS.run_name = run_name


def stage1_upper() -> float | None:
    """Upper clip for stage 1 predictions, or None when the cap is off."""
    return TECH_MAX_KW if SETTINGS.apply_stage1_cap else None


def require_columns(columns: list[str], required: list[str], context: str) -> None:
    missing = [name for name in required if name not in columns]
    if missing:
        raise RuntimeError(
            f"{context} is missing required columns {missing}. "
            f"Present columns: {columns}"
        )
