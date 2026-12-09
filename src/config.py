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

RESIDUAL_WS_EDGES = [0.0, 4.0, 6.0, 8.0, 10.0, 11.0, 12.5, 15.0, 25.0]
RESIDUAL_WS_LABELS = ["0-4", "4-6", "6-8", "8-10", "10-11", "11-12.5", "12.5-15", "15-25"]


@dataclass
class RuntimeSettings:
    """Mutable flags for the production two-stage pipeline."""

    apply_stage1_cap: bool = True
    ratio_max: float = RATIO_MAX
    run_name: str = "pipeline"
    stage2_extra_features: list[str] = field(default_factory=list)


SETTINGS = RuntimeSettings()


def unique_keep_order(names: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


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
