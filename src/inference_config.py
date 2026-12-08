"""Persisted inference flags for calibration, outage probability, and gated correction."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
INFERENCE_CONFIG_PATH = MODELS_DIR / "inference_config.json"

DEFAULT_INFERENCE_CONFIG = {
    "stage1_calibrator": False,
    "outage_prob_feature": False,
    "gated_correction": False,
    "blend": "soft",
    "threshold": 0.5,
    "neso_preset": "none",
    "neso_features": [],
    "stage2_extra_features": [],
    "run_name": "pipeline",
    "stage1_sample_weight": False,
    "derate_prob_feature": False,
    "derate_threshold": 0.5,
    "multiclass_outage_feature": False,
}


def load_inference_config() -> dict:
    if not INFERENCE_CONFIG_PATH.exists():
        return dict(DEFAULT_INFERENCE_CONFIG)
    data = json.loads(INFERENCE_CONFIG_PATH.read_text(encoding="utf-8"))
    cfg = dict(DEFAULT_INFERENCE_CONFIG)
    cfg.update(data)
    return cfg


def save_inference_config(updates: dict | None = None, **kwargs) -> dict:
    cfg = load_inference_config()
    if updates:
        cfg.update(updates)
    if kwargs:
        cfg.update(kwargs)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INFERENCE_CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg
