"""Persisted inference flags for the production two-stage pipeline."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
INFERENCE_CONFIG_PATH = MODELS_DIR / "inference_config.json"

DEFAULT_INFERENCE_CONFIG = {
    "outage_prob_feature": False,
    "threshold": 0.5,
    "stage2_extra_features": [],
    "run_name": "pipeline",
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
    kept = {key: cfg[key] for key in DEFAULT_INFERENCE_CONFIG}
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INFERENCE_CONFIG_PATH.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return kept
