"""Experiment-local paths. Raw SCADA/NESO stay at the repo (or KELMARSH_RAW_DIR)."""

from __future__ import annotations

import os
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
EXP_ROOT = SRC_DIR.parent
REPO_ROOT = EXP_ROOT.parent.parent

RAW_DIR = Path(os.environ.get("KELMARSH_RAW_DIR", str(REPO_ROOT / "data" / "raw"))).resolve()
PREP_DIR = EXP_ROOT / "results" / "prepared"
MODELS_DIR = EXP_ROOT / "models"
RESULTS_DIR = EXP_ROOT / "results"
LOGS_DIR = EXP_ROOT / "logs"
MLFLOW_DIR = EXP_ROOT / "mlflow_artifacts"
# One store for the whole ladder. The UI experiment name stays kelmarsh_wind;
# each ladder step is a run name (exp_01, exp_02, ...).
SHARED_MLFLOW_DIR = REPO_ROOT / "experiments" / "mlflow"
ROOT = EXP_ROOT


def display_path(path: Path) -> str:
    """Path relative to the experiment, then the repo, otherwise absolute."""
    resolved = Path(path).resolve()
    for base in (EXP_ROOT, REPO_ROOT, RAW_DIR):
        try:
            return str(resolved.relative_to(base)).replace("\\", "/")
        except ValueError:
            continue
    return str(resolved).replace("\\", "/")
