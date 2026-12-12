"""Local MLflow tracking for the two model stages and the evaluation metrics.

Every ladder step writes to ``experiments/mlflow/mlflow.db``. The MLflow experiment
name is ``kelmarsh_wind``. The run name is the ladder id.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from src.logging_setup import setup_logging

from src.paths import SHARED_MLFLOW_DIR
TRACKING_DB = SHARED_MLFLOW_DIR / "mlflow.db"
ARTIFACT_DIR = SHARED_MLFLOW_DIR
EXPERIMENT = "kelmarsh_wind"

MODEL_PARAM_KEYS = (
    "iterations",
    "n_estimators",
    "learning_rate",
    "depth",
    "l2_leaf_reg",
    "random_seed",
    "random_state",
    "grow_policy",
    "od_type",
    "od_wait",
    "loss_function",
    "num_leaves",
    "subsample",
    "colsample_bytree",
    "min_child_samples",
)

log = logging.getLogger("mlflow_tracking")


def configure() -> None:
    """Store runs in a local SQLite database and artifacts beside it."""
    setup_logging("mlflow_tracking")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    tracking_uri = "sqlite:///" + TRACKING_DB.resolve().as_posix()
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT)


@contextmanager
def pipeline_run(params: dict, run_name: str | None = None):
    """One parent run for a pipeline execution. Nested stage runs hang off it."""
    configure()
    name = run_name or str(params.get("run_name") or "pipeline")
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(_scalars(params))
        log.info("MLflow pipeline run %s (%s)", run.info.run_id, name)
        yield run


@contextmanager
def stage_run(name: str):
    """A stage run, nested when a pipeline run is already open."""
    configure()
    nested = mlflow.active_run() is not None
    with mlflow.start_run(run_name=name, nested=nested) as run:
        mlflow.set_tag("stage", name)
        log.info("MLflow %s run %s", name, run.info.run_id)
        yield run


def log_regressor(model, extra_params: dict, report_path: Path) -> None:
    """Parameters, the fitted model, and the JSON report for this stage."""
    raw = model.get_params() if hasattr(model, "get_params") else {}
    params = {key: raw[key] for key in MODEL_PARAM_KEYS if key in raw}
    params.update(_scalars(extra_params))
    mlflow.log_params(params)
    mlflow.log_artifact(str(report_path))
    module = type(model).__module__
    if module.startswith("catboost"):
        mlflow.catboost.log_model(model, name="model")
    elif "lightgbm" in module:
        mlflow.lightgbm.log_model(model, name="model")
    else:
        mlflow.sklearn.log_model(model, name="model")


def _safe_metric_name(name: str) -> str:
    cleaned = (
        str(name)
        .replace("<=", "le_")
        .replace(">=", "ge_")
        .replace("<", "lt_")
        .replace(">", "gt_")
        .replace("=", "eq_")
    )
    return "".join(ch if ch.isalnum() or ch in {"_", "-", ".", " ", "/"} else "_" for ch in cleaned)


def _flatten_metrics(obj, prefix: str = "") -> dict[str, float]:
    metrics: dict[str, float] = {}
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}_{key}" if prefix else str(key)
            metrics.update(_flatten_metrics(value, _safe_metric_name(name)))
    elif isinstance(obj, bool):
        metrics[prefix] = float(obj)
    elif isinstance(obj, (int, float)) and prefix:
        value = float(obj)
        if value == value and value not in (float("inf"), float("-inf")):
            metrics[prefix] = value
    return metrics


def log_evaluation(report: dict, artifact_path: Path) -> None:
    """Flat validation and test metrics on the active run, or on a new run."""
    metrics = _flatten_metrics(report)

    def _write() -> None:
        if metrics:
            mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(artifact_path))

    if mlflow.active_run() is None:
        with stage_run("evaluation"):
            _write()
    else:
        _write()


def _scalars(values: dict) -> dict:
    safe = {}
    for key, value in values.items():
        if isinstance(value, (list, tuple)):
            value = ",".join(str(item) for item in value) or "none"
        elif value is None:
            value = "none"
        safe[str(key)] = value
    return safe
