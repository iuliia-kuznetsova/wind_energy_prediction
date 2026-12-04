"""Local MLflow tracking for the two model stages and the evaluation metrics.

Runs are stored in ``mlflow.db``. Model files and reports are stored in ``mlflow_artifacts``.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow

from src.logging_setup import setup_logging

ROOT = Path(__file__).resolve().parents[1]
TRACKING_DB = ROOT / "mlflow.db"
ARTIFACT_DIR = ROOT / "mlflow_artifacts"
EXPERIMENT = "kelmarsh_wind"

MODEL_PARAM_KEYS = (
    "n_estimators",
    "learning_rate",
    "num_leaves",
    "subsample",
    "colsample_bytree",
    "min_child_samples",
    "random_state",
)

log = logging.getLogger("mlflow_tracking")


def configure() -> None:
    """Store runs in a local SQLite database and artifacts beside it."""
    setup_logging("mlflow_tracking")
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{TRACKING_DB.resolve().as_posix()}")
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(EXPERIMENT) is None:
        client.create_experiment(EXPERIMENT, artifact_location=ARTIFACT_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT)


@contextmanager
def pipeline_run(params: dict):
    """One parent run for a pipeline execution. Nested stage runs hang off it."""
    configure()
    with mlflow.start_run(run_name="pipeline") as run:
        mlflow.log_params(_scalars(params))
        log.info("MLflow pipeline run %s", run.info.run_id)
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
    """Parameters, the fitted LightGBM model, and the JSON report for this stage."""
    params = {key: model.get_params()[key] for key in MODEL_PARAM_KEYS}
    params.update(_scalars(extra_params))
    mlflow.log_params(params)
    mlflow.log_artifact(str(report_path))
    mlflow.lightgbm.log_model(model, name="model")


def log_evaluation(report: dict, artifact_path: Path) -> None:
    """Flat validation and test metrics on the active run, or on a new run."""
    metrics = {}
    for split, groups in report.items():
        for group, values in groups.items():
            if not values:
                continue
            for key, value in values.items():
                metrics[f"{split}_{group}_{key}"] = float(value)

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
