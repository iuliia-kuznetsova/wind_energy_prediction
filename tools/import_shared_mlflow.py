"""Copy per-experiment MLflow runs into the shared ladder store.

The shared store is experiments/mlflow/mlflow.db. Its MLflow experiment is
kelmarsh_wind. Run names stay exp_01, stage1, and so on. A source run that
already has tag kelmarsh.source_run_id in the shared store is skipped.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import mlflow
from mlflow.entities import Metric, Param, Run
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).resolve().parents[1]
SHARED_DIR = ROOT / "experiments" / "mlflow"
EXPERIMENT_NAME = "kelmarsh_wind"
SOURCE_TAG = "kelmarsh.source_run_id"
BATCH = 200


def _uri(database: Path) -> str:
    return "sqlite:///" + database.resolve().as_posix()


def _source_db(experiment_id: str) -> Path:
    return ROOT / "experiments" / experiment_id / "mlflow_artifacts" / "mlflow.db"


def _chunks(items: list, size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _history(client: MlflowClient, run_id: str, run: Run) -> list[Metric]:
    metrics: list[Metric] = []
    for key in run.data.metrics:
        metrics.extend(client.get_metric_history(run_id, key))
    return metrics


def _copy_artifacts(src: MlflowClient, dst: MlflowClient, old_id: str, new_id: str) -> None:
    scratch = Path(tempfile.mkdtemp(prefix="mlflow-import-"))
    try:
        def walk(path: str | None) -> None:
            for item in src.list_artifacts(old_id, path):
                if item.is_dir:
                    walk(item.path)
                    continue
                local = Path(src.download_artifacts(old_id, item.path, str(scratch)))
                parent = Path(item.path).parent.as_posix()
                artifact_path = None if parent in {".", ""} else parent
                dst.log_artifact(new_id, str(local), artifact_path)

        walk(None)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _already_imported(dst: MlflowClient, experiment_id: str, source_run_id: str) -> bool:
    found = dst.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.`{SOURCE_TAG}` = '{source_run_id}'",
        max_results=1,
    )
    return bool(found)


def import_experiment(experiment_id: str) -> None:
    database = _source_db(experiment_id)
    if not database.exists():
        raise SystemExit(f"no source database at {database}")
    src = MlflowClient(_uri(database))
    source_exp = src.get_experiment_by_name(EXPERIMENT_NAME)
    if source_exp is None:
        raise SystemExit(f"{database} has no experiment named {EXPERIMENT_NAME}")

    SHARED_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(_uri(SHARED_DIR / "mlflow.db"))
    dst = MlflowClient()
    dest_exp = dst.get_experiment_by_name(EXPERIMENT_NAME)
    if dest_exp is None:
        dest_id = dst.create_experiment(EXPERIMENT_NAME, artifact_location=SHARED_DIR.as_uri())
    else:
        dest_id = dest_exp.experiment_id

    runs = src.search_runs(
        experiment_ids=[source_exp.experiment_id],
        max_results=1000,
        order_by=["attributes.start_time ASC"],
    )
    pending = list(runs)
    copied: dict[str, str] = {}
    while pending:
        progress = False
        still: list[Run] = []
        for run in pending:
            old_id = run.info.run_id
            parent_old = run.data.tags.get("mlflow.parentRunId")
            if parent_old and parent_old not in copied:
                still.append(run)
                continue
            progress = True
            if _already_imported(dst, dest_id, old_id):
                existing = dst.search_runs(
                    experiment_ids=[dest_id],
                    filter_string=f"tags.`{SOURCE_TAG}` = '{old_id}'",
                    max_results=1,
                )
                copied[old_id] = existing[0].info.run_id
                print(f"skip {experiment_id} {run.info.run_name} {old_id}")
                continue
            tags = {
                key: value
                for key, value in run.data.tags.items()
                if key != "mlflow.parentRunId"
            }
            tags[SOURCE_TAG] = old_id
            if parent_old:
                tags["mlflow.parentRunId"] = copied[parent_old]
            created = dst.create_run(
                dest_id,
                start_time=run.info.start_time,
                tags=tags,
                run_name=run.info.run_name,
            )
            new_id = created.info.run_id
            copied[old_id] = new_id
            params = [Param(key, value) for key, value in run.data.params.items()]
            metrics = _history(src, old_id, run)
            for group in _chunks(params, BATCH):
                dst.log_batch(new_id, metrics=[], params=group, tags=[])
            for group in _chunks(metrics, BATCH):
                dst.log_batch(new_id, metrics=group, params=[], tags=[])
            _copy_artifacts(src, dst, old_id, new_id)
            dst.set_terminated(new_id, status=run.info.status, end_time=run.info.end_time)
            print(f"copied {experiment_id} {run.info.run_name} {old_id} -> {new_id} ({run.info.status})")
        if not progress:
            missing = ", ".join(run.info.run_id for run in still)
            raise SystemExit(f"parent run missing for: {missing}")
        pending = still


def main() -> None:
    parser = argparse.ArgumentParser(description="Import ladder runs into the shared MLflow store")
    parser.add_argument("experiment_ids", nargs="+")
    args = parser.parse_args()
    for experiment_id in args.experiment_ids:
        import_experiment(experiment_id)


if __name__ == "__main__":
    main()
