"""Persistence reference. No model is fitted."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.mlflow_tracking as mlflow_tracking  # noqa: E402
from src.config import EXCLUDE_TEST, EXCLUDE_TRAIN, EXCLUDE_YEARS, EXPERIMENT_ID, PARENT, SEED, SETTINGS  # noqa: E402
from src.data_preprocessing import run as run_preprocessing  # noqa: E402
from src.features_engineering_s1 import run as run_features_stage1  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.mlflow_tracking import pipeline_run  # noqa: E402
from src.modelling_persistence import run as run_persistence  # noqa: E402
from src.paths import MLFLOW_DIR, REPO_ROOT  # noqa: E402
from src.utils import (  # noqa: E402
    archive_previous_run,
    cleanup_run,
    install_read_guard,
    library_versions,
    prepare_run_dirs,
    seed_everything,
    setup_run_log,
    write_files_read,
    write_train_config,
)

log = logging.getLogger("main")


def _use_local_mlflow() -> None:
    """Keep this run out of the shared ladder database. The copied module stays unchanged."""
    mlflow_tracking.TRACKING_DB = MLFLOW_DIR / "mlflow.db"
    mlflow_tracking.ARTIFACT_DIR = MLFLOW_DIR


def _git_line(args: list[str]) -> str:
    try:
        return subprocess.check_output(args, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return ""


def _template_record() -> dict:
    commit = _git_line(["git", "log", "-1", "--format=%H", "--", "experiments/_template"]) or "unknown"
    dirty = bool(_git_line(["git", "status", "--porcelain"]))
    return {"template_commit": commit, "working_tree_dirty": dirty}


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kelmarsh persistence reference exp_00")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--keep-prepared", action="store_true")
    parser.add_argument("--skip-preprocessing", action="store_true")
    parser.add_argument("--skip-features-stage1", action="store_true")
    return parser.parse_args(argv)


def main(argv: list | None = None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)
    archive_previous_run()
    prepare_run_dirs()
    readme = ROOT / "models" / "README.txt"
    if not readme.exists():
        readme.write_text("no model, persistence rule\n", encoding="utf-8")
    _use_local_mlflow()
    setup_logging("main")
    setup_run_log(EXPERIMENT_ID)
    install_read_guard()
    tracking_uri = "sqlite:///" + mlflow_tracking.TRACKING_DB.resolve().as_posix()
    print(f"MLflow tracking URI: {tracking_uri}", flush=True)
    log.info("MLflow tracking URI: %s", tracking_uri)
    log.info("experiment=%s parent=%s seed=%s", EXPERIMENT_ID, PARENT, args.seed)
    log.info("library versions: %s", library_versions())
    write_train_config(
        {
            "experiment_id": EXPERIMENT_ID,
            "parent": PARENT,
            "status": "REFERENCE",
            "naive_lag_minutes": 10,
            "exclude_years": list(EXCLUDE_YEARS),
            "exclude_train": list(EXCLUDE_TRAIN),
            "exclude_test": list(EXCLUDE_TEST),
            **_template_record(),
        }
    )
    with pipeline_run(
        {
            "experiment_id": EXPERIMENT_ID,
            "parent": PARENT if PARENT is not None else "none",
            "status": "REFERENCE",
            "naive_lag_minutes": 10,
            "run_name": SETTINGS.run_name,
        },
        run_name=EXPERIMENT_ID,
    ):
        if args.skip_preprocessing:
            log.info("STEP 2: Skipping preprocessing")
        else:
            log.info("STEP 2: Data preprocessing")
            code = run_preprocessing(rebuild=args.rebuild)
            if code:
                raise SystemExit(f"preprocessing exited {code}")
        if args.skip_features_stage1:
            log.info("STEP 3: Skipping feature engineering for stage 1")
        else:
            log.info("STEP 3: Feature engineering for stage 1")
            code = run_features_stage1(exclude_years=EXCLUDE_YEARS)
            if code:
                raise SystemExit(f"stage 1 features exited {code}")
        log.info("STEP 4: Persistence prediction and metrics")
        acceptance = run_persistence()
    write_files_read()
    cleanup_run(keep_prepared=args.keep_prepared)
    log.info("pipeline completed")
    if not acceptance["passed"]:
        raise SystemExit(acceptance["message"])


if __name__ == "__main__":
    main()
