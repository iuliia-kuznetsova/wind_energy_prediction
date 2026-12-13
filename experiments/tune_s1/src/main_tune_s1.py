"""tune_s1. The pilot prepares stage-1 files and runs three trials. --continue runs the rest to 20."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EXCLUDE_TEST, EXCLUDE_TRAIN, EXCLUDE_YEARS, EXPERIMENT_ID, PARENT, SEED  # noqa: E402
from src.data_preprocessing import run as run_preprocessing  # noqa: E402
from src.data_splitting_s1 import run as run_split_stage1  # noqa: E402
from src.features_engineering_s1 import run as run_features_stage1  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.mlflow_tracking import TRACKING_DB, pipeline_run  # noqa: E402
from src.optuna_stage1 import ReproductionError, run_continuation, run_pilot  # noqa: E402
from src.utils import (  # noqa: E402
    install_read_guard,
    library_versions,
    prepare_run_dirs,
    seed_everything,
    setup_run_log,
    write_files_read,
    write_train_config,
)

log = logging.getLogger("main")


def _step(name: str, code: int) -> None:
    if code != 0:
        raise SystemExit(code)
    log.info("%s DONE", name)


def _start(continue_study: bool) -> dict:
    seed_everything(SEED)
    prepare_run_dirs()
    setup_logging("main")
    setup_run_log(EXPERIMENT_ID)
    install_read_guard()
    tracking_uri = "sqlite:///" + TRACKING_DB.resolve().as_posix()
    print(f"MLflow tracking URI: {tracking_uri}", flush=True)
    log.info("MLflow tracking URI: %s", tracking_uri)
    log.info("experiment=%s parent=%s seed=%s", EXPERIMENT_ID, PARENT, SEED)
    versions = library_versions()
    try:
        import optuna

        versions["optuna"] = optuna.__version__
    except ImportError:
        versions["optuna"] = "not installed"
    log.info("library versions: %s", versions)
    if not continue_study:
        write_train_config(
            {
                "experiment_id": EXPERIMENT_ID,
                "parent": PARENT,
                "tool": True,
                "pilot_trials": 3,
                "library_versions": versions,
            }
        )
    return versions


def main_pilot() -> None:
    _start(False)
    try:
        log.info("STEP 2: Data preprocessing")
        _step("STEP 2", run_preprocessing(rebuild=False))
        log.info("STEP 3: Feature engineering for stage 1")
        _step("STEP 3", run_features_stage1(exclude_years=EXCLUDE_YEARS))
        log.info("STEP 4: Splitting stage 1")
        _step(
            "STEP 4",
            run_split_stage1(
                exclude_years=EXCLUDE_YEARS,
                exclude_train=EXCLUDE_TRAIN,
                exclude_test=EXCLUDE_TEST,
            ),
        )
        with pipeline_run({"experiment_id": EXPERIMENT_ID, "parent": PARENT, "run_name": EXPERIMENT_ID, "tool": True}):
            log.info("STEP 5: Optuna stage-1 pilot, 3 trials, no pruning")
            run_pilot()
            log.info("STEP 5 DONE")
    except ReproductionError as exc:
        write_files_read()
        log.error("%s", exc)
        raise SystemExit(str(exc)) from exc
    write_files_read()
    log.info("pilot completed")


def main_continue() -> None:
    """Run the remaining trials to 20. Prepared files stay. 2024 is scored only after best_params.json."""
    _start(True)
    try:
        with pipeline_run(
            {"experiment_id": EXPERIMENT_ID, "parent": PARENT, "run_name": EXPERIMENT_ID, "tool": True, "target_trials": 20}
        ):
            log.info("STEP 5: Optuna stage-1 continuation to 20 trials, no pruning")
            run_continuation()
            log.info("STEP 5 DONE")
    except ReproductionError as exc:
        write_files_read()
        log.error("%s", exc)
        raise SystemExit(str(exc)) from exc
    write_files_read()
    log.info("study completed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--continue", dest="continue_study", action="store_true")
    args = parser.parse_args()
    if args.continue_study:
        main_continue()
    else:
        main_pilot()


if __name__ == "__main__":
    main()
