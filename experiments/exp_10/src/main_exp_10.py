"""Experiment orchestrator. Copied to main_<id>.py; behaviour is driven by config."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    CAP_RATIO_PRESETS,
    CAP_RATIO_SWEEP,
    EXPERIMENT_ID,
    EXCLUDE_TEST,
    EXCLUDE_TRAIN,
    EXCLUDE_YEARS,
    INHERIT_E01_WINNER,
    NESO_PRESET,
    NESO_SWEEP,
    OUTAGE_MODE,
    PARENT,
    SEED,
    SETTINGS,
    USE_OUTAGE_CLF,
    USE_STAGE1_CALIBRATOR,
    apply_preset,
    configure_run,
)
from src.paths import LOGS_DIR, MLFLOW_DIR, MODELS_DIR, PREP_DIR, REPO_ROOT, RESULTS_DIR  # noqa: E402
from src.data_preprocessing import run as run_preprocessing  # noqa: E402
from src.data_splitting_s1 import run as run_split_stage1  # noqa: E402
from src.data_splitting_s2 import run as run_split_stage2  # noqa: E402
from src.evaluation import run as run_evaluating  # noqa: E402
from src.features_engineering_s1 import run as run_features_stage1  # noqa: E402
from src.features_engineering_s2 import run as run_features_stage2  # noqa: E402
from src.logging_setup import setup_logging  # noqa: E402
from src.mlflow_tracking import TRACKING_DB, pipeline_run  # noqa: E402
from src.modelling_s1 import CollapseError, publish_power_available  # noqa: E402
from src.modelling_s1 import run as run_model_stage1  # noqa: E402
from src.modelling_s2 import run as run_model_stage2  # noqa: E402
from src.prediction import run as run_prediction  # noqa: E402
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


def parse_args(argv: list | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Kelmarsh experiment {EXPERIMENT_ID}")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--preset", default=None, help="Cap/ratio A–D or NESO none/small/full")
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="~2-week window with stopped and derated rows")
    parser.add_argument(
        "--legacy-match",
        action="store_true",
        help="In-sample classifier probabilities, threads unset (template check a)",
    )
    parser.add_argument("--skip-preprocessing", action="store_true")
    parser.add_argument("--skip-features-stage1", action="store_true")
    parser.add_argument("--skip-split-stage1", action="store_true")
    parser.add_argument("--skip-model-stage1", action="store_true")
    parser.add_argument("--skip-features-stage2", action="store_true")
    parser.add_argument("--skip-split-stage2", action="store_true")
    parser.add_argument("--skip-outage-classifier", action="store_true")
    parser.add_argument("--skip-model-stage2", action="store_true")
    parser.add_argument("--skip-prediction", action="store_true")
    parser.add_argument("--skip-evaluating", action="store_true")
    parser.add_argument("--keep-prepared", action="store_true", help="Keep results/prepared after a successful run")
    parser.add_argument("--cleanup-only", action="store_true", help="Delete prepared data after decision.json exists")
    return parser.parse_args() if argv is None else parser.parse_args(argv)


def _step(name: str, code: int) -> None:
    if code != 0:
        raise SystemExit(code)
    log.info("%s DONE", name)


def _e01_winner_path() -> Path:
    return REPO_ROOT / "experiments" / "e01" / "results" / "winning_preset.json"


def apply_e01_winner() -> dict:
    """Set cap/ratio from e01's expanded-validation winner. Do not choose the preset by hand."""
    path = _e01_winner_path()
    if not path.exists():
        raise RuntimeError(
            f"{EXPERIMENT_ID} inherits e01's winning A–D preset, but {path} is missing. "
            "Run e01 to completion first; the winner is lowest val delivered MAE."
        )
    payload = json.loads(path.read_text(encoding="utf-8"))
    winner = payload.get("winner")
    if winner not in CAP_RATIO_PRESETS:
        raise RuntimeError(f"Invalid e01 winner {winner!r} in {path}")
    apply_preset(winner)
    log.info(
        "applied e01 winner preset=%s apply_stage1_cap=%s ratio_max=%s (rule: %s)",
        winner,
        SETTINGS.apply_stage1_cap,
        SETTINGS.ratio_max,
        payload.get("rule"),
    )
    return payload


def record_cap_ratio_winner() -> dict:
    """Pick the A–D preset with the lowest expanded-validation delivered MAE."""
    scores = []
    for preset in ("A", "B", "C", "D"):
        metrics_path = RESULTS_DIR / preset / "metrics.json"
        if not metrics_path.exists():
            raise RuntimeError(f"Missing {metrics_path}; cannot select the e01 winner")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        mae = float(metrics["val"]["delivered_power"]["mae"])
        spec = CAP_RATIO_PRESETS[preset]
        scores.append(
            {
                "preset": preset,
                "val_delivered_mae": mae,
                "test_delivered_mae": float(metrics["test"]["delivered_power"]["mae"]),
                "apply_stage1_cap": spec["apply_stage1_cap"],
                "ratio_max": spec["ratio_max"],
            }
        )
    winner_row = min(scores, key=lambda row: (row["val_delivered_mae"], row["preset"]))
    payload = {
        "rule": "lowest expanded-validation delivered MAE among A–D; test is reporting only",
        "winner": winner_row["preset"],
        "scores": scores,
        "apply_stage1_cap": winner_row["apply_stage1_cap"],
        "ratio_max": winner_row["ratio_max"],
    }
    dest = RESULTS_DIR / "winning_preset.json"
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    log.info("e01 winning preset=%s val MAE=%.4f  wrote %s", winner_row["preset"], winner_row["val_delivered_mae"], dest)
    return payload


def _snapshot_preset(preset: str) -> None:
    dest = RESULTS_DIR / preset
    dest.mkdir(parents=True, exist_ok=True)
    for name in (
        "metrics.json",
        "evaluation.json",
        "train_config.json",
        "files_read.txt",
        "smoke_window.json",
    ):
        src = RESULTS_DIR / name
        if src.exists():
            shutil.copy2(src, dest / name)
    for path in RESULTS_DIR.glob("*.parquet"):
        shutil.copy2(path, dest / path.name)
    for path in RESULTS_DIR.glob("*.png"):
        shutil.copy2(path, dest / path.name)
    log.info("copied preset outputs to %s", dest)


def _run_classifiers() -> None:
    if not USE_OUTAGE_CLF:
        log.info("STEP 8: Skipping classifier (USE_OUTAGE_CLF=False)")
        return
    if OUTAGE_MODE == "multiclass":
        from src.multiclass_outage_classifier import run as run_multiclass

        log.info("STEP 8: Multiclass outage classifier")
        _step("STEP 8", run_multiclass())
        return
    from src.outage_classifier import run as run_outage_clf

    log.info("STEP 8: Stop/derate classifier (p_stopped_or_derated_next)")
    _step("STEP 8", run_outage_clf())
    if OUTAGE_MODE == "derate_extra":
        from src.derate_classifier import run as run_derate

        log.info("STEP 8b: Derate classifier (p_derated_next)")
        _step("STEP 8b", run_derate())


def _copy_waiver_prepared() -> None:
    """Copy the parent's stage-1 prepared files when this run has not built them."""
    from src.config import PARENT, STAGE1_PREPARED_HASH_WAIVER
    from src.utils import _check_read

    if not (STAGE1_PREPARED_HASH_WAIVER and PARENT):
        return
    parent_prepared = REPO_ROOT / "experiments" / PARENT / "results" / "prepared"
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("stage1_train.parquet", "stage1_val.parquet", "features.parquet"):
        dest = PREP_DIR / name
        if dest.exists():
            continue
        source = parent_prepared / name
        _check_read(source)
        shutil.copyfile(source, dest)
        log.info("copied %s from %s for the stage-1 prepared-hash waiver", name, PARENT)


def run_model_chain(args: argparse.Namespace, *, skip_stage1_fit: bool) -> None:
    from src.config import STAGE1_REUSE_FROM

    if STAGE1_REUSE_FROM and not skip_stage1_fit and not args.skip_model_stage1:
        from src.stage1_cache import reuse_stage1

        log.info("STEP 5: Reusing stage 1 from %s", STAGE1_REUSE_FROM)
        reuse_stage1(STAGE1_REUSE_FROM)
        log.info("STEP 5 DONE")
    elif skip_stage1_fit or args.skip_model_stage1:
        log.info("STEP 5: Reapplying the current prediction cap")
        publish_power_available()
        log.info("STEP 5 DONE")
    else:
        log.info("STEP 5: Modelling on stage 1")
        _step("STEP 5", run_model_stage1())

    if USE_STAGE1_CALIBRATOR:
        from src.residual_calibrator import run as run_calibrator

        log.info("STEP 5b: Stage 1 residual calibrator")
        _step("STEP 5b", run_calibrator())

    if args.skip_features_stage2:
        log.info("STEP 6: Skipping feature engineering for stage 2")
    else:
        if NESO_PRESET != "none" or SETTINGS.neso_features:
            from src.neso_demand import coverage_2016_2017

            coverage = coverage_2016_2017()
            log.info("NESO 2016–2017 coverage: %s", coverage.get("missing_years_2016_2017"))
        log.info("STEP 6: Feature engineering for stage 2")
        _step("STEP 6", run_features_stage2())

    from src.config import STAGE2_TABLES_FROM_PARENT

    if args.skip_split_stage2 or STAGE2_TABLES_FROM_PARENT:
        log.info("STEP 7: Skipping stage 2 split")
    else:
        log.info("STEP 7: Splitting stage 2")
        _step(
            "STEP 7",
            run_split_stage2(
                exclude_years=EXCLUDE_YEARS,
                exclude_train=EXCLUDE_TRAIN,
                exclude_test=EXCLUDE_TEST,
            ),
        )

    if args.skip_outage_classifier:
        log.info("STEP 8: Skipping classifier")
    else:
        _run_classifiers()

    if args.skip_model_stage2:
        log.info("STEP 9: Skipping stage 2 modelling")
    else:
        log.info("STEP 9: Modelling on stage 2")
        _step("STEP 9", run_model_stage2())

    if args.skip_prediction:
        log.info("STEP 10: Skipping prediction")
    else:
        log.info("STEP 10: Prediction")
        _step("STEP 10", run_prediction())

    if args.skip_evaluating:
        log.info("STEP 11: Skipping evaluating")
    else:
        log.info("STEP 11: Evaluating")
        _step("STEP 11", run_evaluating())


def _presets(args: argparse.Namespace) -> list[str | None]:
    if args.preset:
        return [args.preset]
    if CAP_RATIO_SWEEP:
        return ["A", "B", "C", "D"]
    if NESO_SWEEP:
        return ["none", "small", "full"]
    return [None]


def run_full_pipeline(args: argparse.Namespace) -> None:
    log.info("STEP 1: Setting up directories")
    prepare_run_dirs()
    _copy_waiver_prepared()
    log.info("STEP 1 DONE")
    if NESO_SWEEP or NESO_PRESET != "none":
        from src.neso_demand import coverage_2016_2017

        coverage = coverage_2016_2017()
        log.info(
            "NESO 2016–2017 coverage missing=%s files=%s",
            coverage.get("missing_years_2016_2017"),
            [item.get("file") for item in coverage.get("files", [])],
        )

    if args.skip_preprocessing:
        log.info("STEP 2: Skipping preprocessing")
    else:
        log.info("STEP 2: Data preprocessing")
        _step("STEP 2", run_preprocessing(rebuild=args.rebuild))

    if args.skip_features_stage1:
        log.info("STEP 3: Skipping feature engineering for stage 1")
    else:
        log.info("STEP 3: Feature engineering for stage 1")
        _step("STEP 3", run_features_stage1(exclude_years=EXCLUDE_YEARS))

    if args.skip_split_stage1:
        log.info("STEP 4: Skipping stage 1 split")
    else:
        log.info("STEP 4: Splitting stage 1")
        _step(
            "STEP 4",
            run_split_stage1(
                exclude_years=EXCLUDE_YEARS,
                exclude_train=EXCLUDE_TRAIN,
                exclude_test=EXCLUDE_TEST,
            ),
        )

    presets = _presets(args)
    for index, preset in enumerate(presets):
        skip_stage1_fit = index > 0 and CAP_RATIO_SWEEP
        run_name = preset or SETTINGS.run_name or EXPERIMENT_ID
        if preset:
            apply_preset(preset)
            SETTINGS.run_name = f"{EXPERIMENT_ID}_{preset}"
        else:
            SETTINGS.run_name = EXPERIMENT_ID
        extra = {
            "experiment_id": EXPERIMENT_ID,
            "parent": PARENT,
            "preset": preset,
            "legacy_match": args.legacy_match,
            "smoke_test": SETTINGS.smoke_test,
            "exclude_years": list(EXCLUDE_YEARS),
            "exclude_train": list(EXCLUDE_TRAIN),
            "exclude_test": list(EXCLUDE_TEST),
        }
        from src import config as experiment_config

        if hasattr(experiment_config, "TUNING_SOURCE"):
            extra["tuning_source"] = experiment_config.TUNING_SOURCE
        if hasattr(experiment_config, "TUNING_PARAMS_SHA256"):
            extra["tuning_params_sha256"] = experiment_config.TUNING_PARAMS_SHA256
        write_train_config(extra)
        with pipeline_run(
            {
                "experiment_id": EXPERIMENT_ID,
                "parent": PARENT,
                "preset": preset,
                "apply_stage1_cap": SETTINGS.apply_stage1_cap,
                "ratio_max": SETTINGS.ratio_max,
                "run_name": SETTINGS.run_name,
                "classifier_oof": SETTINGS.classifier_oof,
                "pin_threads": SETTINGS.pin_threads,
            },
            run_name=SETTINGS.run_name,
        ):
            run_model_chain(args, skip_stage1_fit=skip_stage1_fit)
        if preset:
            _snapshot_preset(preset)
        log.info("finished %s", run_name)
    if CAP_RATIO_SWEEP and not args.preset:
        record_cap_ratio_winner()


def _write_collapsed_decision(exc: CollapseError) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment": EXPERIMENT_ID,
        "parent": PARENT,
        "status": "REJECTED_COLLAPSED",
        "reason": str(exc),
    }
    (RESULTS_DIR / "decision.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main(argv: list | None = None) -> None:
    args = parse_args(argv)
    if args.preset and not CAP_RATIO_SWEEP:
        raise SystemExit("--preset is only valid when CAP_RATIO_SWEEP is True")
    if args.cleanup_only:
        cleanup_run(keep_prepared=args.keep_prepared)
        return
    seed_everything(args.seed)
    SETTINGS.smoke_test = bool(args.smoke)
    if args.legacy_match:
        SETTINGS.classifier_oof = False
        SETTINGS.pin_threads = False
        log_name = f"{EXPERIMENT_ID}_legacy"
    else:
        log_name = EXPERIMENT_ID
    archive_previous_run()
    prepare_run_dirs()
    setup_logging("main")
    setup_run_log(log_name)
    install_read_guard()
    if INHERIT_E01_WINNER:
        apply_e01_winner()
    tracking_uri = "sqlite:///" + TRACKING_DB.resolve().as_posix()
    print(f"MLflow tracking URI: {tracking_uri}", flush=True)
    log.info("MLflow tracking URI: %s", tracking_uri)
    log.info("experiment=%s parent=%s seed=%s", EXPERIMENT_ID, PARENT, args.seed)
    log.info("library versions: %s", library_versions())
    log.info(
        "classifier_oof=%s pin_threads=%s smoke=%s legacy_match=%s",
        SETTINGS.classifier_oof,
        SETTINGS.pin_threads,
        SETTINGS.smoke_test,
        args.legacy_match,
    )
    try:
        run_full_pipeline(args)
    except CollapseError as exc:
        _write_collapsed_decision(exc)
        write_files_read()
        cleanup_run(collapsed=True, keep_prepared=args.keep_prepared)
        raise SystemExit(str(exc)) from exc
    write_files_read()
    cleanup_run(keep_prepared=args.keep_prepared)
    log.info("pipeline completed")


if __name__ == "__main__":
    main()
