"""Stage-2 Optuna pilot. Trial 0 is exp_09's saved score. Two sampled fits, then stop."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import pickle
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import optuna
import polars as pl
from catboost import CatBoostRegressor, Pool
from optuna.distributions import FloatDistribution, IntDistribution
from optuna.trial import create_trial

from src.config import EXPERIMENT_ID, RANDOM_STATE, SETTINGS, TECH_MAX_KW
from src.evaluation import regression_metrics
from src.features_engineering_s2 import stage2_model_features
from src.modelling_s1 import categorical_features, model_matrix
from src.paths import PREP_DIR, REPO_ROOT, RESULTS_DIR
from src.utils import _allowed_stage1_reuse_read, _check_read, write_files_read

log = logging.getLogger("optuna_stage2")

STUDY_NAME = "tune_s2"
STUDY_NAME_R2 = "tune_s2_r2"
ITERATIONS = 4000
DEPTH_LOW = 3
DEPTH_HIGH = 6
TARGET_TRIALS = 10
CONTINUATION_LIMIT_S = 4 * 60 * 60
EARLY_STOP_NEW_TRIALS = 5
EARLY_STOP_KW = 0.05
TRIAL0_JAN_JUN = 39.3154
TRIAL0_JUL_DEC = 34.1876
CAP_NOTE = "Trials 1 and 2 ran with a 2000 iteration cap. Further trials use 4000."
REFERENCE_MAE = 36.7321
REFERENCE_ROWS = 314308
METRICS_SHA256 = "13ed4fdb8d1dc732117f94f3d0c57c89d444e364679017bc47f8918ad527e379"
IMPORT_NOTE = "imported from exp_09, not refit"
PILOT_TRIALS = 3
SEARCH_KEYS = ("depth", "learning_rate", "l2_leaf_reg", "random_strength")
PARENT_RESULTS = REPO_ROOT / "experiments" / "exp_09" / "results"
FORECAST_SOURCE = PARENT_RESULTS / "forecast_val.parquet"
FORECAST_TEST = PARENT_RESULTS / "forecast_test.parquet"
METRICS_SOURCE = PARENT_RESULTS / "metrics.json"
REPORT_SOURCE = PARENT_RESULTS / "prepared" / "model_report_stage2.json"


class ObjectiveMismatch(RuntimeError):
    """The saved forecast did not reproduce exp_09. No trial is fit."""


class _IterationCount:
    def __init__(self) -> None:
        self.built = 0

    def after_iteration(self, info) -> bool:
        self.built = int(info.iteration) + 1
        return True


class _TuneS2Sampler(optuna.samplers.TPESampler):
    """Joint TPE over the sampled trials. The imported trial is a score, not a draw."""

    def infer_relative_search_space(self, study, trial):
        finished = [
            item
            for item in study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
            if not item.user_attrs.get("imported_not_refit")
            and not item.user_attrs.get("outside_current_search")
        ]
        space: dict = {}
        for item in finished:
            if not space:
                space = dict(item.distributions)
                continue
            space = {
                name: distribution
                for name, distribution in space.items()
                if item.distributions.get(name) == distribution
            }
        return space

    def _get_internal_repr(self, trials, search_space, study):
        kept = [
            item
            for item in trials
            if not item.user_attrs.get("imported_not_refit") and not item.user_attrs.get("outside_current_search")
        ]
        return super()._get_internal_repr(kept, search_space, study)


def storage_url() -> str:
    path = RESULTS_DIR / "optuna_stage2.db"
    return "sqlite:///" + path.resolve().as_posix()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")


def _power_plan() -> str:
    output = subprocess.check_output(["powercfg", "/getactivescheme"], text=True)
    return " ".join(output.split())


def _ac_line() -> str:
    class _Status(ctypes.Structure):
        _fields_ = [
            ("ACLineStatus", ctypes.c_byte),
            ("BatteryFlag", ctypes.c_byte),
            ("BatteryLifePercent", ctypes.c_byte),
            ("SystemStatusFlag", ctypes.c_byte),
            ("BatteryLifeTime", ctypes.c_ulong),
            ("BatteryFullLifeTime", ctypes.c_ulong),
        ]

    status = _Status()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        raise ctypes.WinError()
    return {0: "offline", 1: "online", 255: "unknown"}.get(int(status.ACLineStatus), str(int(status.ACLineStatus)))


def _cpu_mhz() -> float | None:
    command = (
        "(Get-Counter '\\Processor Information(_Total)\\Processor Frequency')"
        ".CounterSamples[0].CookedValue"
    )
    output = subprocess.check_output(
        ["powershell", "-NoProfile", "-Command", command],
        text=True,
        timeout=60,
    )
    return float(output.strip())


class _PowerWatch:
    def __init__(self) -> None:
        self.samples: list[dict] = []
        self.error: str | None = None
        self.plan_start: str | None = None
        self.plan_end: str | None = None
        self.ac_start: str | None = None
        self.ac_end: str | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.plan_start = _power_plan()
        self.ac_start = _ac_line()
        self._sample()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> None:
        try:
            self.samples.append({"unix": time.time(), "mhz": _cpu_mhz()})
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.error = str(exc)

    def _loop(self) -> None:
        while not self._stop.wait(20):
            self._sample()

    def finish(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._sample()
        self.plan_end = _power_plan()
        self.ac_end = _ac_line()
        speeds = [row["mhz"] for row in self.samples if row.get("mhz") is not None]
        summary = {
            "power_plan_start": self.plan_start,
            "power_plan_end": self.plan_end,
            "ac_line_start": self.ac_start,
            "ac_line_end": self.ac_end,
            "cpu_mhz_samples": len(speeds),
            "cpu_mhz_min": None if not speeds else min(speeds),
            "cpu_mhz_median": None if not speeds else float(np.median(speeds)),
            "cpu_mhz_max": None if not speeds else max(speeds),
            "cpu_read_error": self.error,
        }
        return summary


def _keep_files_read(previous: str) -> None:
    import src.utils as utils

    prior = [line for line in previous.splitlines() if line.strip()]
    utils.FILES_READ = list(dict.fromkeys([*prior, *utils.FILES_READ]))
    write_files_read()


def _record_forecast(previous_reads: str) -> Path:
    if EXPERIMENT_ID != "tune_s2":
        raise RuntimeError(f"forecast copy is only for tune_s2, found {EXPERIMENT_ID}")
    if _allowed_stage1_reuse_read(FORECAST_TEST.resolve()):
        raise RuntimeError("forecast_test.parquet is allowed and must not be")
    if not _allowed_stage1_reuse_read(FORECAST_SOURCE.resolve()):
        raise RuntimeError(f"forecast_val.parquet is not allowed: {FORECAST_SOURCE}")
    _check_read(FORECAST_SOURCE)
    _check_read(METRICS_SOURCE)
    digest = _sha256(METRICS_SOURCE)
    if digest != METRICS_SHA256:
        raise RuntimeError(f"metrics.json SHA-256 is {digest}, expected {METRICS_SHA256}")
    destination = RESULTS_DIR / "forecast_val.parquet"
    shutil.copyfile(FORECAST_SOURCE, destination)
    source_sha = _sha256(FORECAST_SOURCE)
    copy_sha = _sha256(destination)
    if source_sha != copy_sha:
        raise RuntimeError("forecast_val copy SHA-256 does not match the source")
    manifest_path = RESULTS_DIR / "stage2_table_sha256.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["forecast_val"] = {
        "file": "forecast_val.parquet",
        "source": str(FORECAST_SOURCE),
        "copy": str(destination),
        "bytes": FORECAST_SOURCE.stat().st_size,
        "sha256": source_sha,
        "copy_sha256": copy_sha,
        "match": True,
    }
    _write_json(manifest_path, manifest)
    _keep_files_read(previous_reads)
    log.info("copied forecast_val.parquet sha256 %s", source_sha)
    return destination


def _london_months(frame: pl.DataFrame) -> pl.DataFrame:
    dtype = frame.schema["timestamp"]
    time_zone = getattr(dtype, "time_zone", None)
    if not time_zone:
        raise ObjectiveMismatch(f"forecast timestamp has no time zone: {dtype}")
    return frame.with_columns(
        pl.col("timestamp").dt.convert_time_zone("Europe/London").alias("local_time")
    )


def _pair_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    metrics = regression_metrics(actual, predicted)
    metrics["mae_unrounded"] = float(np.mean(np.abs(predicted - actual)))
    return metrics


def _score_frame(frame: pl.DataFrame, correction: np.ndarray) -> dict:
    if correction.shape[0] != frame.height:
        raise ObjectiveMismatch(
            f"correction length {correction.shape[0]} does not match forecast rows {frame.height}"
        )
    delivered = np.clip(
        frame.get_column("power_available").to_numpy() * correction,
        0.0,
        TECH_MAX_KW,
    )
    actual = frame.get_column("power_actual").to_numpy()
    mask = np.isfinite(actual) & np.isfinite(delivered)
    overall = _pair_metrics(actual[mask], delivered[mask])
    dated = _london_months(frame).with_columns(
        pl.Series("delivered", delivered),
        pl.Series("scored", mask),
    )
    years = sorted(int(value) for value in dated.filter(pl.col("scored")).get_column("local_time").dt.year().unique().to_list())
    if years != [2023]:
        raise ObjectiveMismatch(f"scored validation years are {years}")
    halves = {}
    for name, months in (("jan_jun", range(1, 7)), ("jul_dec", range(7, 13))):
        part = dated.filter(pl.col("scored") & pl.col("local_time").dt.month().is_in(list(months)))
        halves[name] = _pair_metrics(
            part.get_column("power_actual").to_numpy(),
            part.get_column("delivered").to_numpy(),
        )
    if halves["jan_jun"]["rows"] + halves["jul_dec"]["rows"] != overall["rows"]:
        raise ObjectiveMismatch(
            "half-year rows "
            f"{halves['jan_jun']['rows']} + {halves['jul_dec']['rows']} "
            f"do not add to {overall['rows']}"
        )
    return {"overall": overall, "halves": halves, "delivered": delivered}


def _verify_saved_forecast(path: Path) -> dict:
    frame = pl.read_parquet(
        path,
        columns=["timestamp", "turbine_id", "power_actual", "power_available", "availability_correction_pred", "power_pred"],
    ).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    correction = frame.get_column("availability_correction_pred").to_numpy()
    scored = _score_frame(frame, correction)
    stored = frame.get_column("power_pred").to_numpy()
    delta = np.nanmax(np.abs(scored["delivered"] - stored))
    overall = scored["overall"]
    log.info(
        "saved forecast MAE %.4f unrounded %.6f rows %s max_abs_vs_stored %.3e",
        overall["mae"],
        overall["mae_unrounded"],
        overall["rows"],
        float(delta),
    )
    if overall["rows"] != REFERENCE_ROWS or overall["mae"] != REFERENCE_MAE:
        raise ObjectiveMismatch(
            f"saved forecast MAE {overall['mae']} on {overall['rows']} rows, "
            f"expected {REFERENCE_MAE} on {REFERENCE_ROWS}"
        )
    scored["max_abs_vs_stored_power_pred"] = float(delta)
    return scored


def _features() -> list[str]:
    SETTINGS.stage2_extra_features = ["p_stopped_or_derated_next"]
    features = stage2_model_features()
    report = json.loads(REPORT_SOURCE.read_text(encoding="utf-8"))
    if features != report["model_features"]:
        raise RuntimeError("stage-2 feature list does not match exp_09 model_report_stage2.json")
    return features


def _build_pools(features: list[str]) -> dict:
    train = pl.read_parquet(PREP_DIR / "stage2_train.parquet").with_columns(pl.col("turbine_id").cast(pl.Utf8))
    validation = pl.read_parquet(PREP_DIR / "stage2_val.parquet").with_columns(pl.col("turbine_id").cast(pl.Utf8))
    labelled_train = train.filter(pl.col("availability_correction").is_not_null())
    labelled_val = validation.filter(pl.col("availability_correction").is_not_null())
    if labelled_train.height != 2155441:
        raise RuntimeError(f"labelled stage-2 train rows are {labelled_train.height}, expected 2155441")
    cats = categorical_features(features)
    train_pdf = model_matrix(labelled_train, features)
    valid_pdf = model_matrix(labelled_val, features)
    score_pdf = model_matrix(validation, features)
    train_pool = Pool(train_pdf, labelled_train.get_column("availability_correction").to_numpy(), cat_features=cats)
    valid_pool = Pool(valid_pdf, labelled_val.get_column("availability_correction").to_numpy(), cat_features=cats)
    log.info("quantizing stage-2 pools border_count=254")
    train_pool.quantize(border_count=254, random_seed=RANDOM_STATE)
    valid_pool.quantize(border_count=254, random_seed=RANDOM_STATE)
    log.info(
        "pools ready train %s val %s score %s",
        f"{labelled_train.height:,}",
        f"{labelled_val.height:,}",
        f"{validation.height:,}",
    )
    return {
        "features": features,
        "cats": cats,
        "train_pool": train_pool,
        "valid_pool": valid_pool,
        "score_pdf": score_pdf,
        "validation_keys": validation.select("timestamp", "turbine_id"),
    }


def _suggest(trial: optuna.Trial) -> dict:
    return {
        "loss_function": "RMSE",
        "iterations": ITERATIONS,
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.15, log=True),
        "depth": trial.suggest_int("depth", DEPTH_LOW, DEPTH_HIGH),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.1, 10.0, log=True),
        "border_count": 254,
        "random_seed": RANDOM_STATE,
        "grow_policy": "SymmetricTree",
        "od_type": "Iter",
        "od_wait": 100,
        "verbose": 100,
        "allow_writing_files": False,
        "thread_count": 8,
    }


def _save_model(trial: optuna.Trial, model, params: dict, scored: dict, fit_seconds: float, built: int, power: dict) -> Path:
    folder = RESULTS_DIR / "trial_models"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"trial_{trial.number:03d}.joblib"
    payload = {
        "model": model,
        "trial_number": trial.number,
        "requested_params": params,
        "best_iteration": model.get_best_iteration(),
        "tree_count": int(model.tree_count_),
        "iterations_built": built,
        "fit_seconds": fit_seconds,
        "validation_mae": scored["overall"]["mae"],
        "validation_rows": scored["overall"]["rows"],
    }
    joblib_path = path
    import joblib

    joblib.dump(payload, joblib_path)
    record = {key: value for key, value in payload.items() if key != "model"}
    record["model_bytes"] = joblib_path.stat().st_size
    record["halves"] = scored["halves"]
    record["power"] = power
    record["seconds_per_100_iterations"] = None if built == 0 else fit_seconds * 100.0 / built
    _write_json(folder / f"trial_{trial.number:03d}.json", record)
    return joblib_path


def _objective(trial: optuna.Trial, pools: dict, forecast: pl.DataFrame) -> float:
    import mlflow

    from src.mlflow_tracking import stage_run

    params = _suggest(trial)
    counter = _IterationCount()
    watch = _PowerWatch()
    log.info("trial %s params %s", trial.number, {key: params[key] for key in SEARCH_KEYS})
    model = CatBoostRegressor(**{key: value for key, value in params.items() if key != "cat_features"})
    watch.start()
    started = time.perf_counter()
    model.fit(
        pools["train_pool"],
        eval_set=pools["valid_pool"],
        use_best_model=True,
        callbacks=[counter],
    )
    fit_seconds = time.perf_counter() - started
    power = watch.finish()
    correction = np.asarray(model.predict(pools["score_pdf"]), dtype=float)
    joined = forecast.join(
        pools["validation_keys"].with_columns(pl.Series("correction", correction)),
        on=["timestamp", "turbine_id"],
        how="left",
    )
    if joined.height != forecast.height or joined.get_column("correction").null_count():
        raise RuntimeError("stage-2 validation rows do not match forecast_val.parquet")
    scored = _score_frame(joined, joined.get_column("correction").to_numpy())
    saved = _save_model(trial, model, params, scored, fit_seconds, counter.built, power)
    per_100 = None if counter.built == 0 else fit_seconds * 100.0 / counter.built
    trial.set_user_attr("fit_seconds", fit_seconds)
    trial.set_user_attr("iterations_built", counter.built)
    trial.set_user_attr("seconds_per_100_iterations", per_100)
    trial.set_user_attr("best_iteration", model.get_best_iteration())
    trial.set_user_attr("tree_count", int(model.tree_count_))
    trial.set_user_attr("model_bytes", saved.stat().st_size)
    trial.set_user_attr("validation_rows", scored["overall"]["rows"])
    trial.set_user_attr("jan_jun_mae", scored["halves"]["jan_jun"]["mae"])
    trial.set_user_attr("jul_dec_mae", scored["halves"]["jul_dec"]["mae"])
    trial.set_user_attr("model_path", str(saved))
    trial.set_user_attr("iterations_cap", int(params["iterations"]))
    trial.set_user_attr("iterations_cap_note", CAP_NOTE)
    trial.set_user_attr("od_wait", 100)
    trial.set_user_attr("use_best_model", True)
    if (
        params["depth"] == 4
        and params["learning_rate"] == 0.05934850914813896
        and params["l2_leaf_reg"] == 1.218418650222176
        and params["random_strength"] == 5.3994844097874335
    ):
        trial.set_user_attr("enqueued_from_trial", 2)
        trial.set_user_attr("note", "trial 2 parameters with iterations 4000")
    trial.set_user_attr("power", power)
    log.info(
        "trial %s val MAE %.4f fit %.1fs built %s per_100 %.2fs best %s trees %s bytes %s",
        trial.number,
        scored["overall"]["mae"],
        fit_seconds,
        counter.built,
        -1.0 if per_100 is None else per_100,
        model.get_best_iteration(),
        model.tree_count_,
        saved.stat().st_size,
    )
    try:
        with stage_run(f"trial_{trial.number}"):
            mlflow.log_params({key: params[key] for key in (*SEARCH_KEYS, "iterations", "od_wait", "border_count")})
            mlflow.log_metric("val_delivered_mae", scored["overall"]["mae"])
            mlflow.log_metric("fit_seconds", fit_seconds)
    except Exception as exc:
        log.warning("MLflow trial log failed: %s", exc)
        trial.set_user_attr("mlflow_error", str(exc))
    return float(scored["overall"]["mae"])


def _import_trial(study: optuna.Study, verified: dict) -> None:
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    if complete:
        return
    halves = verified["halves"]
    study.add_trial(
        create_trial(
            value=REFERENCE_MAE,
            params={},
            distributions={},
            user_attrs={
                "note": IMPORT_NOTE,
                "imported_not_refit": True,
                "metrics_sha256": METRICS_SHA256,
                "validation_rows": verified["overall"]["rows"],
                "mae_unrounded": verified["overall"]["mae_unrounded"],
                "jan_jun_mae": halves["jan_jun"]["mae"],
                "jan_jun_mae_unrounded": halves["jan_jun"]["mae_unrounded"],
                "jan_jun_rows": halves["jan_jun"]["rows"],
                "jul_dec_mae": halves["jul_dec"]["mae"],
                "jul_dec_mae_unrounded": halves["jul_dec"]["mae_unrounded"],
                "jul_dec_rows": halves["jul_dec"]["rows"],
                "max_abs_vs_stored_power_pred": verified["max_abs_vs_stored_power_pred"],
                "exp_09_stage2": {
                    "iterations": 2000,
                    "learning_rate": 0.03,
                    "depth": 6,
                    "l2_leaf_reg": 3.0,
                    "best_iteration": 1999,
                    "tree_count": 2000,
                },
            },
        )
    )
    log.info(
        "imported trial 0 MAE %.4f jan-jun %.4f jul-dec %.4f",
        REFERENCE_MAE,
        halves["jan_jun"]["mae"],
        halves["jul_dec"]["mae"],
    )


def _save_sampler(sampler: _TuneS2Sampler, complete: int) -> None:
    payload = {
        "complete_trials": complete,
        "random": sampler._random_sampler._rng.rng.get_state(),
        "tpe": sampler._rng.rng.get_state(),
    }
    (RESULTS_DIR / "sampler_rng.pkl").write_bytes(pickle.dumps(payload))


def _pilot_report(study: optuna.Study, verified: dict) -> dict:
    sampled = [trial for trial in study.trials if not trial.user_attrs.get("imported_not_refit")]
    fits = [float(trial.user_attrs["fit_seconds"]) for trial in sampled]
    mean_fit = float(np.mean(fits)) if fits else None
    report = {
        "study": STUDY_NAME,
        "complete_trials": len(study.trials),
        "imported_trial": {
            "number": 0,
            "value": REFERENCE_MAE,
            "note": IMPORT_NOTE,
            "metrics_sha256": METRICS_SHA256,
            "jan_jun_mae": verified["halves"]["jan_jun"]["mae"],
            "jul_dec_mae": verified["halves"]["jul_dec"]["mae"],
            "jan_jun_rows": verified["halves"]["jan_jun"]["rows"],
            "jul_dec_rows": verified["halves"]["jul_dec"]["rows"],
        },
        "sampled_trials": [
            {
                "number": trial.number,
                "params": trial.params,
                "validation_mae": trial.value,
                "fit_seconds": trial.user_attrs.get("fit_seconds"),
                "seconds_per_100_iterations": trial.user_attrs.get("seconds_per_100_iterations"),
                "iterations_built": trial.user_attrs.get("iterations_built"),
                "best_iteration": trial.user_attrs.get("best_iteration"),
                "tree_count": trial.user_attrs.get("tree_count"),
                "model_bytes": trial.user_attrs.get("model_bytes"),
                "power": trial.user_attrs.get("power"),
            }
            for trial in sampled
        ],
        "mean_fit_seconds": mean_fit,
        "projected_fit_seconds_for_10_trials": None if mean_fit is None else mean_fit * 9.0,
        "projection_note": (
            "Trial 0 is imported and adds no fit. The projection is 9 times the mean of the "
            "measured fits. exp_04 and exp_09 both ran to iteration 1999 of 2000, so a shorter "
            "fit at a higher learning rate is a higher learning rate, not a small parameter effect."
        ),
        "stopped_after_pilot": True,
    }
    _write_json(RESULTS_DIR / "pilot_report.json", report)
    return report


def run_pilot(previous_reads: str) -> int:
    try:
        return _run_pilot(previous_reads)
    finally:
        _keep_files_read(previous_reads)


def _run_pilot(previous_reads: str) -> int:
    destination = _record_forecast(previous_reads)
    verified = _verify_saved_forecast(destination)
    sampler = _TuneS2Sampler(seed=42, n_startup_trials=5)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        direction="minimize",
        sampler=sampler,
        storage=storage_url(),
        load_if_exists=True,
    )
    incomplete = [trial.number for trial in study.trials if trial.state != optuna.trial.TrialState.COMPLETE]
    if incomplete:
        raise RuntimeError(f"{STUDY_NAME} has trials that are not complete: {incomplete}")
    if len(study.trials) > PILOT_TRIALS:
        raise RuntimeError(f"{STUDY_NAME} already has {len(study.trials)} trials")
    _import_trial(study, verified)
    remaining = PILOT_TRIALS - len(study.trials)
    if remaining > 0:
        pools = _build_pools(_features())
        forecast = pl.read_parquet(
            destination,
            columns=["timestamp", "turbine_id", "power_actual", "power_available"],
        ).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        from src.mlflow_tracking import pipeline_run

        with pipeline_run({"run_name": STUDY_NAME, "parent": "exp_09"}, run_name=STUDY_NAME):
            study.optimize(
                lambda trial: _objective(trial, pools, forecast),
                n_trials=remaining,
                catch=(),
            )
        _save_sampler(sampler, len(study.trials))
    report = _pilot_report(study, verified)
    log.info("pilot complete %s", report["projected_fit_seconds_for_10_trials"])
    return 0


def _r2_storage_url() -> str:
    path = RESULTS_DIR / "optuna_stage2_r2.db"
    return "sqlite:///" + path.resolve().as_posix()


def _search_distributions(depth_low: int, depth_high: int) -> dict:
    return {
        "depth": IntDistribution(depth_low, depth_high),
        "learning_rate": FloatDistribution(0.05, 0.15, log=True),
        "l2_leaf_reg": FloatDistribution(1.0, 30.0, log=True),
        "random_strength": FloatDistribution(0.1, 10.0, log=True),
    }


def _pilot_model_record(number: int) -> dict:
    path = RESULTS_DIR / "trial_models" / f"trial_{number:03d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _import_pilot(study: optuna.Study, verified: dict) -> None:
    if study.trials:
        return
    halves = verified["halves"]
    study.add_trial(
        create_trial(
            value=REFERENCE_MAE,
            params={},
            distributions={},
            user_attrs={
                "note": IMPORT_NOTE,
                "imported_not_refit": True,
                "metrics_sha256": METRICS_SHA256,
                "validation_rows": verified["overall"]["rows"],
                "mae_unrounded": verified["overall"]["mae_unrounded"],
                "jan_jun_mae": halves["jan_jun"]["mae"],
                "jul_dec_mae": halves["jul_dec"]["mae"],
                "jan_jun_rows": halves["jan_jun"]["rows"],
                "jul_dec_rows": halves["jul_dec"]["rows"],
                "iterations_cap_note": CAP_NOTE,
                "exp_09_stage2": {
                    "iterations": 2000,
                    "learning_rate": 0.03,
                    "depth": 6,
                    "l2_leaf_reg": 3.0,
                    "best_iteration": 1999,
                    "tree_count": 2000,
                },
            },
        )
    )
    current = _search_distributions(DEPTH_LOW, DEPTH_HIGH)
    previous = _search_distributions(4, 7)
    for number in (1, 2):
        record = _pilot_model_record(number)
        params = {
            key: record["requested_params"][key]
            for key in ("depth", "learning_rate", "l2_leaf_reg", "random_strength")
        }
        outside = int(params["depth"]) < DEPTH_LOW or int(params["depth"]) > DEPTH_HIGH
        distributions = previous if outside else current
        model_path = RESULTS_DIR / "trial_models" / f"trial_{number:03d}.joblib"
        study.add_trial(
            create_trial(
                value=float(record["validation_mae"]),
                params=params,
                distributions=distributions,
                user_attrs={
                    "imported_from_pilot": True,
                    "iterations_cap": 2000,
                    "iterations_cap_note": CAP_NOTE,
                    "best_iteration": record["best_iteration"],
                    "tree_count": record["tree_count"],
                    "fit_seconds": record["fit_seconds"],
                    "model_path": str(model_path),
                    "model_bytes": record["model_bytes"],
                    "jan_jun_mae": record["halves"]["jan_jun"]["mae"],
                    "jul_dec_mae": record["halves"]["jul_dec"]["mae"],
                    "outside_current_search": outside,
                    "original_depth_range": "4-7",
                },
            )
        )
    log.info("imported pilot trials 0, 1 and 2 into %s", STUDY_NAME_R2)


def _enqueue_cap_trial(study: optuna.Study) -> None:
    if any(trial.user_attrs.get("enqueued_from_trial") == 2 for trial in study.trials):
        return
    if any(trial.state == optuna.trial.TrialState.WAITING for trial in study.trials):
        return
    record = _pilot_model_record(2)
    params = record["requested_params"]
    study.enqueue_trial(
        {
            "depth": int(params["depth"]),
            "learning_rate": float(params["learning_rate"]),
            "l2_leaf_reg": float(params["l2_leaf_reg"]),
            "random_strength": float(params["random_strength"]),
        }
    )
    log.info(
        "enqueued trial 2 parameters depth %s learning_rate %.6g with iterations %s",
        params["depth"],
        params["learning_rate"],
        ITERATIONS,
    )


def _clock_path() -> Path:
    return RESULTS_DIR / "continuation_clock.json"


def _load_clock() -> dict:
    path = _clock_path()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    payload = {"started_unix": time.time(), "limit_seconds": CONTINUATION_LIMIT_S}
    _write_json(path, payload)
    return payload


def _fail_stale_running(study: optuna.Study) -> None:
    for trial in study.trials:
        if trial.state != optuna.trial.TrialState.RUNNING:
            continue
        model = RESULTS_DIR / "trial_models" / f"trial_{trial.number:03d}.joblib"
        if model.exists():
            raise RuntimeError(f"trial {trial.number} is still running and already has {model.name}")
        study._storage.set_trial_state_values(trial._trial_id, state=optuna.trial.TrialState.FAIL)
        log.info("marked crashed trial %s failed; its model file was not written", trial.number)


def _new_complete(study: optuna.Study) -> list:
    return [
        trial
        for trial in study.trials
        if trial.number >= PILOT_TRIALS and trial.state == optuna.trial.TrialState.COMPLETE
    ]


def _save_sampler_r2(sampler: _TuneS2Sampler, complete: int) -> None:
    payload = {
        "complete_trials": complete,
        "random": sampler._random_sampler._rng.rng.get_state(),
        "tpe": sampler._rng.rng.get_state(),
    }
    (RESULTS_DIR / "sampler_rng_r2.pkl").write_bytes(pickle.dumps(payload))


def _restore_sampler_r2() -> _TuneS2Sampler:
    path = RESULTS_DIR / "sampler_rng_r2.pkl"
    sampler = _TuneS2Sampler(seed=42, n_startup_trials=5)
    if not path.exists():
        return sampler
    payload = pickle.loads(path.read_bytes())
    sampler._rng.rng.set_state(payload["tpe"])
    sampler._random_sampler._rng.rng.set_state(payload["random"])
    return sampler


def _run_budget(study: optuna.Study, sampler: _TuneS2Sampler, pools: dict, forecast: pl.DataFrame) -> str:
    clock = _load_clock()
    deadline = float(clock["started_unix"]) + float(clock["limit_seconds"])
    best_before = min(trial.value for trial in study.trials if trial.number < PILOT_TRIALS)
    checked = bool(clock.get("early_stop_checked"))
    reason = clock.get("ended_reason")
    if reason:
        return reason
    from src.mlflow_tracking import pipeline_run

    with pipeline_run({"run_name": STUDY_NAME_R2, "parent": "exp_09", "iterations": ITERATIONS}, run_name=STUDY_NAME_R2):
        while len([trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]) < TARGET_TRIALS:
            if time.time() >= deadline:
                reason = "4-hour limit"
                break
            study.optimize(lambda trial: _objective(trial, pools, forecast), n_trials=1, catch=())
            _save_sampler_r2(sampler, len(study.trials))
            finished = _new_complete(study)
            if len(finished) >= EARLY_STOP_NEW_TRIALS and not checked:
                checked = True
                clock["early_stop_checked"] = True
                best_now = min(trial.value for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE)
                improvement = round(float(best_before) - float(best_now), 4)
                clock["early_stop_improvement_kw"] = improvement
                _write_json(_clock_path(), clock)
                if improvement < EARLY_STOP_KW:
                    reason = "0.05 kW early stop"
                    break
        else:
            reason = "10 trials"
    clock["ended_reason"] = reason
    clock["best_before_new_trials"] = best_before
    _write_json(_clock_path(), clock)
    log.info("study ended by %s", reason)
    return reason


def _write_best_params(study: optuna.Study) -> dict:
    completed = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    winner = min(completed, key=lambda trial: trial.value)
    payload = {
        "trial": winner.number,
        "validation_delivered_mae": winner.value,
        "validation_rows": winner.user_attrs.get("validation_rows", REFERENCE_ROWS),
        "params": winner.params,
        "iterations_cap": winner.user_attrs.get("iterations_cap"),
        "iterations_cap_note": CAP_NOTE,
        "best_iteration": winner.user_attrs.get("best_iteration"),
        "fit_seconds": winner.user_attrs.get("fit_seconds"),
        "model_path": winner.user_attrs.get("model_path"),
        "selected_by": "validation delivered MAE only",
        "test_used_for_selection": False,
    }
    if winner.number == 0:
        payload["params"] = winner.user_attrs.get("exp_09_stage2", {})
        payload["model_path"] = None
    elif winner.user_attrs.get("model_path") is None and winner.number < PILOT_TRIALS:
        payload["model_path"] = str(RESULTS_DIR / "trial_models" / f"trial_{winner.number:03d}.joblib")
    _write_json(RESULTS_DIR / "best_params.json", payload)
    log.info("best_params trial %s validation MAE %s", winner.number, winner.value)
    return payload


def _half_year(study: optuna.Study, winner_number: int) -> dict:
    winner = next(trial for trial in study.trials if trial.number == winner_number)
    report = {
        "trial0_jan_jun": TRIAL0_JAN_JUN,
        "trial0_jul_dec": TRIAL0_JUL_DEC,
        "best_trial": winner_number,
        "best_jan_jun": winner.user_attrs.get("jan_jun_mae"),
        "best_jul_dec": winner.user_attrs.get("jul_dec_mae"),
    }
    jan = report["best_jan_jun"]
    jul = report["best_jul_dec"]
    report["beats_trial0_both_halves"] = (
        jan is not None and jul is not None and float(jan) < TRIAL0_JAN_JUN and float(jul) < TRIAL0_JUL_DEC
    )
    report["robust"] = bool(report["beats_trial0_both_halves"])
    if not report["robust"]:
        report["robust_note"] = "not robust"
    _write_json(RESULTS_DIR / "half_year.json", report)
    return report


def _score_test(study: optuna.Study, features: list[str]) -> list[dict]:
    best_path = RESULTS_DIR / "best_params.json"
    if not best_path.exists():
        raise RuntimeError("best_params.json is missing; test scoring was not started")
    parent_prepared = REPO_ROOT / "experiments" / "exp_09" / "results" / "prepared"
    cache = REPO_ROOT / "experiments" / "exp_09" / "results" / "stage1_cache"
    stage2 = pl.read_parquet(PREP_DIR / "stage2_test.parquet").with_columns(pl.col("turbine_id").cast(pl.Utf8))
    available = (
        pl.read_parquet(cache / "power_available.parquet", columns=["timestamp", "turbine", "power_available"])
        .with_columns(pl.col("turbine").cast(pl.Utf8).alias("turbine_id"))
        .select("timestamp", "turbine_id", "power_available")
    )
    actual = (
        pl.read_parquet(parent_prepared / "features.parquet", columns=["timestamp", "turbine", "power_actual"])
        .with_columns(pl.col("turbine").cast(pl.Utf8).alias("turbine_id"))
        .select("timestamp", "turbine_id", "power_actual")
    )
    truth = (
        stage2.select("timestamp", "turbine_id")
        .join(available, on=["timestamp", "turbine_id"], how="left")
        .join(actual, on=["timestamp", "turbine_id"], how="left")
    )
    if truth.height != stage2.height:
        raise RuntimeError(f"test join has {truth.height} rows, stage2_test has {stage2.height}")
    score_pdf = model_matrix(stage2, features)
    ranked = sorted(
        [
            trial
            for trial in study.trials
            if trial.state == optuna.trial.TrialState.COMPLETE and trial.number > 0
        ],
        key=lambda trial: trial.value,
    )[:5]
    rows = []
    for trial in ranked:
        model_path = RESULTS_DIR / "trial_models" / f"trial_{trial.number:03d}.joblib"
        if not model_path.exists():
            rows.append({"trial": trial.number, "validation_mae": trial.value, "test_mae": None, "note": "no model file"})
            continue
        if model_path.parent.resolve() != (RESULTS_DIR / "trial_models").resolve():
            raise RuntimeError(f"refusing a model outside trial_models: {model_path}")
        import src.utils as utils

        utils.FILES_READ.append(str(model_path.resolve()))
        payload = utils._ORIG_JOBLIB_LOAD(model_path)
        correction = np.clip(np.asarray(payload["model"].predict(score_pdf), dtype=float), 0.0, SETTINGS.ratio_max)
        delivered = np.clip(truth.get_column("power_available").to_numpy() * correction, 0.0, TECH_MAX_KW)
        mask = np.isfinite(truth.get_column("power_actual").to_numpy()) & np.isfinite(delivered)
        metrics = _pair_metrics(truth.get_column("power_actual").to_numpy()[mask], delivered[mask])
        rows.append(
            {
                "trial": trial.number,
                "validation_mae": trial.value,
                "test_mae": metrics["mae"],
                "test_rows": metrics["rows"],
                "refit": False,
            }
        )
    _write_json(RESULTS_DIR / "top5_test.json", {"scores": rows, "selection_unchanged": True})
    log.info("top5 test scores %s", rows)
    return rows


def run_continuation(previous_reads: str) -> int:
    try:
        return _run_continuation(previous_reads)
    finally:
        _keep_files_read(previous_reads)


def _run_continuation(previous_reads: str) -> int:
    destination = _record_forecast(previous_reads)
    verified = _verify_saved_forecast(destination)
    sampler = _restore_sampler_r2()
    study = optuna.create_study(
        study_name=STUDY_NAME_R2,
        direction="minimize",
        sampler=sampler,
        storage=_r2_storage_url(),
        load_if_exists=True,
    )
    _fail_stale_running(study)
    _import_pilot(study, verified)
    _enqueue_cap_trial(study)
    reason = _load_clock().get("ended_reason")
    if reason is None:
        pools = _build_pools(_features())
        forecast = pl.read_parquet(
            destination,
            columns=["timestamp", "turbine_id", "power_actual", "power_available"],
        ).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        reason = _run_budget(study, sampler, pools, forecast)
    else:
        log.info("continuation already ended by %s", reason)
    best = _write_best_params(study)
    halves = _half_year(study, int(best["trial"]))
    features = _features()
    test_rows = _score_test(study, features)
    summary = {
        "study": STUDY_NAME_R2,
        "fresh_study": True,
        "fresh_study_reason": (
            "Trial 1 depth 7 is outside the new depth range 3 to 6. "
            "Optuna drops a parameter from the joint search when completed trials used a different distribution."
        ),
        "pilot_database_kept": "experiments/tune_s2/results/optuna_stage2.db",
        "ended_by": reason,
        "iterations_cap": ITERATIONS,
        "iterations_cap_note": CAP_NOTE,
        "best_trial": best["trial"],
        "best_validation_mae": best["validation_delivered_mae"],
        "half_year": halves,
        "top5_test": test_rows,
    }
    _write_json(RESULTS_DIR / "continuation_report.json", summary)
    log.info("continuation report %s", summary["ended_by"])
    return 0
