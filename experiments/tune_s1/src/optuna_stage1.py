"""Stage-1 Optuna study. Trial 0 is exp_04. Trial 1 is that fit with depth 5. No pruning."""

from __future__ import annotations

import hashlib
import json
import logging
import pickle
import time
from pathlib import Path

import joblib
import optuna
import polars as pl

from src.config import CATBOOST_PARAMS_STAGE1, PARENT
from src.evaluation import regression_metrics
from src.features_engineering_s1 import STAGE1_MODEL_FEATURES
from src.mlflow_tracking import stage_run
from src.modelling_s1 import TARGET, fit_regressor, predict_values
from src.paths import PREP_DIR, REPO_ROOT, RESULTS_DIR

log = logging.getLogger("optuna_stage1")

REFERENCE_MAE = 41.4703
MAE_TOLERANCE = 0.01
STUDY_NAME = "tune_s1"
PILOT_TRIALS = 3
TARGET_TRIALS = 20
STAGE1_GAIN_BAR_KW = 0.10
PARENT_KEYS = ("depth", "learning_rate", "l2_leaf_reg")


class ReproductionError(RuntimeError):
    """Trial 0 did not reproduce exp_04. Remaining trials must not run."""


def storage_url() -> str:
    path = RESULTS_DIR / "optuna_stage1.db"
    return "sqlite:///" + path.resolve().as_posix()


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (ValueError, TypeError):
            return str(value)
    return str(value)


def _parent_params() -> dict:
    return {key: value for key, value in CATBOOST_PARAMS_STAGE1.items()}


def _suggest_shared(trial: optuna.Trial) -> dict:
    return {
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.10, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0, log=True),
    }


def _params_for(trial: optuna.Trial) -> dict:
    params = _parent_params()
    shared = _suggest_shared(trial)
    if trial.number == 0:
        expected = {"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0}
        if shared != expected:
            raise ReproductionError(f"trial 0 was not enqueued as exp_04: {shared}")
        return params
    if trial.number == 1:
        expected = {"depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 3.0}
        if shared != expected:
            raise ReproductionError(f"trial 1 was not enqueued as exp_04 with depth 5: {shared}")
        params["depth"] = 5
        return params
    params.update(shared)
    params["random_strength"] = trial.suggest_float("random_strength", 0.1, 10.0, log=True)
    params["border_count"] = trial.suggest_categorical("border_count", [128, 254])
    return params


def _validation_frame() -> pl.DataFrame:
    path = PREP_DIR / "stage1_val.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    frame = pl.read_parquet(path)
    if frame.height != 218426:
        raise RuntimeError(f"stage1_val has {frame.height} rows; exp_04 stage1_power used 218426")
    return frame


def _training_frame() -> pl.DataFrame:
    path = PREP_DIR / "stage1_train.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return pl.read_parquet(path)


def _score(model, validation: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    predicted = predict_values(model, validation, STAGE1_MODEL_FEATURES, upper=None)
    frame = validation.select("timestamp", "turbine_id", TARGET).with_columns(
        pl.Series("power_pred", predicted)
    )
    metrics = regression_metrics(frame.get_column(TARGET).to_numpy(), frame.get_column("power_pred").to_numpy())
    return metrics, frame


def _max_abs_diff(scored: pl.DataFrame) -> float:
    from src.utils import _check_read

    reference = REPO_ROOT / "experiments" / PARENT / "results" / "stage1_val_predictions.parquet"
    _check_read(reference)
    parent = pl.read_parquet(reference).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    child = scored.with_columns(pl.col("turbine_id").cast(pl.Utf8))
    joined = parent.select("timestamp", "turbine_id", pl.col("power_pred").alias("parent")).join(
        child.select("timestamp", "turbine_id", pl.col("power_pred").alias("child")),
        on=["timestamp", "turbine_id"],
        how="left",
    )
    missing = int(joined.get_column("child").null_count())
    if joined.height != parent.height or missing:
        raise ReproductionError(
            f"trial 0 joined {joined.height} of {parent.height} exp_04 rows, missing {missing}"
        )
    delta = (joined.get_column("parent") - joined.get_column("child")).abs()
    return float(delta.max()) if delta.len() else 0.0


def _save_trial(trial: optuna.Trial, model, params: dict, metrics: dict) -> Path:
    folder = RESULTS_DIR / "trial_models"
    folder.mkdir(parents=True, exist_ok=True)
    effective = _jsonable(model.get_all_params())
    payload = {
        "model": model,
        "trial_number": trial.number,
        "requested_params": _jsonable(params),
        "effective_params": effective,
        "best_iteration": model.get_best_iteration(),
        "tree_count": int(model.tree_count_),
        "validation_mae": metrics["mae"],
        "validation_rows": metrics["rows"],
        "features": list(STAGE1_MODEL_FEATURES),
        "fit_seconds": getattr(model, "_kelmarsh_fit_seconds", None),
    }
    path = folder / f"trial_{trial.number:03d}.joblib"
    joblib.dump(payload, path)
    record = {key: value for key, value in payload.items() if key != "model"}
    (folder / f"trial_{trial.number:03d}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return path


def _objective(trial: optuna.Trial) -> float:
    import mlflow

    started = time.perf_counter()
    params = _params_for(trial)
    log.info("trial %s requested params %s", trial.number, {key: params[key] for key in ("depth", "learning_rate", "l2_leaf_reg", "random_strength", "border_count") if key in params})
    train = _training_frame()
    validation = _validation_frame()
    model = fit_regressor(
        train,
        STAGE1_MODEL_FEATURES,
        TARGET,
        monotone=None,
        eval_frame=validation,
        params=params,
    )
    metrics, scored = _score(model, validation)
    saved = _save_trial(trial, model, params, metrics)
    fit_seconds = float(getattr(model, "_kelmarsh_fit_seconds", 0.0))
    trial_seconds = time.perf_counter() - started
    trial.set_user_attr("fit_seconds", fit_seconds)
    trial.set_user_attr("trial_seconds", trial_seconds)
    trial.set_user_attr("validation_rows", metrics["rows"])
    trial.set_user_attr("model_path", str(saved))
    log.info(
        "trial %s val MAE %.4f rows %s fit %.1fs saved %s",
        trial.number,
        metrics["mae"],
        metrics["rows"],
        fit_seconds,
        saved.name,
    )
    with stage_run(f"trial_{trial.number}"):
        mlflow.log_params({key: value for key, value in params.items() if key != "verbose"})
        mlflow.log_metric("val_stage1_mae", metrics["mae"])
        mlflow.log_metric("fit_seconds", fit_seconds)
    if trial.number == 0:
        diff = _max_abs_diff(scored)
        trial.set_user_attr("max_abs_diff_vs_exp_04", diff)
        report = {
            "trial": 0,
            "validation_mae": metrics["mae"],
            "reference_mae": REFERENCE_MAE,
            "mae_difference": round(metrics["mae"] - REFERENCE_MAE, 4),
            "max_abs_diff_vs_exp_04": diff,
            "validation_rows": metrics["rows"],
            "fit_seconds": round(fit_seconds, 1),
        }
        (RESULTS_DIR / "trial_0_reproduction.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("trial 0 reproduction %s", report)
        if abs(metrics["mae"] - REFERENCE_MAE) > MAE_TOLERANCE or diff != 0.0:
            raise ReproductionError(
                f"trial 0 did not reproduce exp_04. MAE {metrics['mae']} reference {REFERENCE_MAE} "
                f"max abs diff {diff}. Remaining trials were not started."
            )
    return float(metrics["mae"])


def _new_study() -> optuna.Study:
    return optuna.create_study(
        study_name=STUDY_NAME,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=10),
        storage=storage_url(),
        load_if_exists=True,
    )


def run_pilot() -> optuna.Study:
    """Run exactly three trials. Stop before trial 1 if trial 0 does not reproduce exp_04."""
    optuna.logging.set_verbosity(optuna.logging.INFO)
    study = _new_study()
    if study.trials:
        raise RuntimeError(
            f"{STUDY_NAME} already has {len(study.trials)} trials. Refusing to add more in the pilot."
        )
    study.enqueue_trial({"depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 3.0})
    study.enqueue_trial({"depth": 5, "learning_rate": 0.03, "l2_leaf_reg": 3.0})
    study.optimize(_objective, n_trials=1, catch=())
    study.optimize(_objective, n_trials=PILOT_TRIALS - 1, catch=())
    _write_pilot_report(study)
    return study


def _write_pilot_report(study: optuna.Study) -> None:
    rows = []
    for trial in study.trials:
        if not trial.state.is_finished():
            continue
        rows.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "fit_seconds": trial.user_attrs.get("fit_seconds"),
                "trial_seconds": trial.user_attrs.get("trial_seconds"),
                "validation_rows": trial.user_attrs.get("validation_rows"),
                "max_abs_diff_vs_exp_04": trial.user_attrs.get("max_abs_diff_vs_exp_04"),
            }
        )
    folder = RESULTS_DIR / "trial_models"
    files = sorted(path for path in folder.glob("*") if path.is_file()) if folder.exists() else []
    sizes = {path.name: path.stat().st_size for path in files}
    durations = [float(row["trial_seconds"]) for row in rows if row["trial_seconds"] is not None]
    mean = sum(durations) / len(durations) if durations else None
    report = {
        "completed_trials": len(rows),
        "trials": rows,
        "model_bytes": sizes,
        "model_bytes_total": sum(sizes.values()),
        "mean_trial_seconds": None if mean is None else round(mean, 1),
        "projected_trial_seconds": {
            "20_total": None if mean is None else round(mean * 20, 1),
            "30_total": None if mean is None else round(mean * 30, 1),
        },
    }
    (RESULTS_DIR / "pilot_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["number,state,value,fit_seconds,depth,learning_rate,l2_leaf_reg,random_strength,border_count"]
    for row in rows:
        params = row["params"]
        lines.append(
            ",".join(
                str(row[key]) if not isinstance(row[key], float) else f"{row[key]}"
                for key in ("number", "state", "value", "fit_seconds")
            )
            + ","
            + ",".join(str(params.get(key, "")) for key in ("depth", "learning_rate", "l2_leaf_reg", "random_strength", "border_count"))
        )
    (RESULTS_DIR / "trials.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log.info("pilot report %s", report["projected_trial_seconds"])


def _checkpoint_path() -> Path:
    return RESULTS_DIR / "sampler_rng.pkl"


def _require_prepared() -> None:
    missing = [name for name in ("stage1_train.parquet", "stage1_val.parquet") if not (PREP_DIR / name).exists()]
    if missing:
        raise RuntimeError(f"prepared stage-1 files are missing: {missing}")


def _require_clean(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    incomplete = [trial.number for trial in study.trials if trial.state != optuna.trial.TrialState.COMPLETE]
    if incomplete:
        raise RuntimeError(
            f"{STUDY_NAME} has trials that are not complete: {incomplete}. Remaining trials were not started."
        )
    numbers = [trial.number for trial in study.trials]
    if numbers != list(range(len(numbers))):
        raise RuntimeError(f"{STUDY_NAME} trial numbers are {numbers}. Remaining trials were not started.")
    if len(numbers) < PILOT_TRIALS:
        raise RuntimeError(
            f"{STUDY_NAME} has {len(numbers)} trials. The continuation starts from the finished 3-trial pilot."
        )
    if len(numbers) > TARGET_TRIALS:
        raise RuntimeError(f"{STUDY_NAME} has {len(numbers)} trials, above the target of {TARGET_TRIALS}.")
    return list(study.trials)


def _suggest_startup(trial: optuna.Trial) -> None:
    _suggest_shared(trial)
    trial.suggest_float("random_strength", 0.1, 10.0, log=True)
    trial.suggest_categorical("border_count", [128, 254])


def _sampler_state(sampler: optuna.samplers.TPESampler) -> dict:
    return {
        "random": sampler._random_sampler._rng.rng.get_state(),
        "tpe": sampler._rng.rng.get_state(),
    }


def _save_sampler(sampler: optuna.samplers.TPESampler, complete_trials: int) -> None:
    payload = {"complete_trials": complete_trials, **_sampler_state(sampler)}
    _checkpoint_path().write_bytes(pickle.dumps(payload))


def _restore_sampler(payload: dict) -> optuna.samplers.TPESampler:
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
    sampler._rng.rng.set_state(payload["tpe"])
    sampler._random_sampler._rng.rng.set_state(payload["random"])
    return sampler


def _replay_sampler(study: optuna.Study) -> optuna.samplers.TPESampler:
    """Advance a seed-42 sampler through the startup draws already stored in the study."""
    n_replay = len(study.trials) - 2
    if n_replay < 1:
        raise RuntimeError("the pilot's sampled trial is missing")
    if len(study.trials) > 10:
        raise RuntimeError(
            "TPE has already started and sampler_rng.pkl is missing. Remaining trials were not started."
        )
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=10)
    replay = optuna.create_study(direction="minimize", sampler=sampler)

    def draw(trial: optuna.Trial) -> float:
        _suggest_startup(trial)
        return 0.0

    replay.optimize(draw, n_trials=n_replay, catch=())
    for offset, replayed in enumerate(replay.trials):
        stored = study.trials[offset + 2]
        if replayed.params != stored.params:
            raise RuntimeError(
                f"sampler replay trial {offset} was {replayed.params} but stored trial {stored.number} "
                f"was {stored.params}. Remaining trials were not started."
            )
    log.info("sampler replay matched stored trials 2..%s", len(study.trials) - 1)
    resumed = _restore_sampler(_sampler_state(sampler) | {"complete_trials": len(study.trials)})
    _save_sampler(resumed, len(study.trials))
    return resumed


def _sampler_for_resume(study: optuna.Study) -> optuna.samplers.TPESampler:
    path = _checkpoint_path()
    if path.exists():
        payload = pickle.loads(path.read_bytes())
        if payload.get("complete_trials") != len(study.trials):
            raise RuntimeError(
                f"sampler checkpoint has {payload.get('complete_trials')} trials but the study has "
                f"{len(study.trials)}. Remaining trials were not started."
            )
        log.info("restored sampler checkpoint at %s complete trials", len(study.trials))
        return _restore_sampler(payload)
    return _replay_sampler(study)


def _sidecar(number: int) -> dict:
    path = RESULTS_DIR / "trial_models" / f"trial_{number:03d}.json"
    if not path.exists():
        raise RuntimeError(f"missing saved-trial record {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _rank_record(rank: int, trial: optuna.trial.FrozenTrial) -> dict:
    record = _sidecar(trial.number)
    return {
        "rank": rank,
        "trial": trial.number,
        "validation_mae": trial.value,
        "validation_rows": record.get("validation_rows"),
        "best_iteration": record.get("best_iteration"),
        "tree_count": record.get("tree_count"),
        "searched_params": trial.params,
        "catboost_params": record["requested_params"],
    }


def _ranked(study: optuna.Study) -> list[optuna.trial.FrozenTrial]:
    complete = [trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE]
    return sorted(complete, key=lambda trial: (trial.value, trial.number))


def _write_best_params(study: optuna.Study) -> dict:
    ranked = _ranked(study)
    if len(ranked) != TARGET_TRIALS:
        raise RuntimeError(f"expected {TARGET_TRIALS} complete trials before selection, found {len(ranked)}")
    best = ranked[0]
    trial0 = next(trial for trial in study.trials if trial.number == 0)
    improvement = round(float(trial0.value) - float(best.value), 4)
    selected = _rank_record(1, best)
    payload = {
        "study": STUDY_NAME,
        "selected_by": "validation_mae",
        "test_scores_ignored": True,
        "selected_trial": best.number,
        "validation_mae": best.value,
        "validation_rows": selected["validation_rows"],
        "best_iteration": selected["best_iteration"],
        "trial_0_validation_mae": trial0.value,
        "improvement_vs_trial_0_kw": improvement,
        "stage1_gain_bar_kw": STAGE1_GAIN_BAR_KW,
        "below_stage1_gain_bar": improvement < STAGE1_GAIN_BAR_KW,
        "catboost_params": selected["catboost_params"],
        "top2": [_rank_record(rank, trial) for rank, trial in enumerate(ranked[:2], start=1)],
        "top5": [_rank_record(rank, trial) for rank, trial in enumerate(ranked[:5], start=1)],
    }
    text = json.dumps(payload, indent=2)
    if "test_mae" in text or "test_rmse" in text:
        raise RuntimeError("best_params.json included a test score")
    path = RESULTS_DIR / "best_params.json"
    path.write_text(text + "\n", encoding="utf-8")
    log.info(
        "best_params trial %s val MAE %s improvement vs trial 0 %s kW below_bar %s",
        best.number,
        best.value,
        improvement,
        payload["below_stage1_gain_bar"],
    )
    return payload


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_saved_model(number: int) -> dict:
    path = (RESULTS_DIR / "trial_models" / f"trial_{number:03d}.joblib").resolve()
    folder = (RESULTS_DIR / "trial_models").resolve()
    if path.parent != folder:
        raise RuntimeError(f"refusing to load a model outside trial_models: {path}")
    from src import utils

    utils.FILES_READ.append(str(path))
    payload = utils._ORIG_JOBLIB_LOAD(path)
    if payload.get("trial_number") != number:
        raise RuntimeError(f"{path.name} records trial {payload.get('trial_number')}")
    if list(payload.get("features") or []) != list(STAGE1_MODEL_FEATURES):
        raise RuntimeError(f"{path.name} feature schema does not match STAGE1_MODEL_FEATURES")
    if "model" not in payload:
        raise RuntimeError(f"{path.name} has no fitted model")
    return payload


def _score_top5_test(selection: dict) -> dict:
    best_path = RESULTS_DIR / "best_params.json"
    if not best_path.exists():
        raise RuntimeError("best_params.json must exist before 2024 scoring")
    digest = _sha256(best_path)
    test_path = PREP_DIR / "stage1_test.parquet"
    test = pl.read_parquet(test_path)
    scores = []
    for row in selection["top5"]:
        payload = _load_saved_model(int(row["trial"]))
        if round(float(payload["validation_mae"]), 4) != round(float(row["validation_mae"]), 4):
            raise RuntimeError(
                f"trial {row['trial']} saved MAE {payload['validation_mae']} "
                f"does not match the validation ranking {row['validation_mae']}"
            )
        metrics, _scored = _score(payload["model"], test)
        scores.append(
            {
                "rank": row["rank"],
                "trial": row["trial"],
                "validation_mae": row["validation_mae"],
                "test_mae": metrics["mae"],
                "test_rmse": metrics["rmse"],
                "test_bias": metrics["bias"],
                "test_rows": metrics["rows"],
            }
        )
    if _sha256(best_path) != digest:
        raise RuntimeError("best_params.json changed during test scoring")
    report = {
        "purpose": "information_only",
        "changes_selection": False,
        "selected_trial": selection["selected_trial"],
        "best_params_sha256": digest,
        "test_file": "stage1_test.parquet",
        "scores": scores,
    }
    (RESULTS_DIR / "top5_test_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    log.info("top5 test scores %s", scores)
    return report


def _write_plots(study: optuna.Study) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    outcome = {"optimization_history": None, "param_importance": None, "param_importance_error": None}
    try:
        from optuna.visualization.matplotlib import plot_optimization_history

        axes = plot_optimization_history(study, target_name="val stage-1 MAE")
        figure = axes.figure
        history = RESULTS_DIR / "optimization_history.png"
        figure.savefig(history, bbox_inches="tight")
        matplotlib.pyplot.close(figure)
        outcome["optimization_history"] = history.name
    except Exception as exc:
        outcome["optimization_history_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("optimization history plot failed: %s", exc)
    try:
        shared = ["depth", "learning_rate", "l2_leaf_reg"]
        try:
            importances = optuna.importance.get_param_importances(study)
        except Exception as first:
            importances = optuna.importance.get_param_importances(study, params=shared)
            outcome["param_importance_note"] = (
                f"full space failed ({type(first).__name__}: {first}); "
                "importance uses depth, learning_rate, and l2_leaf_reg"
            )
        (RESULTS_DIR / "param_importance.json").write_text(
            json.dumps(importances, indent=2) + "\n", encoding="utf-8"
        )
        from optuna.visualization.matplotlib import plot_param_importances

        axes = plot_param_importances(study, params=list(importances))
        figure = axes.figure
        image = RESULTS_DIR / "param_importance.png"
        figure.savefig(image, bbox_inches="tight")
        matplotlib.pyplot.close(figure)
        outcome["param_importance"] = image.name
    except Exception as exc:
        outcome["param_importance_error"] = f"{type(exc).__name__}: {exc}"
        log.warning("parameter importance failed: %s", exc)
    return outcome


def _model_storage() -> dict:
    folder = RESULTS_DIR / "trial_models"
    files = sorted(path for path in folder.glob("*") if path.is_file())
    sizes = {path.name: path.stat().st_size for path in files}
    return {"model_bytes": sizes, "model_bytes_total": sum(sizes.values())}


def _finish_study(study: optuna.Study) -> None:
    import mlflow

    rows = []
    for trial in study.trials:
        rows.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "fit_seconds": trial.user_attrs.get("fit_seconds"),
                "trial_seconds": trial.user_attrs.get("trial_seconds"),
                "validation_rows": trial.user_attrs.get("validation_rows"),
                "max_abs_diff_vs_exp_04": trial.user_attrs.get("max_abs_diff_vs_exp_04"),
            }
        )
    lines = ["number,state,value,fit_seconds,depth,learning_rate,l2_leaf_reg,random_strength,border_count"]
    for row in rows:
        params = row["params"]
        lines.append(
            ",".join(str(row[key]) for key in ("number", "state", "value", "fit_seconds"))
            + ","
            + ",".join(str(params.get(key, "")) for key in ("depth", "learning_rate", "l2_leaf_reg", "random_strength", "border_count"))
        )
    (RESULTS_DIR / "trials.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    selection = _write_best_params(study)
    digest = _sha256(RESULTS_DIR / "best_params.json")
    plots = _write_plots(study)
    test_report = _score_top5_test(selection)
    durations = [float(row["trial_seconds"]) for row in rows if row["trial_seconds"] is not None]
    storage = _model_storage()
    report = {
        "completed_trials": len(rows),
        "selected_trial": selection["selected_trial"],
        "validation_mae": selection["validation_mae"],
        "improvement_vs_trial_0_kw": selection["improvement_vs_trial_0_kw"],
        "below_stage1_gain_bar": selection["below_stage1_gain_bar"],
        "best_params_sha256": digest,
        "mean_trial_seconds": None if not durations else round(sum(durations) / len(durations), 1),
        "plots": plots,
        "model_bytes_total": storage["model_bytes_total"],
        "test_scores_change_selection": False,
        "top5_test": test_report["scores"],
    }
    (RESULTS_DIR / "study_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if mlflow.active_run() is not None:
        for name in (
            "best_params.json",
            "top5_test_scores.json",
            "study_report.json",
            "trials.csv",
            "optimization_history.png",
            "param_importance.json",
            "param_importance.png",
        ):
            path = RESULTS_DIR / name
            if path.exists():
                mlflow.log_artifact(str(path))
    log.info("study report %s", {key: report[key] for key in ("selected_trial", "validation_mae", "improvement_vs_trial_0_kw", "below_stage1_gain_bar", "model_bytes_total")})


def run_continuation() -> optuna.Study:
    """Add trials until 20 are complete, then select on validation and score the saved top 5 on 2024."""
    optuna.logging.set_verbosity(optuna.logging.INFO)
    _require_prepared()
    study = optuna.load_study(study_name=STUDY_NAME, storage=storage_url())
    _require_clean(study)
    if len(study.trials) == TARGET_TRIALS:
        log.info("%s already has %s complete trials. Writing the study report.", STUDY_NAME, TARGET_TRIALS)
        _finish_study(study)
        return study
    sampler = _sampler_for_resume(study)
    study.sampler = sampler
    remaining = TARGET_TRIALS - len(study.trials)
    log.info("continuing %s from %s complete trials, running %s more, no pruning", STUDY_NAME, len(study.trials), remaining)

    def _checkpoint(done: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
        if trial.state == optuna.trial.TrialState.COMPLETE:
            _save_sampler(sampler, sum(item.state == optuna.trial.TrialState.COMPLETE for item in done.trials))

    study.optimize(_objective, n_trials=remaining, catch=(), callbacks=[_checkpoint])
    _require_clean(study)
    if len(study.trials) != TARGET_TRIALS:
        raise RuntimeError(f"continuation finished with {len(study.trials)} trials, not {TARGET_TRIALS}")
    _finish_study(study)
    return study
