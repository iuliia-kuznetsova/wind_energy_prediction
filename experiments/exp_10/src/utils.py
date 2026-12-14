"""Seeding, run logging, MLflow helpers, and from-scratch read guards."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import polars as pl

from src.paths import (
    EXP_ROOT,
    LOGS_DIR,
    MLFLOW_DIR,
    MODELS_DIR,
    PREP_DIR,
    RAW_DIR,
    REPO_ROOT,
    RESULTS_DIR,
)

log = logging.getLogger("utils")

RUN_STARTED_AT: float | None = None
FILES_READ: list[str] = []
_ORIG_READ_PARQUET = pl.read_parquet
_ORIG_JOBLIB_LOAD = joblib.load
_GUARD_INSTALLED = False

BLOCKED_SUFFIXES = {".joblib", ".cbm"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=EXP_ROOT.parent.parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return "unknown"


def library_versions() -> dict[str, str]:
    versions = {"python": sys.version.split()[0]}
    for name in (
        "catboost",
        "lightgbm",
        "polars",
        "pandas",
        "numpy",
        "sklearn",
        "shap",
        "mlflow",
    ):
        mod_name = "scikit-learn" if name == "sklearn" else name
        try:
            mod = __import__(name if name != "sklearn" else "sklearn")
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not installed"
    return versions


def archive_previous_run() -> Path | None:
    """Move existing models/ and results/ (except _previous) aside. Never overwrite."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = RESULTS_DIR / "_previous" / stamp
    moved = False
    for folder in (MODELS_DIR, RESULTS_DIR):
        if not folder.exists():
            continue
        entries = [
            path
            for path in folder.iterdir()
            if path.name != "_previous"
        ]
        if not entries:
            continue
        dest.mkdir(parents=True, exist_ok=True)
        for path in entries:
            target = dest / path.name
            if path.resolve() == dest.resolve():
                continue
            shutil.move(str(path), str(target))
            moved = True
    if moved:
        log.info("archived previous run to %s", dest)
        return dest
    return None


def prepare_run_dirs() -> None:
    for folder in (PREP_DIR, MODELS_DIR, RESULTS_DIR, LOGS_DIR, MLFLOW_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def setup_run_log(run_name: str) -> Path:
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = LOGS_DIR / f"run_{stamp}_{run_name}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setLevel(logging.INFO)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(name)s: %(message)s"))
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    if not any(isinstance(existing, logging.StreamHandler) and not isinstance(existing, logging.FileHandler) for existing in root.handlers):
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s"))
        root.addHandler(stream)
    log.info("run log %s", path)
    return path


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _is_archive_path(path: Path) -> bool:
    return _is_relative_to(path, REPO_ROOT / "archive") or "archive" in path.parts


def _allowed_stage1_reuse_read(path: Path) -> bool:
    """The cache source, and the scientific parent's stage-1 prediction files. Nothing else."""
    try:
        from src.config import PARENT, STAGE1_REUSE_FROM
    except ImportError:
        return False
    experiments = REPO_ROOT / "experiments"
    prediction_names = {"stage1_val_predictions.parquet", "stage1_test_predictions.parquet"}
    if STAGE1_REUSE_FROM:
        source_results = (experiments / STAGE1_REUSE_FROM / "results").resolve()
        cache = source_results / "stage1_cache"
        try:
            path.relative_to(cache)
            return True
        except ValueError:
            pass
        if path.parent == source_results and path.name in prediction_names:
            return True
        if path == source_results / "metrics.json":
            return True
    if PARENT:
        parent_results = (experiments / PARENT / "results").resolve()
        if path.parent == parent_results and path.name in prediction_names:
            return True
        try:
            from src.config import STAGE1_PREPARED_HASH_WAIVER
        except ImportError:
            STAGE1_PREPARED_HASH_WAIVER = False
        prepared = parent_results / "prepared"
        waiver_files = {"stage1_train.parquet", "stage1_val.parquet", "features.parquet"}
        if STAGE1_PREPARED_HASH_WAIVER and path.parent == prepared and path.name in waiver_files:
            return True
        try:
            from src.config import STAGE2_TABLES_FROM_PARENT
        except ImportError:
            STAGE2_TABLES_FROM_PARENT = False
        stage2_tables = {"stage2_train.parquet", "stage2_val.parquet", "stage2_test.parquet"}
        if STAGE2_TABLES_FROM_PARENT and path.parent == prepared and path.name in stage2_tables:
            return True
        try:
            from src.config import EXPERIMENT_ID, STAGE2_VAL_FORECAST_FROM_PARENT
        except ImportError:
            EXPERIMENT_ID = None
            STAGE2_VAL_FORECAST_FROM_PARENT = False
        forecast_val = (experiments / "exp_09" / "results" / "forecast_val.parquet").resolve()
        if (
            STAGE2_VAL_FORECAST_FROM_PARENT
            and EXPERIMENT_ID == "tune_s2"
            and path == forecast_val
        ):
            return True
    return False


def _check_read(source) -> None:
    if RUN_STARTED_AT is None:
        return
    path = Path(str(source)).resolve()
    FILES_READ.append(str(path))
    if _is_archive_path(path):
        raise RuntimeError(f"from-scratch guard: refusing archive path {path}")
    if _allowed_stage1_reuse_read(path):
        return
    if _is_relative_to(path, RAW_DIR):
        return
    if _is_relative_to(path, PREP_DIR):
        if path.suffix.lower() in BLOCKED_SUFFIXES and path.exists() and path.stat().st_mtime < RUN_STARTED_AT:
            raise RuntimeError(f"from-scratch guard: refusing stale model {path}")
        return
    if _is_relative_to(path, MODELS_DIR):
        if path.suffix.lower() in BLOCKED_SUFFIXES and path.exists() and path.stat().st_mtime < RUN_STARTED_AT:
            raise RuntimeError(f"from-scratch guard: refusing stale model {path}")
        return
    if _is_relative_to(path, RESULTS_DIR) and "_previous" not in path.parts:
        if path.suffix.lower() in BLOCKED_SUFFIXES and path.exists() and path.stat().st_mtime < RUN_STARTED_AT:
            raise RuntimeError(f"from-scratch guard: refusing stale model {path}")
        return
    if path.suffix.lower() in BLOCKED_SUFFIXES:
        raise RuntimeError(f"from-scratch guard: refusing model file outside this experiment: {path}")
    if path.suffix.lower() == ".parquet":
        raise RuntimeError(
            f"from-scratch guard: refusing parquet outside data/raw and results/prepared: {path}"
        )


def _read_parquet_guarded(source, *args, **kwargs):
    _check_read(source)
    return _ORIG_READ_PARQUET(source, *args, **kwargs)


def _joblib_load_guarded(filename, *args, **kwargs):
    _check_read(filename)
    path = Path(str(filename))
    if path.exists() and RUN_STARTED_AT is not None and path.stat().st_mtime < RUN_STARTED_AT:
        raise RuntimeError(f"from-scratch guard: refusing pre-run joblib {path}")
    return _ORIG_JOBLIB_LOAD(filename, *args, **kwargs)


def install_read_guard() -> None:
    global RUN_STARTED_AT, _GUARD_INSTALLED, FILES_READ
    RUN_STARTED_AT = time.time()
    FILES_READ = []
    if _GUARD_INSTALLED:
        return
    pl.read_parquet = _read_parquet_guarded  # type: ignore[assignment]
    joblib.load = _joblib_load_guarded
    _GUARD_INSTALLED = True
    log.info("read guard installed  raw=%s  prep=%s", RAW_DIR, PREP_DIR)


def write_files_read() -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "files_read.txt"
    unique = list(dict.fromkeys(FILES_READ))
    archived = [item for item in unique if _is_archive_path(Path(item))]
    if archived:
        raise RuntimeError(f"from-scratch guard: files_read.txt contains archive paths: {archived}")
    path.write_text("\n".join(unique) + ("\n" if unique else ""), encoding="utf-8")
    return path


def _smoke_window_for_split(
    frame: pl.DataFrame,
    stamps: pl.Series,
    n_keep: int,
    prefer_last: bool,
) -> pl.Series:
    n = stamps.len()
    length = min(n_keep, n)
    if length <= 0:
        return stamps
    starts = range(n - length, -1, -1) if prefer_last else range(0, n - length + 1)
    for start in starts:
        window = stamps.slice(start, length)
        rows = frame.filter(
            (pl.col("timestamp") >= window.min()) & (pl.col("timestamp") <= window.max())
        )
        states = set(rows.get_column("state").drop_nulls().unique().to_list())
        if "stopped" in states and "derated" in states:
            return window
    start = n - length if prefer_last else 0
    return stamps.slice(start, length)


def apply_smoke_window(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep ~2 weeks of timestamps spanning train/val/test, requiring stopped and derated rows."""
    from src.config import SETTINGS, SMOKE_MAX_TIMESTAMPS
    from src.data_preprocessing import TRAIN_END, VAL_END
    from src.paths import RESULTS_DIR

    if not SETTINGS.smoke_test:
        return frame
    if "timestamp" not in frame.columns or "state" not in frame.columns:
        raise RuntimeError("Smoke window needs timestamp and state columns")

    train_n = int(round(SMOKE_MAX_TIMESTAMPS * 10 / 14))
    val_n = int(round(SMOKE_MAX_TIMESTAMPS * 2 / 14))
    test_n = SMOKE_MAX_TIMESTAMPS - train_n - val_n
    train_end = pl.lit(TRAIN_END)
    val_end = pl.lit(VAL_END)

    train_rows = frame.filter(pl.col("timestamp") < train_end)
    val_rows = frame.filter((pl.col("timestamp") >= train_end) & (pl.col("timestamp") < val_end))
    test_rows = frame.filter(pl.col("timestamp") >= val_end)
    if train_rows.height == 0 or val_rows.height == 0 or test_rows.height == 0:
        raise RuntimeError(
            "Smoke window needs train, val and test timestamps "
            f"(train={train_rows.height}, val={val_rows.height}, test={test_rows.height})"
        )

    train_stamps = _smoke_window_for_split(
        train_rows, train_rows.get_column("timestamp").unique().sort(), train_n, prefer_last=True
    )
    val_stamps = _smoke_window_for_split(
        val_rows, val_rows.get_column("timestamp").unique().sort(), val_n, prefer_last=False
    )
    test_stamps = _smoke_window_for_split(
        test_rows, test_rows.get_column("timestamp").unique().sort(), test_n, prefer_last=False
    )
    kept = pl.concat([train_stamps, val_stamps, test_stamps]).unique()
    reduced = frame.filter(pl.col("timestamp").is_in(kept))
    states = set(reduced.get_column("state").drop_nulls().unique().to_list())
    if "stopped" not in states or "derated" not in states:
        raise RuntimeError(
            "Smoke window must contain stopped and derated rows. "
            f"Present states: {sorted(states)}"
        )
    report = {
        "train_timestamps": int(train_stamps.len()),
        "val_timestamps": int(val_stamps.len()),
        "test_timestamps": int(test_stamps.len()),
        "train_start": str(train_stamps.min()),
        "train_end": str(train_stamps.max()),
        "val_start": str(val_stamps.min()),
        "val_end": str(val_stamps.max()),
        "test_start": str(test_stamps.min()),
        "test_end": str(test_stamps.max()),
        "rows": reduced.height,
        "states": sorted(states),
        "stopped_rows": int(reduced.filter(pl.col("state") == "stopped").height),
        "derated_rows": int(reduced.filter(pl.col("state") == "derated").height),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "smoke_window.json"
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log.info(
        "smoke window timestamps train/val/test=%s/%s/%s  stopped=%s  derated=%s",
        report["train_timestamps"],
        report["val_timestamps"],
        report["test_timestamps"],
        report["stopped_rows"],
        report["derated_rows"],
    )
    return reduced.sort(["turbine", "timestamp"] if "turbine" in reduced.columns else ["timestamp"])


def cpu_info() -> dict:
    """CPU model and core counts for train_config.json."""
    import platform

    info: dict = {
        "model": platform.processor() or None,
        "machine": platform.machine(),
        "cpu_count_logical": os.cpu_count(),
        "cpu_count_physical": None,
    }
    try:
        import psutil

        info["cpu_count_logical"] = psutil.cpu_count(logical=True)
        info["cpu_count_physical"] = psutil.cpu_count(logical=False)
    except ImportError:
        pass
    try:
        out = subprocess.check_output(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "$p = Get-CimInstance Win32_Processor | Select-Object -First 1; "
                "Write-Output (($p.Name) + '|' + ($p.NumberOfCores) + '|' + ($p.NumberOfLogicalProcessors))",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=15,
        )
        parts = out.strip().split("|")
        if parts and parts[0]:
            info["model"] = parts[0]
        if len(parts) >= 2 and parts[1].isdigit():
            info["cpu_count_physical"] = int(parts[1])
        if len(parts) >= 3 and parts[2].isdigit():
            info["cpu_count_logical"] = int(parts[2])
    except (subprocess.CalledProcessError, FileNotFoundError, OSError, subprocess.TimeoutExpired):
        pass
    return info


def template_sha256() -> str:
    """Hash recorded when this experiment was copied, otherwise the live template src tree."""
    pinned = EXP_ROOT / "template_sha256.txt"
    if pinned.exists():
        return pinned.read_text(encoding="utf-8").strip()
    hasher = hashlib.sha256()
    src = REPO_ROOT / "experiments" / "_template" / "src"
    for path in sorted(item for item in src.glob("*.py") if item.is_file()):
        hasher.update(path.name.encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(path.read_bytes())
    return hasher.hexdigest()


def write_train_config(extra: dict | None = None) -> Path:
    from src.config import (
        N_JOBS,
        PIN_THREADS,
        RANDOM_STATE,
        THREAD_COUNT,
        SETTINGS,
    )

    payload = {
        "experiment_id": SETTINGS.run_name,
        "random_seed": RANDOM_STATE,
        "thread_count": THREAD_COUNT if SETTINGS.pin_threads else None,
        "n_jobs": N_JOBS if SETTINGS.pin_threads else None,
        "pin_threads": SETTINGS.pin_threads,
        "classifier_oof": SETTINGS.classifier_oof,
        "git_commit": git_commit(),
        "template_sha256": template_sha256(),
        "library_versions": library_versions(),
        "cpu": cpu_info(),
        "run_started_unix": RUN_STARTED_AT,
        **(extra or {}),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "train_config.json"
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def _dir_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _parquet_rows(path: Path) -> int | None:
    if path.is_file() and path.suffix.lower() == ".parquet":
        return int(pl.scan_parquet(path).select(pl.len()).collect().item())
    if not path.is_dir():
        return None
    total = 0
    found = False
    for item in path.rglob("*.parquet"):
        total += int(pl.scan_parquet(item).select(pl.len()).collect().item())
        found = True
    return total if found else None


def _mlflow_finished() -> bool:
    """The latest parent run for this ladder step finished in the shared store."""
    from src.config import EXPERIMENT_ID
    from src.mlflow_tracking import TRACKING_DB

    database = TRACKING_DB
    if not database.exists():
        return False
    import sqlite3

    with sqlite3.connect(database) as connection:
        row = connection.execute(
            """
            SELECT runs.status
            FROM runs
            JOIN params ON params.run_uuid = runs.run_uuid
            WHERE params.key = 'experiment_id' AND params.value = ?
            ORDER BY runs.start_time DESC
            LIMIT 1
            """,
            (EXPERIMENT_ID,),
        ).fetchone()
    return bool(row and row[0] == "FINISHED")


def cleanup_run(*, collapsed: bool = False, keep_prepared: bool = False) -> dict:
    """Delete regenerable prepared data after the run record is on disk. Keeps results/stage1_cache, metrics, and models."""
    from src.config import CLEANUP_PREPARED, EXPERIMENT_ID, PARENT

    if keep_prepared or not CLEANUP_PREPARED:
        log.info("cleanup skipped")
        return {"skipped": True, "reason": "keep prepared"}
    decision_path = RESULTS_DIR / "decision.json"
    metrics_path = RESULTS_DIR / "metrics.json"
    files_path = RESULTS_DIR / "files_read.txt"
    if collapsed:
        ready = decision_path.exists()
    elif PARENT is None:
        ready = metrics_path.exists() and files_path.exists() and _mlflow_finished()
    else:
        ready = (
            decision_path.exists()
            and metrics_path.exists()
            and files_path.exists()
            and _mlflow_finished()
        )
    if not ready:
        log.info("cleanup skipped: required outputs are missing")
        return {"skipped": True, "reason": "required outputs missing"}
    cache = (RESULTS_DIR / "stage1_cache").resolve()
    targets = [PREP_DIR, RESULTS_DIR / "_previous"]
    targets.extend(
        path
        for path in EXP_ROOT.rglob("__pycache__")
        if path.is_dir() and cache not in path.resolve().parents and path.resolve() != cache
    )
    entries = []
    freed = 0
    for target in targets:
        if not target.exists():
            continue
        size = _dir_bytes(target)
        entries.append(
            {
                "path": str(target.relative_to(EXP_ROOT)).replace("\\", "/"),
                "bytes": size,
                "parquet_rows": _parquet_rows(target),
            }
        )
        freed += size
    manifest = {"experiment": EXPERIMENT_ID, "entries": entries, "bytes_freed": freed}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "cleanup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for target in targets:
        if target.exists():
            shutil.rmtree(target)
    summary = RESULTS_DIR / "run_summary.md"
    line = f"Cleanup freed {freed} bytes.\n"
    if summary.exists():
        summary.write_text(summary.read_text(encoding="utf-8") + line, encoding="utf-8")
    else:
        summary.write_text(f"# {EXPERIMENT_ID}\n\n{line}", encoding="utf-8")
    log.info("cleanup freed %s bytes", freed)
    return manifest
