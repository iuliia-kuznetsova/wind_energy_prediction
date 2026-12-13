"""Stage-1 cache, content fingerprint, and verified reuse.

The fingerprint hashes prepared rows by value. It does not hash parquet file bytes.
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
import polars as pl

from src.paths import EXP_ROOT, MODELS_DIR, PREP_DIR, REPO_ROOT, RESULTS_DIR

log = logging.getLogger("stage1_cache")

CACHE_DIR = RESULTS_DIR / "stage1_cache"
PREPARED_FILES = ("stage1_train.parquet", "stage1_val.parquet", "features.parquet")
SOURCE_MODULES = (
    "modelling_s1.py",
    "features_engineering_s1.py",
    "data_splitting_s1.py",
    "data_preprocessing.py",
)
PREDICTION_FILES = ("stage1_val_predictions.parquet", "stage1_test_predictions.parquet")
_NULL = "\x00null"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _column_digest(series: pl.Series) -> str:
    """SHA-256 of one column in row order. Nulls use one token. Floats use IEEE-754 bytes."""
    hasher = hashlib.sha256()
    nulls = np.ascontiguousarray(series.is_null().to_numpy(), dtype=np.uint8)
    hasher.update(nulls.view(np.uint8).tobytes())
    if series.dtype.is_float():
        values = np.ascontiguousarray(series.cast(pl.Float64).fill_null(0.0).to_numpy(), dtype="<f8")
        hasher.update(values.view(np.uint8).tobytes())
        return hasher.hexdigest()
    rendered = series.cast(pl.Utf8).fill_null(_NULL)
    hasher.update("\n".join(rendered.to_list()).encode("utf-8"))
    return hasher.hexdigest()


def _sort_keys(frame: pl.DataFrame) -> list[str]:
    if "timestamp" not in frame.columns:
        raise RuntimeError(f"prepared file has no timestamp column: {frame.columns}")
    if "turbine_id" in frame.columns:
        return ["timestamp", "turbine_id"]
    if "turbine" in frame.columns:
        return ["timestamp", "turbine"]
    raise RuntimeError(f"prepared file has no turbine id column: {frame.columns}")


def prepared_digest(path: Path) -> dict:
    frame = pl.read_parquet(path)
    frame = frame.sort(_sort_keys(frame))
    columns = list(frame.columns)
    column_sha = {name: _column_digest(frame.get_column(name)) for name in columns}
    hasher = hashlib.sha256()
    hasher.update(f"{frame.height}\n".encode("utf-8"))
    for name in columns:
        hasher.update(name.encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(column_sha[name].encode("ascii"))
        hasher.update(b"\n")
    return {"rows": frame.height, "columns": columns, "sha256": hasher.hexdigest()}


def _module_hashes() -> dict[str, str]:
    src = EXP_ROOT / "src"
    return {name: _sha256_file(src / name) for name in SOURCE_MODULES}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def build_fingerprint() -> dict:
    from src.config import (
        APPLY_STAGE1_CAP,
        CATBOOST_PARAMS_STAGE1,
        EXCLUDE_TEST,
        EXCLUDE_TRAIN,
        EXCLUDE_YEARS,
        N_OOF_FOLDS,
        SEED,
        STAGE1_BACKEND,
        STAGE1_MONOTONE,
        STAGE1_SAMPLE_WEIGHT,
        STAGE1_WEIGHT_HIGH_MS,
        STAGE1_WEIGHT_IN_BAND,
        STAGE1_WEIGHT_LOW_MS,
        STAGE1_WEIGHT_OUT_BAND,
        THREAD_COUNT,
    )
    from src.data_preprocessing import TRAIN_END, VAL_END
    from src.features_engineering_s1 import STAGE1_MODEL_FEATURES
    from src.utils import library_versions

    params = {key: value for key, value in CATBOOST_PARAMS_STAGE1.items() if key != "verbose"}
    prepared = {}
    for name in PREPARED_FILES:
        path = PREP_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Cannot fingerprint stage 1; missing {path}")
        prepared[name] = prepared_digest(path)
    fields = {
        "backend": STAGE1_BACKEND,
        "params": _jsonable(params),
        "apply_stage1_cap": bool(APPLY_STAGE1_CAP),
        "monotone": _jsonable(STAGE1_MONOTONE),
        "sample_weight": {
            "enabled": bool(STAGE1_SAMPLE_WEIGHT),
            "low_ms": STAGE1_WEIGHT_LOW_MS,
            "high_ms": STAGE1_WEIGHT_HIGH_MS,
            "in_band": STAGE1_WEIGHT_IN_BAND,
            "out_band": STAGE1_WEIGHT_OUT_BAND,
        },
        "features": list(STAGE1_MODEL_FEATURES),
        "oof": {"n_folds": N_OOF_FOLDS, "scheme": "chronological timestamp bins"},
        "seed": SEED,
        "thread_count": THREAD_COUNT,
        "split": {
            "exclude_years": list(EXCLUDE_YEARS),
            "exclude_train": list(EXCLUDE_TRAIN),
            "exclude_test": list(EXCLUDE_TEST),
            "train_end": TRAIN_END.isoformat(),
            "val_end": VAL_END.isoformat(),
        },
        "library_versions": library_versions(),
        "prepared": prepared,
        "source_modules": _module_hashes(),
    }
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"sha256": _sha256_bytes(encoded), **fields}


def write_stage1_cache() -> Path:
    """Copy the stage-1 model and prediction series into results/stage1_cache/."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    fingerprint = build_fingerprint()
    (CACHE_DIR / "fingerprint.json").write_text(json.dumps(fingerprint, indent=2), encoding="utf-8")
    copies = {
        PREP_DIR / "power_available_raw.parquet": "power_available_raw.parquet",
        PREP_DIR / "power_available.parquet": "power_available.parquet",
        MODELS_DIR / "stage1_model.joblib": "stage1_model.joblib",
        MODELS_DIR / "stage1_model.cbm": "stage1_model.cbm",
        PREP_DIR / "model_report_stage1.json": "model_report_stage1.json",
    }
    for source, name in copies.items():
        if not source.exists():
            raise FileNotFoundError(f"Cannot write stage1_cache; missing {source}")
        shutil.copy(source, CACHE_DIR / name)
    log.info("wrote stage1_cache fingerprint %s", fingerprint["sha256"])
    return CACHE_DIR


def cache_split_predictions() -> None:
    """Add the published val/test stage-1 prediction files to the cache after prediction."""
    if not CACHE_DIR.is_dir():
        return
    for name in PREDICTION_FILES:
        source = RESULTS_DIR / name
        if source.exists():
            shutil.copy(source, CACHE_DIR / name)


def _copy_new_mtime(source: Path, dest: Path) -> dict[str, str]:
    from src.utils import _check_read

    checksums = {}
    dest.mkdir(parents=True, exist_ok=True)
    for path in sorted(item for item in source.rglob("*") if item.is_file()):
        _check_read(path)
        target = dest / path.relative_to(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(path, target)
        checksums[str(path.relative_to(source)).replace("\\", "/")] = _sha256_file(target)
    return checksums


def _publish_cached_available(cache: Path) -> None:
    source = cache / "power_available.parquet"
    if not source.exists():
        raise FileNotFoundError(f"stage1_cache has no power_available.parquet: {cache}")
    PREP_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy(source, PREP_DIR / "power_available.parquet")
    raw = cache / "power_available_raw.parquet"
    if raw.exists():
        shutil.copy(raw, PREP_DIR / "power_available_raw.parquet")


def _install_cached_model(cache: Path) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("stage1_model.joblib", "stage1_model.cbm"):
        source = cache / name
        if not source.exists():
            raise FileNotFoundError(f"stage1_cache is missing {name}")
        shutil.copy(source, MODELS_DIR / name)


def _prediction_diff(copied: Path, source: Path) -> float:
    from src.utils import _check_read

    _check_read(source)
    left = pl.read_parquet(copied).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    right = pl.read_parquet(source).with_columns(pl.col("turbine_id").cast(pl.Utf8))
    if left.height != right.height:
        raise RuntimeError(
            f"{copied.name} has {left.height} rows and the source file has {right.height}"
        )
    joined = left.select("timestamp", "turbine_id", pl.col("power_pred").alias("copied")).join(
        right.select("timestamp", "turbine_id", pl.col("power_pred").alias("source")),
        on=["timestamp", "turbine_id"],
        how="inner",
    )
    if joined.height != left.height:
        raise RuntimeError(f"{copied.name} does not match the source prediction keys")
    delta = (joined.get_column("copied") - joined.get_column("source")).abs()
    return float(delta.max()) if delta.len() else 0.0


def _metrics_from_predictions(path: Path) -> dict:
    from src.evaluation import regression_metrics

    frame = pl.read_parquet(path).filter(
        pl.col("power_actual").is_not_null() & pl.col("power_pred").is_not_null()
    )
    return regression_metrics(frame.get_column("power_actual").to_numpy(), frame.get_column("power_pred").to_numpy())


def _assert_reuse(source_id: str, cache: Path) -> dict[str, float]:
    from src.utils import _check_read

    source_results = REPO_ROOT / "experiments" / source_id / "results"
    metrics_path = source_results / "metrics.json"
    _check_read(metrics_path)
    source_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    diffs: dict[str, float] = {}
    for split, filename in (("val", "stage1_val_predictions.parquet"), ("test", "stage1_test_predictions.parquet")):
        copied = cache / filename
        source = source_results / filename
        if not copied.exists() or not source.exists():
            raise RuntimeError(f"Cannot check reused stage 1; missing {filename}")
        diff = _prediction_diff(copied, source)
        if diff != 0.0:
            raise RuntimeError(
                f"Reused {split} stage-1 predictions differ from {source_id}; max abs diff {diff}"
            )
        got = _metrics_from_predictions(copied)
        stored = source_metrics[split]["stage1_power"]
        for key in ("mae", "rmse", "bias"):
            if got[key] != stored[key]:
                raise RuntimeError(
                    f"Reused {split} stage1_power {key} is {got[key]} and {source_id} metrics.json has {stored[key]}"
                )
        diffs[split] = diff
    return diffs


def _assert_scientific_parent(parent_id: str, cache: Path) -> dict[str, float]:
    """Copied stage-1 predictions must match the scientific parent at max abs diff 0."""
    parent_results = REPO_ROOT / "experiments" / parent_id / "results"
    diffs: dict[str, float] = {}
    for split, filename in (("val", "stage1_val_predictions.parquet"), ("test", "stage1_test_predictions.parquet")):
        copied = cache / filename
        reference = parent_results / filename
        if not copied.exists() or not reference.exists():
            raise RuntimeError(
                f"Cannot check reused stage 1 against {parent_id}; missing {filename}. Stage 1 was not trained."
            )
        diff = _prediction_diff(copied, reference)
        if diff != 0.0:
            raise RuntimeError(
                f"Reused {split} stage-1 predictions differ from scientific parent {parent_id}; "
                f"max abs diff {diff}. Stage 1 was not trained."
            )
        diffs[split] = diff
    return diffs


def _fingerprint_mismatch(source_fp: dict, current_fp: dict) -> str:
    mismatched = [
        key
        for key in sorted(set(source_fp) | set(current_fp))
        if key != "sha256" and source_fp.get(key) != current_fp.get(key)
    ]
    detail = ", ".join(mismatched) if mismatched else "sha256 only"
    return (
        "Stage-1 fingerprints differ. Refusing reuse and not training stage 1. "
        f"source {source_fp.get('sha256')} current {current_fp['sha256']}. "
        f"Different fields: {detail}"
    )


WAIVER_COLUMN = "ws_week_clim"
WAIVER_MAX_ABS = 1e-12
EXP07_FINGERPRINT = "0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a"
EXP07_LOG = "experiments/exp_07/logs/run_20261211T233820Z_exp_07.log"
_EXP07_LOG_LINE = (
    re.compile(r"^.*stage1_val_predictions\.parquet max abs diff vs exp_04 = 0\.0\s*$"),
    re.compile(r"^.*stage1_test_predictions\.parquet max abs diff vs exp_04 = 0\.0\s*$"),
)


def _prepared_identity(entry: dict) -> dict:
    return {"rows": entry["rows"], "columns": entry["columns"]}


def _fingerprint_body(fp: dict) -> dict:
    body = {key: value for key, value in fp.items() if key not in {"sha256", "prepared"}}
    body["prepared"] = {name: _prepared_identity(entry) for name, entry in fp.get("prepared", {}).items()}
    return body


def _series_bitwise_equal(left: pl.Series, right: pl.Series) -> bool:
    if left.dtype != right.dtype or left.len() != right.len():
        return False
    if not left.is_null().equals(right.is_null()):
        return False
    if left.dtype.is_float():
        left_bytes = np.ascontiguousarray(left.cast(pl.Float64).fill_null(0.0).to_numpy(), dtype="<f8").tobytes()
        right_bytes = np.ascontiguousarray(right.cast(pl.Float64).fill_null(0.0).to_numpy(), dtype="<f8").tobytes()
        return left_bytes == right_bytes
    return left.equals(right)


def _ws_week_clim_max_abs(left: pl.Series, right: pl.Series) -> float:
    if left.dtype != right.dtype or not left.is_null().equals(right.is_null()):
        raise RuntimeError("ws_week_clim dtype or null pattern differs. Stage 1 was not trained.")
    paired = pl.DataFrame({"left": left, "right": right}).drop_nulls()
    if paired.height == 0:
        return 0.0
    return float((paired.get_column("left") - paired.get_column("right")).abs().max())


def _compare_prepared_file(current: Path, reference: Path) -> dict:
    from src.utils import _check_read

    _check_read(reference)
    left = pl.read_parquet(current)
    right = pl.read_parquet(reference)
    left = left.sort(_sort_keys(left))
    right = right.sort(_sort_keys(right))
    if left.height != right.height or list(left.columns) != list(right.columns):
        raise RuntimeError(
            f"{current.name} does not match {reference} in rows or columns. Stage 1 was not trained."
        )
    if [str(dtype) for dtype in left.dtypes] != [str(dtype) for dtype in right.dtypes]:
        raise RuntimeError(f"{current.name} dtypes differ from {reference}. Stage 1 was not trained.")
    report = {
        "rows": left.height,
        "columns_equal": True,
        "dtypes_equal": True,
        "null_pattern_equal": True,
        "bitwise_columns_except_ws_week_clim": True,
    }
    for name in left.columns:
        if not left.get_column(name).is_null().equals(right.get_column(name).is_null()):
            raise RuntimeError(f"{current.name} column {name} null pattern differs. Stage 1 was not trained.")
        if name == WAIVER_COLUMN:
            observed = _ws_week_clim_max_abs(left.get_column(name), right.get_column(name))
            report["ws_week_clim_max_abs"] = observed
            if observed > WAIVER_MAX_ABS:
                raise RuntimeError(
                    f"{current.name} ws_week_clim max abs diff {observed} exceeds {WAIVER_MAX_ABS}. "
                    "Stage 1 was not trained."
                )
            continue
        if not _series_bitwise_equal(left.get_column(name), right.get_column(name)):
            raise RuntimeError(
                f"{current.name} column {name} is not bitwise equal. Stage 1 was not trained."
            )
    if WAIVER_COLUMN not in left.columns:
        raise RuntimeError(f"{current.name} has no ws_week_clim column. Stage 1 was not trained.")
    return report


def _parent_prepared_hash_matches(parent_id: str, stored: dict) -> bool:
    from src.utils import _check_read

    parent_prepared = REPO_ROOT / "experiments" / parent_id / "results" / "prepared"
    for name, entry in stored.get("prepared", {}).items():
        path = parent_prepared / name
        _check_read(path)
        digest = prepared_digest(path)
        if digest["sha256"] != entry["sha256"]:
            return False
    return True


def _exp07_identity_lines() -> list[str]:
    from src.utils import _check_read

    path = REPO_ROOT / EXP07_LOG
    _check_read(path)
    text = path.read_text(encoding="utf-8")
    found: list[str] = []
    for pattern in _EXP07_LOG_LINE:
        matches = [line for line in text.splitlines() if pattern.fullmatch(line)]
        if not matches:
            raise RuntimeError("exp_07 prediction-identity log lines were not found. Stage 1 was not trained.")
        found.extend(matches)
    return found


def _require_prepared_waiver(source_fp: dict, current_fp: dict, parent_id: str) -> dict:
    if _fingerprint_body(source_fp) != _fingerprint_body(current_fp):
        raise RuntimeError(
            "Fingerprint fields other than prepared-file hashes differ. "
            "The waiver does not apply. Stage 1 was not trained. "
            + _fingerprint_mismatch(source_fp, current_fp)
        )
    compared = {}
    parent_prepared = REPO_ROOT / "experiments" / parent_id / "results" / "prepared"
    for name in PREPARED_FILES:
        compared[name] = _compare_prepared_file(PREP_DIR / name, parent_prepared / name)
    parent_matches = _parent_prepared_hash_matches(parent_id, source_fp)
    record = {
        "prepared_hash_waiver": True,
        "waiver_reason": (
            "Prepared-file content hashes differ. Every other fingerprint field matches. "
            "Against the scientific parent's prepared files, only ws_week_clim is not bitwise equal, "
            "and its max abs diff is within 1e-12."
        ),
        "waiver_tolerance_max_abs": WAIVER_MAX_ABS,
        "waiver_column": WAIVER_COLUMN,
        "prepared_vs_scientific_parent": compared,
        "scientific_parent_prepared_matches_stored_fingerprint": parent_matches,
    }
    if source_fp.get("sha256") == EXP07_FINGERPRINT:
        record["exp_07_prediction_identity_log"] = _exp07_identity_lines()
    return record


def _log_reused_model(source_id: str, cache: Path) -> None:
    import joblib

    from src.mlflow_tracking import log_regressor, stage_run

    payload = joblib.load(MODELS_DIR / "stage1_model.joblib")
    model = payload["model"] if isinstance(payload, dict) else payload
    report = cache / "model_report_stage1.json"
    with stage_run("stage1"):
        log_regressor(model, {"stage1_reused_from": source_id}, report)


def reuse_stage1(source_id: str) -> None:
    """Copy a verified stage-1 cache. Refuse when the fingerprint differs. Do not fit."""
    source = REPO_ROOT / "experiments" / source_id / "results" / "stage1_cache"
    fingerprint_path = source / "fingerprint.json"
    if not fingerprint_path.exists():
        raise RuntimeError(
            f"{source_id} has no stage1_cache. Refusing to train stage 1 as a fallback."
        )
    if CACHE_DIR.exists():
        shutil.rmtree(CACHE_DIR)
    checksums = _copy_new_mtime(source, CACHE_DIR)
    source_fp = json.loads((CACHE_DIR / "fingerprint.json").read_text(encoding="utf-8"))
    current_fp = build_fingerprint()
    from src.config import PARENT, STAGE1_PREPARED_HASH_WAIVER

    fingerprint_match = source_fp.get("sha256") == current_fp["sha256"]
    waiver = None
    if not fingerprint_match:
        if not STAGE1_PREPARED_HASH_WAIVER:
            raise RuntimeError(_fingerprint_mismatch(source_fp, current_fp))
        if not PARENT:
            raise RuntimeError("Stage-1 reuse requires a scientific parent. Stage 1 was not trained.")
        waiver = _require_prepared_waiver(source_fp, current_fp, PARENT)
    _install_cached_model(CACHE_DIR)
    _publish_cached_available(CACHE_DIR)
    source_diffs = _assert_reuse(source_id, CACHE_DIR)
    if not PARENT:
        raise RuntimeError("Stage-1 reuse requires a scientific parent. Stage 1 was not trained.")
    parent_diffs = _assert_scientific_parent(PARENT, CACHE_DIR)
    record = {
        "scientific_parent": PARENT,
        "cache_source": source_id,
        "source_fingerprint": source_fp.get("sha256"),
        "current_fingerprint": current_fp["sha256"],
        "fingerprint_match": fingerprint_match,
        "prediction_max_abs_diff_vs_cache_source": source_diffs,
        "prediction_max_abs_diff_vs_scientific_parent": parent_diffs,
        "file_sha256": checksums,
    }
    if waiver is not None:
        record.update(waiver)
    (RESULTS_DIR / "stage1_reuse.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    _log_reused_model(source_id, CACHE_DIR)
    log.info(
        "reused stage 1 from cache %s parent %s fingerprint %s parent diffs %s",
        source_id,
        PARENT,
        source_fp.get("sha256"),
        parent_diffs,
    )


def _assignment_value(node: ast.AST, values: dict):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_assignment_value(node.operand, values)
    if isinstance(node, ast.List):
        return [_assignment_value(item, values) for item in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_assignment_value(item, values) for item in node.elts)
    if isinstance(node, ast.Dict):
        return {
            _assignment_value(key, values): _assignment_value(value, values)
            for key, value in zip(node.keys, node.values)
            if key is not None
        }
    if isinstance(node, ast.Name) and node.id in {"None", "True", "False"}:
        return {"None": None, "True": True, "False": False}[node.id]
    if isinstance(node, ast.Name) and node.id in values:
        return values[node.id]
    raise TypeError(ast.dump(node))


def _config_values(path: Path) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            name = node.target.id
            value = node.value
        else:
            continue
        try:
            values[name] = _assignment_value(value, values)
        except TypeError:
            continue
    return values


def _stage1_signature(values: dict) -> dict:
    params = dict(values.get("CATBOOST_PARAMS_STAGE1") or {})
    params.pop("verbose", None)
    return {
        "backend": values.get("STAGE1_BACKEND"),
        "monotone": values.get("STAGE1_MONOTONE"),
        "sample_weight": bool(values.get("STAGE1_SAMPLE_WEIGHT")),
        "apply_stage1_cap": bool(values.get("APPLY_STAGE1_CAP")),
        "params": params,
        "weight_low": values.get("STAGE1_WEIGHT_LOW_MS"),
        "weight_high": values.get("STAGE1_WEIGHT_HIGH_MS"),
        "weight_in": values.get("STAGE1_WEIGHT_IN_BAND"),
        "weight_out": values.get("STAGE1_WEIGHT_OUT_BAND"),
    }


def assert_parent_stage1_match(predicted: pl.DataFrame) -> None:
    """For a from-scratch stage 1 with the parent's stage-1 config and no parent cache, require diff 0.

    This is the exp_07 rebuild. A later step that changes depth or weights has a different signature
    and does not take this check. A parent that already has stage1_cache is reused instead.
    """
    from src.config import PARENT, STAGE1_REUSE_FROM
    from src.utils import _check_read

    if STAGE1_REUSE_FROM or not PARENT:
        return
    parent_root = REPO_ROOT / "experiments" / PARENT
    if (parent_root / "results" / "stage1_cache" / "fingerprint.json").exists():
        return
    parent_config = parent_root / "src" / f"config_{PARENT}.py"
    if not parent_config.exists():
        return
    _check_read(parent_config)
    from src.config import (
        APPLY_STAGE1_CAP,
        CATBOOST_PARAMS_STAGE1,
        STAGE1_BACKEND,
        STAGE1_MONOTONE,
        STAGE1_SAMPLE_WEIGHT,
        STAGE1_WEIGHT_HIGH_MS,
        STAGE1_WEIGHT_IN_BAND,
        STAGE1_WEIGHT_LOW_MS,
        STAGE1_WEIGHT_OUT_BAND,
    )

    current = _stage1_signature(
        {
            "STAGE1_BACKEND": STAGE1_BACKEND,
            "STAGE1_MONOTONE": STAGE1_MONOTONE,
            "STAGE1_SAMPLE_WEIGHT": STAGE1_SAMPLE_WEIGHT,
            "APPLY_STAGE1_CAP": APPLY_STAGE1_CAP,
            "CATBOOST_PARAMS_STAGE1": CATBOOST_PARAMS_STAGE1,
            "STAGE1_WEIGHT_LOW_MS": STAGE1_WEIGHT_LOW_MS,
            "STAGE1_WEIGHT_HIGH_MS": STAGE1_WEIGHT_HIGH_MS,
            "STAGE1_WEIGHT_IN_BAND": STAGE1_WEIGHT_IN_BAND,
            "STAGE1_WEIGHT_OUT_BAND": STAGE1_WEIGHT_OUT_BAND,
        }
    )
    parent_signature = _stage1_signature(_config_values(parent_config))
    if current != parent_signature:
        log.info("stage 1 config differs from %s; skipping the prediction identity check", PARENT)
        return
    child = predicted.with_columns(pl.col("turbine").cast(pl.Utf8).alias("turbine_id")).select(
        "timestamp", "turbine_id", pl.col("power_available").alias("power_pred")
    )
    for name in PREDICTION_FILES:
        reference = parent_root / "results" / name
        if not reference.exists():
            raise RuntimeError(
                f"{PARENT} has no stage1_cache and no {name}. Cannot verify the stage-1 rebuild."
            )
        _check_read(reference)
        ref = pl.read_parquet(reference).with_columns(pl.col("turbine_id").cast(pl.Utf8))
        joined = ref.select("timestamp", "turbine_id", pl.col("power_pred").alias("parent")).join(
            child.rename({"power_pred": "child"}),
            on=["timestamp", "turbine_id"],
            how="left",
        )
        missing = int(joined.get_column("child").null_count())
        if joined.height != ref.height or missing:
            raise RuntimeError(
                f"{name}: joined {joined.height} of {ref.height} parent rows, missing predictions {missing}"
            )
        delta = (joined.get_column("parent") - joined.get_column("child")).abs()
        worst = float(delta.max()) if delta.len() else 0.0
        log.info("%s max abs diff vs %s = %s", name, PARENT, worst)
        if worst != 0.0:
            raise RuntimeError(
                f"Stage-1 rebuild does not match {PARENT} {name}. Max abs diff {worst}. "
                "Stop. Do not accept this run."
            )
