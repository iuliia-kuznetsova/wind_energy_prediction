# Addendum: prepared-hash waiver for exp_09

Parent rule from 2026-12-13: after a finished experiment, write `RULE_STATUS` from the 0.15 kW rule and stop. The parent of the next step changes only when the user says so. The rule is the reported status, not an automatic gate.

Approved with four fixes, then applied. `experiments/exp_07/` and the frozen template folders stay unmodified. tune_s2 is not generated.

1. The exp_07 log check matches whole lines with `= 0\.0\s*$` and requires at least one match for each of the validation and test prediction files.
2. Parent prepared-file hashing in `_parent_prepared_hash_matches` goes through `_check_read`, so the read guard allows it and `files_read.txt` records it.
3. `_sort_keys` is `timestamp` plus `turbine_id`, or `timestamp` plus `turbine` on `features.parquet`. Those keys are unique on the exp_04 and exp_09 copies of `stage1_train.parquet`, `stage1_val.parquet`, and `features.parquet`.
4. When tune_s2 reuses a cache copied from exp_07, its config must set `STAGE1_PREPARED_HASH_WAIVER`. That study is not created here.

The failed run raised before any stage-1 fit:

`Stage-1 fingerprints differ. ... source 0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a current d000776169df21307ce0768970fc6f6824b6537a7a483d927116228a2cc9a29d. Different fields: prepared`

Row counts and column names of `stage1_train.parquet`, `stage1_val.parquet`, and `features.parquet` match that stored fingerprint. The only fingerprint field that differed was `prepared`. Against `experiments/exp_04/results/prepared/`, the same three files match on every column except `ws_week_clim`. That column's largest absolute gap is `1.7763568394002505e-15`, with no null-pattern mismatches (4,226 of 218,426 validation rows, 5,698 of 1,671,694 training rows, 22,464 of 2,839,104 feature rows). exp_04's own prepared files also fail the stored exp_07 content hashes. The fingerprint recipe stays as it is. Floats are not rounded before hashing.

## Why `ws_week_clim` is not bit-stable

`add_week_climatology` in `features_engineering_s1.py` reduces wind speed with `DataFrame.group_by(...).agg(pl.col("ws").sum())`, then sums those yearly sums again. Polars hash-aggregates that group in parallel. Float addition is not associative, so the same multiset of wind speeds can produce means that differ by one unit in the last place. `1.776e-15` is the float64 spacing around a value of magnitude 8. The module hash matched exp_07, and every other prepared column matched exp_04 byte for byte, including `wind_speed`, `week`, and the lag and rolling columns. Those rolling columns are sequential windows on a sorted turbine, so they do not share this reduction. `verify()` only checks the week-10 climatology to `1e-5`, which is why the feature step logged success.

The same class of reduction exists and is not covered by this waiver:

- Stage 1's hashed columns did not show it on this rebuild except `ws_week_clim`. The power-curve `group_by` in `data_preprocessing.py` is the same kind of float aggregate, but it did not move any hashed column between exp_04 and exp_09.
- Stage 2's `sum().over("timestamp")` of power, wind speed, and direction sine and cosine (`features_engineering_s2.py`) is an unordered float sum over the turbines at one timestamp. Those columns are not in the stage-1 fingerprint. A later rebuild can move `farm_wind_speed_mean` and `farm_power_others_total` by an ulp. This waiver does not relax that, and it does not change those expressions.

## Waiver

Reuse is allowed only when every condition below holds. Any failure raises, and stage 1 is not trained. The switch is `STAGE1_PREPARED_HASH_WAIVER`, default `False`, next to `STAGE1_REUSE_FROM`. It is an allowed config key, not a modelling change. It covers only the prepared-file content hashes. A difference in module hashes, stage-1 config, library versions, row counts, column names, or any other fingerprint field still refuses reuse with the waiver on.

1. Every fingerprint field other than those content hashes equals the stored fingerprint. Compared without the hashes: `backend`, `params`, `apply_stage1_cap`, `monotone`, `sample_weight`, `features`, `oof`, `seed`, `thread_count`, `split`, `library_versions`, `source_modules`, and for each prepared file `rows` and `columns`.
2. The rebuilt files are compared to `experiments/<PARENT>/results/prepared/` file by file. For exp_09, `PARENT` is exp_04. Same row count, column names, dtypes, and null pattern. Every column is bitwise equal except `ws_week_clim`. That column's max abs diff is at most `1e-12`. The observed max is recorded for each of the three files.
3. The checks already in `reuse_stage1` still run and still require max abs diff 0: copied validation and test predictions against the cache source's published files, and against the scientific parent's published files. MAE, RMSE, and bias from the copied predictions must equal the cache source's `metrics.json` `stage1_power` values.
4. `stage1_reuse.json` records the stored and current fingerprint hashes, `fingerprint_match` false, the waiver reason, the tolerance, every observed quantity from conditions 2 and 3, and that the parent's own prepared files do not match the stored content hashes. When the stored fingerprint hash is exp_07's `0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a`, it also copies these lines from `experiments/exp_07/logs/run_20261211T233820Z_exp_07.log`, read only:

```
[2026-12-12 01:16:01,554] [INFO] stage1_cache: stage1_val_predictions.parquet max abs diff vs exp_04 = 0.0
[2026-12-12 01:16:01,640] [INFO] stage1_cache: stage1_test_predictions.parquet max abs diff vs exp_04 = 0.0
```

If either line is absent, the run stops. The log file is not written.

5. The tolerance is a constant in `stage1_cache.py`, not a config value. The fingerprint function `prepared_digest` is unchanged.

## Code diff, not applied

`experiments/_template/src/config_template.py`:

```diff
 STAGE1_SAMPLE_WEIGHT = False
 STAGE1_REUSE_FROM: str | None = None
+STAGE1_PREPARED_HASH_WAIVER = False
 USE_STAGE1_CALIBRATOR = False
```

`tools/check_parent_config.py`:

```diff
-ALWAYS_ALLOWED = {"EXPERIMENT_ID", "PARENT", "STAGE1_REUSE_FROM", "TUNING_SOURCE", "TUNING_PARAMS_SHA256"}
+ALWAYS_ALLOWED = {"EXPERIMENT_ID", "PARENT", "STAGE1_REUSE_FROM", "STAGE1_PREPARED_HASH_WAIVER", "TUNING_SOURCE", "TUNING_PARAMS_SHA256"}
```

`tools/experiment_specs.py`, exp_09 assigns only:

```diff
             "STAGE1_REUSE_FROM": '"exp_07"',
+            "STAGE1_PREPARED_HASH_WAIVER": "True",
             "USE_OUTAGE_CLF": "True",
```

`experiments/exp_09/src/config_exp_09.py` gets the same `True` assignment. The declared modelling change stays `USE_OUTAGE_CLF`.

`experiments/_template/src/utils.py`, inside `_allowed_stage1_reuse_read`, after the parent prediction-file check:

```diff
     if PARENT:
         parent_results = (experiments / PARENT / "results").resolve()
         if path.parent == parent_results and path.name in prediction_names:
             return True
+        try:
+            from src.config import STAGE1_PREPARED_HASH_WAIVER
+        except ImportError:
+            STAGE1_PREPARED_HASH_WAIVER = False
+        prepared = parent_results / "prepared"
+        waiver_files = {"stage1_train.parquet", "stage1_val.parquet", "features.parquet"}
+        if STAGE1_PREPARED_HASH_WAIVER and path.parent == prepared and path.name in waiver_files:
+            return True
     return False
```

With the key off, those three parent parquets stay refused. No other parent file is added. exp_07's `.log` is not a parquet, so the existing guard already allows the read.

`experiments/_template/src/stage1_cache.py`. `prepared_digest`, `build_fingerprint`, and `write_stage1_cache` stay as they are. Insert the helpers below `_fingerprint_mismatch`, and replace the hash refusal inside `reuse_stage1`.

```python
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
```

In `reuse_stage1`, replace the direct raise:

```diff
     current_fp = build_fingerprint()
-    if source_fp.get("sha256") != current_fp["sha256"]:
-        raise RuntimeError(_fingerprint_mismatch(source_fp, current_fp))
+    from src.config import PARENT, STAGE1_PREPARED_HASH_WAIVER
+
+    fingerprint_match = source_fp.get("sha256") == current_fp["sha256"]
+    waiver = None
+    if not fingerprint_match:
+        if not STAGE1_PREPARED_HASH_WAIVER:
+            raise RuntimeError(_fingerprint_mismatch(source_fp, current_fp))
+        if not PARENT:
+            raise RuntimeError("Stage-1 reuse requires a scientific parent. Stage 1 was not trained.")
+        waiver = _require_prepared_waiver(source_fp, current_fp, PARENT)
     _install_cached_model(CACHE_DIR)
     _publish_cached_available(CACHE_DIR)
     source_diffs = _assert_reuse(source_id, CACHE_DIR)
-    from src.config import PARENT
-
     if not PARENT:
         raise RuntimeError("Stage-1 reuse requires a scientific parent. Stage 1 was not trained.")
     parent_diffs = _assert_scientific_parent(PARENT, CACHE_DIR)
     record = {
         "scientific_parent": PARENT,
         "cache_source": source_id,
         "source_fingerprint": source_fp.get("sha256"),
         "current_fingerprint": current_fp["sha256"],
+        "fingerprint_match": fingerprint_match,
         "prediction_max_abs_diff_vs_cache_source": source_diffs,
         "prediction_max_abs_diff_vs_scientific_parent": parent_diffs,
         "file_sha256": checksums,
     }
+    if waiver is not None:
+        record.update(waiver)
     (RESULTS_DIR / "stage1_reuse.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
```

`_assert_reuse` is unchanged, so the cache-source prediction diff and the MAE, RMSE, and bias comparison still refuse the run. `_assert_scientific_parent` is unchanged. Both run after the waiver column check and before `stage1_reuse.json` is written. A failure in either still skips stage 1.

## Where the same bytes go, after approval

The live template is the source. These stay untouched:

- `experiments/_template_frozen/src`, used for exp_00 through exp_06
- `experiments/_template_frozen_exp07/src`, used for exp_07
- everything under `experiments/exp_07/`

`stage1_cache.py` and `utils.py` are then copied byte for byte onto `experiments/exp_09/src/`, because that generated copy is what the run imports, and onto `experiments/tune_s1/src/`. The tune checker allows a content diff only in `config_tune_s1.py`, `main_tune_s1.py`, and `optuna_stage1.py`. After the copy, those two modules match the live template again. tune_s1 leaves `STAGE1_PREPARED_HASH_WAIVER` unset only if its config was generated before the key existed; the template default is false and tune_s1 does not set it, so the new branch does not run there. Its config file is already an allowed diff, and it does not need the key set.

A later retry of exp_09 goes through `archive_previous_run()`, which moves the current `results/` entries, including `prepared/` and `stage1_cache/`, into `results/_previous/<timestamp>/`. That is a move, not a deletion. This addendum does not run it.

## Later experiments

The key is not inherited. exp_10 and later specs do not set it, and generating them from the template leaves it false. They are not covered. Each one that reuses a cache copied from exp_07 will rebuild prepared files, hash them with the unchanged recipe, and stop on the same content-hash mismatch unless its own config sets the key.

tune_s2 is the same case. When it reuses a cache copied from exp_07, its config must set `STAGE1_PREPARED_HASH_WAIVER`. It is not generated now.

If a later id does set the key, its `stage1_reuse.json` records that run's stored and current hashes, `fingerprint_match` false, the tolerance, the per-file `ws_week_clim` max abs diff against its own scientific parent's prepared files, and the prediction diffs against its cache source and that parent. When the stored hash is still exp_07's, it also copies the two exp_07 log lines. It does not write into `experiments/exp_07/`.

## Time

Stage 1 is not fit. The exp_04 stage-1 OOF of 2386.9 s and the final fit of 1185.5 s are not part of this run. What remains is the classifier, which has no measurement on this ladder, and one stage-2 fit. exp_04 measured that stage-2 fit at 1334.7 s.
