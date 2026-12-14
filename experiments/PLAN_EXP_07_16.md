# Plan: ladder v2 exp_07 … exp_16

Parent rule from 2026-12-13: after a finished experiment, write `RULE_STATUS` from the 0.15 kW rule and stop. The parent of the next step changes only when the user says so. The rule is the reported status, not an automatic gate. This supersedes the sentence below that says `NO_MEANINGFUL_DIFFERENCE` continues without asking. The numbering from exp_10 onward in this file is replaced by the unapplied ladder in `PLAN_TUNE_S2.md`.

Phase A only. This revision applies the seven approved amendments below. No experiment code, no runs, no `ladder_state.json` edit, no commit, until this revision is approved.

Approved in this revision:

1. MLflow and models (§4). Tracking matches exp_03–exp_06: one shared store, experiment `kelmarsh_wind`.
2. Stage-1 reuse also copies `stage1_model.joblib` and `stage1_model.cbm` into the experiment's own `models/`.
3. Prepared-file fingerprint is row count plus a column-value hash, not the parquet file bytes.
4. Phase B copies the v1 `results/ladder_state.json` into `archive/ladder_v1_expanded/` before writing the v2 file.
5. `NO_MEANINGFUL_DIFFERENCE` is not accepted. The ladder continues from the last accepted experiment. It does not stop to ask.
6. exp_13 is option A: reuse, max abs diff 0 on the uncalibrated copy, then calibrate. Final stage-1 metrics are expected to differ.
7. exp_14 keeps `STAGE1_WEIGHT_COL = "wind_speed"`. That column is target-time wind speed. The band stays [6, 10).

## 1. State that was read

`results/ladder_state.json` is still the v1 file: `current` / `parent` / `last_accepted` = `e07`, validation delivered MAE 37.5285. It is not the parent of exp_07. Do not copy it into a v2 config.

No `decision.json` exists for exp_01–exp_06. The statuses below are the selection rule applied to `metrics.json`, not a `compare_to_parent.py` result.

| Experiment | Val delivered MAE | Test delivered MAE | Rule result |
| --- | ---: | ---: | --- |
| exp_04 | 36.6723 | 35.0070 | Best accepted. CatBoost RMSE / RMSE, stage-1 depth 6, monotone off, ratio 1.25, cap off, no classifier |
| exp_05 | 37.2380 | 35.2090 | REJECTED. Validation is 0.5657 kW worse than exp_04 |
| exp_06 | 36.7865 | 35.3352 | NO_MEANINGFUL_DIFFERENCE. Validation is 0.1142 kW worse than exp_04, inside 0.15 |

Parent of exp_07 is exp_04. exp_06 is not a parent.

Open note, not a blocker for these CatBoost steps: exp_01–exp_03 missed their recorded references by up to 0.0866 kW (exp_02 validation). Those runs used LightGBM.

After this revision is approved, and before any exp_07 run, Phase B copies the current v1 `results/ladder_state.json` to `archive/ladder_v1_expanded/ladder_state.json`. That archive path does not exist yet. The copy is a byte copy of the live file. It is bookkeeping, not an experiment read, so the archive guard is not involved. If the destination already exists, stop and do not overwrite it. Then replace `results/ladder_state.json` with:

- `ladder`: `v2`
- `last_accepted` and `parent`: `exp_04`
- `current`: `exp_06`
- `status`: `NO_MEANINGFUL_DIFFERENCE`
- `val_delivered_mae`: 36.7865
- `test_delivered_mae`: 35.3352
- `val_delta_vs_parent_kw`: +0.1142 (worse)
- `next`: `exp_07`
- note that exp_05 is REJECTED, exp_06 is not a parent, and the LightGBM reference misses stay open

That write is not part of Phase A.

## 2. Rules that stay

Shared with exp_04, unchanged unless a later accepted step changes them: expanded split (train all turbines 2016–2022, validation all turbines 2023, test turbine 2 2024), seed 42, CatBoost thread count 8, 5 chronological timestamp OOF folds, delivered = `clip(stage1 × correction, 0, 2150)`, correction clip `[0, RATIO_MAX]`, `RATIO_MAX` 1.25, `APPLY_STAGE1_CAP` false, both backends CatBoost.

Selection is validation delivered MAE only.

| Status | Rule |
| --- | --- |
| ACCEPTED | Validation MAE at least 0.15 kW better than the parent, and not INCONSISTENT |
| NO_MEANINGFUL_DIFFERENCE | Validation change within 0.15 kW. Not accepted. Record it and continue. Parent stays the last accepted experiment |
| REJECTED | Validation worse by more than 0.15 kW. Parent unchanged |
| INCONSISTENT | Validation improves, but test delivered MAE is more than 0.1 kW worse, or stopped-only or derated-only test MAE is more than 10% worse. Do not accept. Stop and ask |

A rejected or `NO_MEANINGFUL_DIFFERENCE` run never becomes the parent. The next step uses the last accepted experiment. A later step that needs a feature the parent does not have still stops and asks. That is the exp_10, exp_11, and exp_12 dependency below, not the `NO_MEANINGFUL_DIFFERENCE` rule itself.

exp_16 has one extra bar: if exp_15 is ACCEPTED, exp_16 must beat exp_15 by at least 0.15 kW. If exp_15 is not accepted, that extra bar does not apply, and exp_16's parent is the last accepted experiment before exp_15.

There is no 0.01 kW reference band on exp_07–exp_16. They have no recorded reference MAE. The stage-1 reuse checks below are separate and are exact.

The collapse guard stays in `modelling_s1.py` and runs on every fresh stage-1 train: each OOF fold's held-out max must be at least 1000 kW, the full series must not be flat, high-wind (`>= 12.5` m/s) prediction max must be at least 1900 kW, and normal-row validation MAE must be at most 1.5× the parent's `val.stage1_normal_production.mae`. None of exp_07–exp_16 sets stage-1 loss to Quantile. The checks still run whenever stage 1 is trained (exp_07 rebuild, exp_08, exp_14). A reuse path skips the fit, so it does not re-run them; the source cache comes from a run that already passed them.

After each successful exp_07–exp_16 run, update `results_experiments.ipynb` before the next id is launched. A successful run is one that finished and wrote `results/metrics.json`, including `REJECTED` and `NO_MEANINGFUL_DIFFERENCE`. A collapse that stops before `metrics.json` does not update the notebook. The update adds that id to the comparison table, re-executes the table so the saved output includes the new column, and adds a section in the same shape as exp_00–exp_06: description, acceptance, results, pros, cons, files, status, next step. Every number in that section comes from that run's `metrics.json`. The final-solution section names the last accepted parent, so it changes only when a run is accepted.

## 3. What exp_04 has on disk

Checked 11 Dec 2026. There is no `experiments/exp_04/results/stage1_cache/`.

These files do exist, and cleanup has not deleted them because `decision.json` is missing:

- `results/prepared/power_available_raw.parquet` — full-series stage-1 predictions (OOF on train timestamps, final model after the training cut)
- `results/prepared/power_available.parquet`
- `results/prepared/stage1_train.parquet`, `stage1_val.parquet`, `stage1_test.parquet`, `features.parquet`
- `results/stage1_val_predictions.parquet`, `results/stage1_test_predictions.parquet`
- `models/stage1_model.joblib`, `models/stage1_model.cbm` (final model only)

The five OOF fold models are not saved. Only their predictions are in `power_available_raw.parquet`.

exp_04 stage-1 fit: OOF 2386.9 s + final 1185.5 s = 59.5 min. Stage-2 fit 1334.7 s = 22.2 min. Wall clock used below: 83.8 min. exp_05 wall 139.1 min (stage-1 fit 99.9 min, monotone). exp_06 wall 144.4 min (stage-1 Quantile fit 128.8 min, stage-2 RMSE 13.6 min).

exp_04 stage-1 metrics, the numbers a faithful rebuild must report:

| Split | MAE | RMSE | Bias |
| --- | ---: | ---: | ---: |
| val `stage1_power` | 41.4703 | 58.6198 | 6.4594 |
| test `stage1_power` | 46.4258 | 64.8709 | 27.8895 |

`modelling_s1.py`, `features_engineering_s1.py`, `data_splitting_s1.py`, `data_preprocessing.py`, and `utils.py` in exp_04 are byte-identical to the current template. That stops being true once Phase B edits the template.

Do not write `decision.json` for exp_04, and do not run cleanup on exp_04, before the exp_07 prediction comparison has read `stage1_val_predictions.parquet` and `stage1_test_predictions.parquet`. Cleanup deletes `results/prepared` and would remove the OOF file. The val/test prediction files sit in `results/` and would survive cleanup, but the OOF file would not.

## 4. MLflow and models

exp_07–exp_16 track runs the same way exp_03–exp_06 do. `mlflow_tracking.py` already points there, and these experiments do not override it:

- Tracking database: `experiments/mlflow/mlflow.db`
- Artifact directory: `experiments/mlflow/` (the same folder as the database)
- MLflow experiment name: `kelmarsh_wind`
- Run name: the ladder id (`exp_07`, `exp_08`, …)
- UI: `tools/mlflow_ui.ps1`, which opens that database. A finished run appears with exp_03–exp_06 without a second server

`main` still wraps the pipeline in one parent run. A real stage-1 fit and the stage-2 fit each open a nested run and log the model, as exp_04 does. A reused stage 1 does not fit. It still opens the nested stage-1 run and logs the copied model and `model_report_stage1.json` into the shared store, so the UI shows a stage-1 child for that id.

No exp_07–exp_16 run writes `experiments/exp_nn/mlflow_artifacts/mlflow.db`. That redirect exists only in exp_00. The local databases under exp_01 and exp_02 are leftovers from before the shared store. They are not the pattern for this ladder.

The models the pipeline loads stay in the experiment's own `models/` (`stage1_model.joblib`, `stage1_model.cbm`, and the stage-2 and classifier files that step trains). MLflow's logged model under `experiments/mlflow/<run-id>/` is the UI copy. On reuse, after `archive_previous_run()` has cleared this experiment's `models/`, copy `stage1_model.joblib` and `stage1_model.cbm` from this experiment's `results/stage1_cache/` into `models/`. The cross-experiment read is still only the source cache. Copy with a new mtime so the stale-joblib check accepts the files. Stage-2 and classifier models are trained in this experiment and are not copied from the parent.

## 5. Template changes

The live `config_template.py` is not the exp_04 config. Copying it unchanged into exp_07 would turn on several things at once: `APPLY_STAGE1_CAP` true, monotone on `ws_capped`, `USE_OUTAGE_CLF` true, `STAGE2_EXTRA_FEATURES = ["p_stopped_or_derated_next"]`, stage-1 depth 5, stage-2 loss `Quantile:alpha=0.5`. That is not one change against exp_04.

Phase B sets the template's modelling defaults to the accepted exp_04 config, then adds the cache machinery. exp_00–exp_06 are not regenerated.

New template defaults that differ from today's `config_template.py`:

| Key | Today | New template |
| --- | --- | --- |
| `APPLY_STAGE1_CAP` | True | False |
| `STAGE1_MONOTONE` | `{"ws_capped": 1}` | None |
| `USE_OUTAGE_CLF` | True | False |
| `STAGE2_EXTRA_FEATURES` | `["p_stopped_or_derated_next"]` | `[]` |
| `CATBOOST_PARAMS_STAGE1["depth"]` | 5 | 6 |
| `CATBOOST_PARAMS_STAGE2["loss_function"]` | `Quantile:alpha=0.5` | `RMSE` |
| `STAGE1_REUSE_FROM` | absent | None |

Unchanged defaults that already match exp_04: both backends `catboost`, stage-1 loss RMSE, stage-2 depth 6, `RATIO_MAX` 1.25, `STAGE1_SAMPLE_WEIGHT` false, `USE_STAGE1_CALIBRATOR` false, `GATED_CORRECTION` false, `NESO_PRESET` `"none"`, `OUTAGE_MODE` `"binary"`, seed 42, thread count 8.

Code changes, all in the template, then copied into exp_07–exp_16:

1. **Cache write**, at the end of a real stage-1 fit in `modelling_s1.py`. Write `results/stage1_cache/`:
   - `power_available_raw.parquet` (OOF train rows and final-model rows)
   - `stage1_val_predictions.parquet`
   - `stage1_test_predictions.parquet`
   - `stage1_model.joblib` and `stage1_model.cbm` (the final model; fold models are not produced today and are not added)
   - `fingerprint.json`
   - `model_report_stage1.json`
2. **`cleanup_run()`** keeps `results/stage1_cache/`. It still deletes `results/prepared`, `results/_previous`, and `__pycache__`. The cache is already outside `prepared`; the keep is explicit so a later cleanup cannot take it.
3. **`STAGE1_REUSE_FROM`**. If it is an experiment id, `main` copies that experiment's `results/stage1_cache/` into its own `results/stage1_cache/` before stage-1 training, writes `results/stage1_reuse.json` (source id, both fingerprints, SHA-256 of each copied file), copies the two stage-1 model files into `models/` (§4), skips the stage-1 fit, and publishes `power_available` from the copy. `archive_previous_run()` still runs first and only moves this experiment's own `models/` and `results/`.
4. **Fingerprint**. `fingerprint.json` stores the fields and `sha256`, the SHA-256 of their canonical JSON (sorted keys, no whitespace). Fields: stage-1 backend, the stage-1 param dict (loss, depth, and the rest of `CATBOOST_PARAMS_STAGE1`), monotone dict, sample-weight flag and the four weight constants, `STAGE1_MODEL_FEATURES` in order, OOF scheme (`N_OOF_FOLDS` and chronological timestamp bins), seed, `thread_count` 8 (added by `with_threads`, not inside the param dict), split (`EXCLUDE_YEARS`, `EXCLUDE_TRAIN`, `EXCLUDE_TEST`, train end, val end), `library_versions()`, the prepared-file content digests below, SHA-256 of each stage-1 source module.
5. **Prepared-file content digests**. There is no `data/prep` directory. `PREP_DIR` is `results/prepared`. Digest the files the fit actually reads: `stage1_train.parquet`, `stage1_val.parquet`, `features.parquet`. Do not hash the parquet file bytes. For each file, sort by `timestamp` then `turbine_id` (or `turbine` when that is the id column) and record the row count. For each column, in stored column order, SHA-256 the values in that row order: a null is one fixed token, a float is its IEEE-754 bytes, and every other value is UTF-8. The file digest is the SHA-256 of the row count, the column names, and those per-column digests. `fingerprint.json` stores the row count, the column names, and the file digest.
6. **Source-module hashes**. `modelling_s1.py`, `features_engineering_s1.py`, `data_splitting_s1.py`, `data_preprocessing.py`. Do not hash `config_*.py`; the stage-1 knobs are already fields. Hashing the config file would make a stage-2-only change look like a stage-1 change.
7. **Read guard**. The only new cross-experiment read is the source `results/stage1_cache/` directory (parquet, joblib, cbm, json). It is listed in `files_read.txt`. The archive refusal stays. Every other experiment path stays refused. Copy with a new mtime (`shutil.copy`, not `copy2`). `copy2` would keep the source mtime and the existing stale-joblib check would refuse the copy.
8. **Refuse**. If `STAGE1_REUSE_FROM` is set and either fingerprint differs, stop before stage 2. Do not train stage 1 as a fallback.
9. **After reuse**. Assert validation and test `stage1_power` MAE, RMSE, and bias equal the source `metrics.json` exactly. Also require max absolute difference 0 between the copied val/test prediction column and the source prediction files. The metrics are rounded to 4 d.p.; the file check is the stricter one and matches the exp_07 rebuild bar.
10. **exp_07 rebuild exception**. exp_04 has no cache, so this one run may also read exp_04's `results/stage1_val_predictions.parquet` and `results/stage1_test_predictions.parquet`. That read is listed in exp_07's `files_read.txt`. It is not a general cross-experiment permission. The existing parent `metrics.json` read in the 1.5× check stays; it is JSON, not a model file.

`main_template.py` calls the reuse step instead of `run_model_stage1()` when the key is set. Preprocessing, stage-1 features, and the stage-1 split still run, so the prepared-file hash can be compared with the source fingerprint. Those steps do not fit a model.

## 6. Checker

`tools/check_experiment_consistency.py` today diffs every experiment against the live template. After the template changes, that would mark exp_00–exp_06 as drifted.

Phase B freezes today's `experiments/_template/src` (the bytes exp_04 matches) before editing it. The checker then:

- exp_00–exp_06: diff against that frozen tree. They stay as run. The known exp_03 docstring diff stays a failure and is not edited.
- exp_07–exp_16: diff against the new live template. The only allowed content diff is `config_exp_XX.py`.

`train_config.json` for exp_01–exp_06 has `git_commit` and no template content hash. exp_04's commit is `7592ebdf79547ca4306a580960a5a74c7f7304f0`. The working tree is dirty, so that commit is not used as the freeze. The freeze is a content copy taken in Phase B before the edit. New runs record `template_sha256` (hash of the template `src` tree they were copied from) in `train_config.json`.

`tools/experiment_specs.py` and `tools/check_parent_config.py` gain exp_07–exp_16. Declared change against the parent is only the keys in §7, plus `EXPERIMENT_ID` and `PARENT`. `STAGE1_REUSE_FROM` is an allowed extra key: it points at a cache, it is not a modelling change.

## 7. Steps

Each row is one change against the last accepted parent. `STAGE1_REUSE_FROM` on the "if accepted so far" path is shown in parentheses. If an earlier step is rejected or `NO_MEANINGFUL_DIFFERENCE`, later ids drop that change and the reuse source becomes the last accepted experiment whose stage-1 fingerprint matches. `INCONSISTENT` still stops the ladder before the next id.

| Id | Parent | Single change | Stage 1 | Why |
| --- | --- | --- | --- | --- |
| exp_07 | exp_04 | Stage-2 loss RMSE → `Quantile:alpha=0.5`. Depth stays 6 | `STAGE1_REUSE_FROM = None` | exp_04 has no cache. Train stage 1. Max abs diff vs exp_04 val/test predictions must be 0. Then write the cache |
| exp_08 | best accepted of exp_04 / exp_07 | Stage-1 depth 6 → 5 | None | Depth is a fingerprint field |
| exp_09 | last accepted | Binary stopped-or-derated classifier: `USE_OUTAGE_CLF` true, `OUTAGE_MODE` `"binary"` | Parent cache | Classifier runs at step 8 and writes `p_stopped_or_derated_next` onto stage-2 files |
| exp_10 | last accepted | Extra derate classifier: `OUTAGE_MODE` `"derate_extra"` | Parent cache | `derate_classifier.py` adds `p_derated_next` beside the binary column. Stop and ask if exp_09 was not accepted: "extra" has no binary model to sit beside |
| exp_11 | last accepted | Multiclass replaces the binary one: `OUTAGE_MODE` `"multiclass"` | Parent cache | Replaces `p_stopped_or_derated_next` with `p_normal_next`, `p_stopped_next`, `p_derated_next`. Stop and ask if the parent has no binary classifier |
| exp_12 | last accepted | `GATED_CORRECTION` true | Parent cache, only if the check in §8 still holds | Two stage-2 models. See the stop below |
| exp_13 | last accepted | `USE_STAGE1_CALIBRATOR` true | Option A (§8). Reuse, then calibrate | The calibrator rewrites published `power_available`. Final stage-1 metrics differ from the source |
| exp_14 | last accepted | `STAGE1_SAMPLE_WEIGHT` true | None | Weights change the stage-1 fit. Weight 2 on target-time `wind_speed` in [6, 10), weight 1 outside. See §9 |
| exp_15 | last accepted | `NESO_PRESET` `"none"` → `"small"` | Parent cache | NESO is joined in `features_engineering_s2` only |
| exp_16 | last accepted | `NESO_PRESET` `"small"` → `"full"`, or `"none"` → `"full"` if exp_15 was not accepted | Parent cache | Must beat an accepted exp_15 by ≥ 0.15 kW |

exp_12 stop: `gated_stage2.py` requires the binary classifier file and `p_stopped_or_derated_next`. The normal branch uses `CATBOOST_PARAMS_STAGE2` (the parent's stage-2 loss, not a hardcoded Quantile), and the abnormal branch uses RMSE. If exp_11 was accepted, the binary column is gone and this code cannot run. Stop and ask before exp_12 in that case. Do not retarget the gate onto the three multiclass columns inside this step; that would be a second change.

### Config diff from the new template

On the path where every previous step is accepted. A rejected step is left out of every later config.

| Id | Keys that differ from the new template, besides id and parent |
| --- | --- |
| exp_07 | stage-2 `loss_function` = `Quantile:alpha=0.5`. `STAGE1_REUSE_FROM` None |
| exp_08 | exp_07, plus stage-1 `depth` 5. `STAGE1_REUSE_FROM` None. Parent exp_07 |
| exp_09 | exp_08, plus `USE_OUTAGE_CLF` true. `STAGE1_REUSE_FROM` `"exp_08"` |
| exp_10 | exp_09, plus `OUTAGE_MODE` `"derate_extra"`. `STAGE1_REUSE_FROM` `"exp_09"` |
| exp_11 | exp_10, plus `OUTAGE_MODE` `"multiclass"`. `STAGE1_REUSE_FROM` `"exp_10"` |
| exp_12 | exp_11, plus `GATED_CORRECTION` true. `STAGE1_REUSE_FROM` `"exp_11"`. Not launched if exp_11 was accepted, until you answer the stop |
| exp_13 | exp_12, plus `USE_STAGE1_CALIBRATOR` true. `STAGE1_REUSE_FROM` `"exp_12"` |
| exp_14 | exp_13, plus `STAGE1_SAMPLE_WEIGHT` true. `STAGE1_REUSE_FROM` None |
| exp_15 | exp_14, plus `NESO_PRESET` `"small"`. `STAGE1_REUSE_FROM` `"exp_14"` |
| exp_16 | exp_15, plus `NESO_PRESET` `"full"`. `STAGE1_REUSE_FROM` `"exp_15"` |

`STAGE1_REUSE_FROM` always names the parent when the fingerprints match, because the parent already holds a verified copy. It is None when this step's stage-1 fingerprint differs.

### Expected time

Figures are fit time from `model_report_stage1.json` / `model_report_stage2.json`, plus the wall clocks you gave. Classifier, calibrator, depth-5, and Quantile stage-2 durations have no v2 measurement. They are not given a fake minute value.

| Id | Expectation |
| --- | --- |
| exp_07 | Full stage-1 fit, about 59.5 min, plus a stage-2 fit. exp_04's stage-2 RMSE fit was 22.2 min and the wall clock was 83.8 min. Quantile stage 2 has not been timed. Plan on the same order as exp_04, not on exp_06's 144.4 min (that was a Quantile stage 1) |
| exp_08 | New stage-1 fit at depth 5, which has not been timed and should be shorter than 59.5 min, plus a full stage-2 fit (22.2 min if the parent stage 2 is still RMSE) |
| exp_09, exp_10, exp_11, exp_15 | Stage-1 fit skipped. Remaining wall time is preprocessing plus stage 2 (22.2 min at exp_04's RMSE depth 6) plus the classifier. The classifier is not in the v2 logs |
| exp_12 | Stage-1 fit skipped. Two stage-2 fits. The abnormal model is 1000 trees, depth 5, on the abnormal rows only |
| exp_13 | Stage-1 fit skipped, then a depth-4, 500-tree residual model, then stage 2. The residual fit has no v2 timing |
| exp_14 | Full stage-1 retrain. If the parent is still depth 6, the same order as exp_04 (83.8 min). Depth 5 is untimed |
| exp_16 | Same shape as exp_15. More NESO columns can make stage 2 slower; that difference is not measured |

### Files read

Every step reads `data/raw` and its own `results/prepared`. exp_07 also reads exp_04 `results/stage1_val_predictions.parquet` and `results/stage1_test_predictions.parquet`. From exp_09 onward, a reuse step reads only the source experiment's `results/stage1_cache/`. The 1.5× guard reads the parent `results/metrics.json` when stage 1 is trained. NESO steps also read `data/raw/demanddata_2016.csv` … `demanddata_2024.csv`. All nine files are present.

### Risks

- CatBoost with `thread_count` 8 and seed 42 is not proven here to be bitwise identical across a second fit. The exp_07 bar is max abs diff 0. If it is not 0, stop, report the max, and do not accept exp_07. Do not widen the bar in the run. exp_01–exp_03 already showed a library can miss a previous run by up to 0.09 kW; those were LightGBM, and this check is stricter.
- exp_04's prepared OOF exists only because cleanup never ran. A `decision.json` plus cleanup before the comparison deletes it. The val/test prediction files used for the diff 0 check are outside `prepared`.
- exp_10, exp_11, and exp_12 depend on an accepted classifier. The code stops itself on exp_12 if the binary model file is missing. The plan stops earlier and asks.
- exp_13 final stage-1 metrics will not equal the source. The gate is the uncalibrated copy (§8).
- Template default alignment changes a future copy of the template. It does not rewrite exp_00–exp_06.

## 8. Stage-2-only check, done in the current code

`STAGE1_MODEL_FEATURES` is weather and calendar only (29 names, `ws_capped` at index 7). It has no NESO column and no classifier probability.

NESO: `features_engineering_s2.run` joins `power_available`, builds origin features, then calls `attach_demand_features` only when `active_neso_features()` is non-empty. That is after stage 1. `neso_demand.py` documents the join as stage 2.

Classifiers: `main_template._run_classifiers` is step 8, after the stage-2 split. `outage_classifier.py` writes `p_stopped_or_derated_next` onto the stage-2 files. `derate_classifier.py` adds `p_derated_next` beside it. `multiclass_outage_classifier.py` replaces the binary column with the three probabilities. They read `power_available` to build labels. They do not fit stage 1.

Gated stage 2: `modelling_s2.run` delegates to `gated_stage2.run` when `GATED_CORRECTION` is true. That fits two stage-2 models and blends them with `p_stopped_or_derated_next`. It does not fit stage 1.

Therefore exp_12, exp_15, and exp_16 may reuse stage 1, provided the parent's fingerprint matches and, for exp_12, the parent still has the binary classifier. exp_12 is marked reuse on that condition. If exp_11 was accepted, do not launch exp_12 until you say how the gate should see the multiclass columns.

exp_13 is option A, approved. `main_template.run_model_chain` runs `residual_calibrator` after stage 1 and before stage-2 features. The calibrator sets `power_available` to `clip(power_available + residual, 0, 2150)` and stage 2 builds its target from that column.

- `STAGE1_REUSE_FROM` is the parent. The stage-1 model files are copied into `models/` with the cache.
- The uncalibrated copy must match the source predictions with max abs diff 0. That check is written in `stage1_reuse.json` before the calibrator runs.
- The calibrator then publishes a new series. `metrics.json` stage-1 metrics are the calibrated ones and are expected to differ.
- Do not assert that the final `metrics.json` stage-1 block equals the source.

## 9. Sample weights

`stage1_sample_weights` uses `STAGE1_WEIGHT_COL = "wind_speed"` on the stage-1 training row. That column is target-time wind speed: in `features_engineering_s1.py` it is `ws` at the same timestamp as the power target. The in-band test is `6.0 <= wind_speed < 10.0`, weight 2 inside and 1 outside.

exp_14 turns the flag on and does not change the column or the edges. It is not `ws_lag1`, and it is not the stage-2 forecast-origin shift. Changing either would be a second change. `README_EXPERIMENTS.md` is not edited for this wording in Phase B.

## 10. Not verified, and not done in Phase A

- Whether a second CatBoost fit of exp_04's stage 1 matches the saved predictions with max abs diff 0. The files needed for that comparison are on disk. The fit was not run.
- `git_commit` `7592ebdf` was not checked out. The freeze will be the current template bytes, which match exp_04's stage-1 modules today.
- Classifier and NESO wall times on this split.
- `compare_to_parent.py` was not run for exp_06. The NO_MEANINGFUL_DIFFERENCE label is the 0.15 kW rule on the two MAE values.

Phase B, after this revision is approved: freeze the template, edit it, add specs, archive the v1 ladder state and write the v2 file as in §1, generate exp_07 only, show the consistency and parent-config diffs, and stop before training. After exp_07 finishes and writes `metrics.json`, update `results_experiments.ipynb` as in §2, then continue. `NO_MEANINGFUL_DIFFERENCE` continues with exp_08 parented on exp_04. `INCONSISTENT` stops and asks. exp_08 is not generated in that first Phase B step. The same notebook update follows every later successful run.
