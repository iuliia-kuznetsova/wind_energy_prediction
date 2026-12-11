# Ladder v2 — Phase 0 plan

**Status: waiting for approval. No moves, no deletions, no training, no tag, no push.**

Snapshot taken 2026-12-10 about 15:30 (local), while `experiments/e08/src/main_e08.py` was still running. Sizes for `e08` are a lower bound. Bytes below are from a full file walk. Displayed MB/GB use decimal units (1 MB = 1,000,000 bytes).

Current branch: `rerun/expanded-ladder` at commit `9aa676e`. The working tree is dirty. A tag of that commit does not contain the uncommitted files listed in §7.

Proposed branch, created only after approval: `rerun/ladder-v2` from that HEAD, with the uncommitted LightGBM fix committed first (see §7).

## 1. What this plan does

Phase 0 is this document only.

Phase 1, approved: tag `pre-archive`, archive and verify checksums, and stop before deleting the irreversible list. Then add the template changes, regenerate `exp_01`–`exp_06`, show consistency diffs, and wait again before any training.

Phase 2: run `exp_01` through `exp_06` one at a time. Stop and ask if exp_02, exp_03, or exp_04 is not `ACCEPTED`, or if exp_05 is not `REJECTED`. Also stop on `NO_MEANINGFUL_DIFFERENCE`, a reproducibility miss larger than 0.01 kW, or any guard failure. Do not start `exp_07` or later.

## 2. The six experiments

Shared rules for all six. Train from scratch on the expanded split (all turbines 2016–2022 / all turbines 2023 / turbine 2 in 2024). Seed 42. Five chronological timestamp OOF folds whenever stage 1 is trained. `APPLY_STAGE1_CAP=False`. No NESO, no classifier, no residual calibrator, no gated stage 2, no sample weights. `thread_count=8` / `n_jobs=8`. `lightgbm==4.7.0`. Final delivered power = clip(stage 1 × correction, 0, 2150) kW. Correction clip `[0, RATIO_MAX]`.

The template is the current production config (CatBoost RMSE depth-5 monotone stage 1, Quantile depth-6 stage 2, binary classifier, cap on, ratio 1.25). Every new config departs from that. The **one-change rule is against the parent experiment**, not against the template.

`CAP_RATIO_SWEEP=False` and `INHERIT_E01_WINNER=False` in all six. There is no A–D sweep and no `winning_preset.json`. `main_*.py` stays identical to the template. `--preset` remains in the CLI for later NESO sweeps. When `CAP_RATIO_SWEEP` is false, passing `--preset` raises an error before any training. See §5.

LightGBM `n_jobs=8` is not inside the `LIGHTGBM_PARAMS` literal. `config_template.py` adds `n_jobs=N_JOBS` when `PIN_THREADS` is true, and `train_config.json` records it. That stays.

Monotone `+1` is stored as `{"ws_capped": 1}`. Stage 1 feature index 7 is `ws_capped` in the current feature list (`turbine_id` is index 0). The run must log that index and abort if `ws_capped` is not at index 7.

### exp_01 — LightGBM / LightGBM, ratio 1.00 (old e01 preset A)

| | |
| --- | --- |
| Directory | `experiments/exp_01/` |
| Parent | none |
| Status if the run matches the reference | `BASELINE` |
| Single change vs parent | none (starts the ladder) |

Config relative to the template, which is the whole baseline:

| Setting | Value |
| --- | --- |
| `STAGE1_BACKEND`, `STAGE2_BACKEND` | `"lightgbm"` |
| `LIGHTGBM_PARAMS` | `n_estimators=120`, `learning_rate=0.05`, `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_samples=50`, `random_state=42`, `verbose=-1`, plus `n_jobs=8` |
| `STAGE1_MONOTONE` | `{"ws_capped": 1}` |
| `RATIO_MAX` | `1.00` |
| `APPLY_STAGE1_CAP` | `False` |
| `USE_OUTAGE_CLF` | `False` |
| `STAGE2_EXTRA_FEATURES` | `[]` |

Reference delivered MAE (recorded earlier, not re-measured in this plan): val **40.1583**, test **37.5541**. Tolerance 0.01 kW.

### exp_02 — ratio ceiling only (old e01 preset C)

Parent: `exp_01`. One change: `RATIO_MAX` `1.00` → `1.25`.

Reference: val **37.2744**, test **36.7167**.

### exp_03 — drop monotone (old e01b)

Parent: `exp_02`. One change: `STAGE1_MONOTONE` `{"ws_capped": 1}` → `None`.

Reference: val **37.0970**, test **36.6399**.

### exp_04 — LightGBM to CatBoost RMSE / RMSE (old e02)

Parent: `exp_03`. One change: both stages become CatBoost. No monotone (already off).

Both stages:

```
loss_function=RMSE, iterations=2000, learning_rate=0.03, depth=6,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100, thread_count=8
```

Early stopping uses the 2023 validation split and `use_best_model=True`.

Reference: val **36.6723**, test **35.0070**.

### exp_05 — stage 1 monotone only (old e03)

Parent: `exp_04`. One change: `STAGE1_MONOTONE = {"ws_capped": 1}`. Stage 2 stays RMSE depth 6.

Reference: val **37.2380**, test **35.2090**.

On the recorded numbers this is **worse** than exp_04 by 0.5657 kW on validation, so the expected decision is `REJECTED`. A rejected run does not become the parent. That expectation is not hardcoded into the run.

### exp_06 — stage 1 Quantile, no monotone (old e04, retested)

Parent: whatever `results/ladder_state.json` says is the best accepted experiment after exp_05. Expected value: `exp_04`. Read the file. Do not assume.

If the parent is `exp_04`, the only config change is stage 1 `loss_function` `RMSE` → `Quantile:alpha=0.5`. Depth stays 6. Monotone stays off. Stage 2 stays RMSE depth 6.

If the parent is `exp_05`, reaching “Quantile and no monotone” would also turn the monotone constraint off. That is two changes. Stop and ask before launching exp_06.

There is **no reference MAE**. The old E04 / e04 run used Quantile **with** monotone and collapsed (held-out max 408.5 kW). Do not copy that failure in as a target, and do not invent a number.

Collapse guard, in order:

1. During each fold, log `best_iteration` and the held-out prediction maximum. If the maximum is below 1000 kW, abort that fold. Do not finish OOF. Do not train stage 2. Status `REJECTED_COLLAPSED`.
2. If every fold stays above 1000 kW, still require the stage 1 prediction range to reach at least 1900 kW at the highest wind speeds, and stage 1 MAE on normal rows no worse than 1.5× the parent. Otherwise the same status, and stage 2 still does not run.

The 1000 kW fold abort is already in `modelling_s1.py`. The 1900 kW high-wind check and the 1.5× normal-row check are **not** implemented. They are a template change in Phase 1 (§5).

## 3. Decisions

Selection uses validation delivered MAE only. Test is reporting, plus the inconsistency check.

| Outcome | Rule |
| --- | --- |
| `BASELINE` | exp_01 only, after it matches its reference |
| `ACCEPTED` | validation MAE at least 0.15 kW better than the parent, and not `INCONSISTENT` |
| `NO_MEANINGFUL_DIFFERENCE` | validation change within 0.15 kW. Update the files, stop, ask |
| `INCONSISTENT` | validation improves, but test delivered MAE is more than 0.1 kW worse, or stopped-only or derated-only test MAE is more than 10% worse. Do not accept |
| `REJECTED` | validation is worse by more than 0.15 kW. Parent unchanged |
| `REJECTED_COLLAPSED` | exp_06 collapse guard. Parent unchanged |

Before the next run, stop and ask unless the decision is the one this ladder expects:

| Experiment | Required decision before continuing |
| --- | --- |
| exp_02 | `ACCEPTED` |
| exp_03 | `ACCEPTED` |
| exp_04 | `ACCEPTED` |
| exp_05 | `REJECTED` |

Any other status, including a rejection of exp_02, exp_03, or exp_04, stops the ladder. exp_06 is not launched until exp_05 has been rejected and the parent in `ladder_state.json` is still exp_04.

A miss of the 0.01 kW reference band on exp_01–exp_05 is not one of these modelling decisions. Stop, report the difference and the likely cause (code, threads, library version, config). Do not accept it and do not overwrite the reference numbers.

`compare_to_parent.py` writes `bootstrap.json` and `decision.json` from parent and child `results/` only. Weekly-block bootstrap, 1000 resamples, seed 42. It never trains. exp_01 skips it.

`results/ladder_state.json` is updated after each finished run: current id, parent (last accepted), status, val/test delivered MAE, next id.

## 4. Cleanup after each successful run

Template change, made before any `exp_*` folder is generated.

Add `cleanup_run()` in `experiments/_template/src/utils.py`. Call it at the end of `main_template.py` (and therefore every `main_exp_XX.py`).

| Switch | Behaviour |
| --- | --- |
| `CLEANUP_PREPARED=True` | default |
| `--keep-prepared` | skip cleanup for debugging |

Run cleanup only after the run has a recorded decision:

1. A normal finish needs `results/metrics.json`, `results/files_read.txt`, a `FINISHED` MLflow pipeline run, and `decision.json` from `compare_to_parent.py` (exp_01 has no parent, so that step is skipped).
2. A `REJECTED_COLLAPSED` finish needs `results/decision.json` only. `metrics.json` is not required, because OOF and stage 2 did not run. The pipeline writes that decision and then calls `cleanup_run()`. Cleanup still keeps logs, `train_config.json`, and `mlflow_artifacts/`.

A normal run’s decision is written by `compare_to_parent.py` after `main` returns. `main` therefore skips cleanup when `decision.json` is not there yet. Phase 2 runs `python experiments/exp_XX/src/main_exp_XX.py --cleanup-only` after the decision file exists.

If the run failed for any other reason, skip cleanup.

Before deleting, write `results/cleanup_manifest.json`: timestamp, and for each deleted path the size in bytes and a row count (parquet) or SHA-256 (other files).

Delete, inside that experiment only:

- `results/prepared/` (merged SCADA, features, splits, OOF, cache)
- `results/_previous/`
- caches and other temporary files under that experiment

Keep:

- `results/metrics.json`, `decision.json`, `bootstrap.json`, `train_config.json`, `files_read.txt`, `run_summary.md`, `cleanup_manifest.json`
- small plots
- `forecast_val.parquet`, `forecast_test.parquet`, `stage1_val_predictions.parquet`, `stage1_test_predictions.parquet` (`compare_to_parent.py` needs the forecasts)
- `models/`, `logs/`, `mlflow_artifacts/`

Never delete `data/raw/` or another experiment’s files. The next run must rebuild prepared data from `data/raw/` and must not read the deleted paths. `run_summary.md` states the bytes freed.

`evaluation.json` is a second copy of the metrics payload written today. `metrics.json` is the source of truth. Phase 1 leaves the extra write in place so old readers do not break. Decisions read `metrics.json` only.

## 5. Template changes required before generating the six

These are the only template edits proposed. After them, regenerate all six from `_template` and run `tools/check_experiment_consistency.py`. Scripts must match the template except `config_exp_XX.py`. Show the diffs and wait before the first training run.

| Change | Why |
| --- | --- |
| `cleanup_run()` and `--keep-prepared` | §4, including the collapsed-run path that only requires `decision.json` |
| Archive-path guard | `utils.install_read_guard` and `tools/check_experiment_consistency.py` fail if any path under `archive/` appears in an experiment’s code or in `files_read.txt` |
| Parent-config check | `tools/check_parent_config.py` fails unless the effective config differs from the parent only in the declared keys: exp_02 `RATIO_MAX`; exp_03 `STAGE1_MONOTONE`; exp_04 `STAGE1_BACKEND`, `STAGE2_BACKEND`, stage 1 `depth`, stage 2 `loss_function`; exp_05 `STAGE1_MONOTONE`; exp_06 stage 1 `loss_function`. exp_01 has no parent. `EXPERIMENT_ID` and `PARENT` may differ. Run this before the consistency diffs are accepted |
| LightGBM categorical frames | Uncommitted working-tree fix. LightGBM 4.7 rejects string `turbine_id`. Without it, exp_01 cannot train. Commit this before the archive tag |
| exp_06 post-fold checks | High-wind stage 1 max ≥ 1900 kW, and normal-row stage 1 MAE ≤ 1.5× parent. The 1000 kW fold abort already exists |
| Print the MLflow tracking URI | At the start of each run, print `sqlite:///` plus the absolute path of the shared store `experiments/mlflow/mlflow.db`. The MLflow experiment name stays `kelmarsh_wind`. The run name is the ladder id |
| Validation MAE excluding turbine 4 | Add to `metrics.json`. `by_turbine`, `stage1_by_ws_bin` for bins `0-4`, `4-6`, `6-8`, `8-10`, `10-11`, `11-12.5`, `12.5-15`, `15-25`, and stopped-only / derated-only MAE are already produced. These diagnostics are reported and never used for the decision |
| `tools/mlflow_ui.sh [port]` | Opens the shared ladder store `experiments/mlflow/mlflow.db`. Default port 5000. An experiment id passed in the old form is ignored. This machine’s terminal is PowerShell, so `tools/mlflow_ui.ps1` takes the same arguments. Forward slashes in the URI |

Do not strip `--preset` from `main_template.py`. Later experiments still need it. In `main_template.py`, if `CAP_RATIO_SWEEP` is false and `--preset` was passed, raise before training. exp_01–exp_06 set `CAP_RATIO_SWEEP=False`. exp_06 `PARENT` is the placeholder `"exp_04"` before the consistency check. Phase 2 replaces that placeholder from `ladder_state.json` only if the parent is still exp_04. Otherwise it stops.

`tools/new_experiment.py` and `tools/experiment_specs.py` gain `exp_01`–`exp_06` and stop creating `e01`–`a3` when asked for the v2 ladder. Old specs can remain in the file, unused, or move with the archive. Proposed: leave the old specs in git history and replace `LADDER_ORDER` with the six new ids so `--all` cannot recreate the v1 folders.

## 6. File classification

`KEEP` means it stays where it is. `ARCHIVE` means `git mv` into `archive/`. `DELETE` means remove. Gitignored files cannot be recovered from a tag. Those are listed again in §6.4 and are not deleted until that list is explicitly approved.

### 6.1 Original-split experiments — ARCHIVE source, then drop the duplicate tree

`experiments/E01_*` … `E15_*` and `experiments/_archive/` have the **same byte size for every pair**. Phase 1 hash-compares them. If the hashes match, keep one copy and delete the other. If any file differs, keep both under `archive/original_split_E01_E15/` and record the difference. No large parquet was found in these folders.

| Path | Bytes | Size | Proposed action |
| --- | ---: | ---: | --- |
| `experiments/E01_two_stage_lightgbm/` | 552,844 | 0.6 MB | ARCHIVE, duplicate of `_archive/E01` |
| `experiments/E02_E03_catboost_rmse_monotone/` | 171,713 | 0.2 MB | ARCHIVE, duplicate of `_archive/E02_E03` |
| `experiments/E04_catboost_quantile_stage1/` | 82,109 | 0.1 MB | ARCHIVE, duplicate of `_archive/E04` |
| `experiments/E05_rmse_s1_quantile_s2/` | 135,847 | 0.1 MB | ARCHIVE, duplicate of `_archive/E05` |
| `experiments/E06_two_stage_basic_original_split/` | 139,821 | 0.1 MB | ARCHIVE, duplicate of `_archive/E06` |
| `experiments/E07_stop_derate_classifier/` | 293,203 | 0.3 MB | ARCHIVE, duplicate of `_archive/E07` |
| `experiments/E08_stage1_residual_calibration/` | 321,672 | 0.3 MB | ARCHIVE, duplicate of `_archive/E08` |
| `experiments/E09_neso_demand_features/` | 454,355 | 0.5 MB | ARCHIVE, duplicate of `_archive/E09` |
| `experiments/E10_gated_stop_derate_correction/` | 287,931 | 0.3 MB | ARCHIVE, duplicate of `_archive/E10` |
| `experiments/E11_stage1_sample_weighting/` | 219,502 | 0.2 MB | ARCHIVE, duplicate of `_archive/E11` |
| `experiments/E12_derate_classifier/` | 251,287 | 0.3 MB | ARCHIVE, duplicate of `_archive/E12` |
| `experiments/E13_multiclass_original_split/` | 266,445 | 0.3 MB | ARCHIVE, duplicate of `_archive/E13` |
| `experiments/E14_expanded_training_window/` | 230,477 | 0.2 MB | ARCHIVE, duplicate of `_archive/E14` |
| `experiments/E15_multiclass_expanded_split/` | 224,591 | 0.2 MB | ARCHIVE, duplicate of `_archive/E15` |
| `experiments/_archive/` | 3,631,797 | 3.6 MB | ARCHIVE to `archive/original_split_E01_E15/` |

Destination layout: `archive/original_split_E01_E15/<old_id>/` containing the source, READMEs, and any small metrics or plots. `archive/README.md` states the tree is read-only.

### 6.2 Expanded ladder v1 — ARCHIVE the audit trail, DELETE regenerable bulk

Tracked source (`src/`, `README.md`, result JSON) moves with `git mv` to `archive/ladder_v1_expanded/<id>/`. Gitignored bulk is not moved. It is deleted only under §6.4.

| Path | Bytes | Size | What is there | Action |
| --- | ---: | ---: | --- | --- |
| `experiments/e01/` | 3,422,233,892 | 3.42 GB | Presets A–D ran. Winner C. | ARCHIVE source and one copy of each preset’s metrics and forecasts. DELETE `results/prepared` (2.30 GB), `results/_previous` (1.00 GB), `models/`, `logs/`, `mlflow_artifacts/`, and the small duplicate folders `results/e01_A` … `results/e01_D` (about 0.16 MB each). Keep `results/A`–`results/D` (about 21 MB each) plus the root `metrics.json` |
| `experiments/e01b/` | 2,329,500,219 | 2.33 GB | Accepted vs e01 C | ARCHIVE root JSON, forecasts, stage-1 predictions. DELETE `results/prepared` (2.30 GB), `results/e01b/` duplicate (0.16 MB), models, logs, mlflow |
| `experiments/e02/` | 2,345,690,228 | 2.35 GB | Accepted | Same pattern. DELETE `results/prepared` (2.30 GB) and `results/e02/` |
| `experiments/e03/` | 2,330,396,082 | 2.33 GB | Rejected | Same pattern. DELETE `results/prepared` (2.29 GB) and `results/e03/` |
| `experiments/e04/` | 1,005,820,684 | 1.01 GB | `REJECTED_COLLAPSED`. No `metrics.json` | ARCHIVE `decision.json`, `train_config.json`, src, logs text. DELETE `results/prepared` (1.00 GB) and mlflow |
| `experiments/e05/` | 3,332,177,262 | 3.33 GB | Completed after a reboot killed the first attempt | ARCHIVE the successful root results. DELETE `results/prepared` (2.29 GB) and `results/_previous` (1.00 GB, the interrupted attempt) |
| `experiments/e06/` | 2,327,979,735 | 2.33 GB | Exact freeze of e05. `BASELINE` | ARCHIVE root results. DELETE `results/prepared` (2.29 GB) |
| `experiments/e07/` | 2,353,078,506 | 2.35 GB | **Was run.** Accepted. Val 37.5285 / test 34.6648. This is not an unused scaffold | ARCHIVE like e06. DELETE `results/prepared` (2.31 GB) |
| `experiments/e08/` | 2,371,968,189 | 2.37 GB and growing | **Still running** (started 14:38 local). Only `train_config.json` plus prepared data so far | Do not move while the process is alive. After an approved stop: ARCHIVE src and the partial JSON/logs. DELETE `results/prepared` |
| `experiments/e09/` | 297,964 | 0.3 MB | Generated, not run | ARCHIVE the folder. Nothing large to delete |
| `experiments/e10/` | 298,067 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/e11/` | 297,975 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/e12/` | 297,991 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/e13/` | 297,997 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/a1/` | 298,123 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/a2/` | 298,084 | 0.3 MB | Generated, not run | ARCHIVE |
| `experiments/a3/` | 298,078 | 0.3 MB | Generated, not run | ARCHIVE |

Mapping recorded in `archive/README.md`:

| Old | New |
| --- | --- |
| e01 preset A | exp_01 |
| e01 preset C | exp_02 |
| e01b | exp_03 |
| e02 | exp_04 |
| e03 | exp_05 |
| e04 Quantile **with** monotone, collapsed | exp_06 retest, Quantile **without** monotone |
| e05, e06, e07 and later | not rebuilt in this phase |

### 6.3 Keep at the top level

| Path | Bytes | Size | Action |
| --- | ---: | ---: | --- |
| `data/raw/` | 42,034,112,936 | 42.03 GB | KEEP. Never touch |
| `experiments/_template/src/` | 696,390 | 0.7 MB | KEEP. Phase 1 edits it, then regenerates exp_01–exp_06 |
| `tools/` | 40,403 | 0.04 MB | KEEP. Phase 1 edits the checker and adds the MLflow UI scripts |
| `src/` | 472,477 | 0.5 MB | KEEP until Phase 3 |
| `models/` | 15,966,776 | 16.0 MB | KEEP until Phase 3. `inference_config.json` is tracked. The `.joblib` and `.cbm` files are gitignored |
| `data/prep/` | 2,136,125,033 | 2.14 GB | KEEP until Phase 3. Entirely gitignored. Contents listed in §6.5 |
| `results/evaluation.json` | 12,841 | 0.01 MB | KEEP until Phase 3 |
| `results/ladder_reference.json`, `legacy_reference.json`, `ladder_env.json`, `neso_coverage_2016_2017.json`, `phase1_run_audit.json` | 7,314 together | | KEEP. Small tracked audit files |
| `results/template_smoke/` | 15,656 | 0.02 MB | ARCHIVE to `archive/template_checks/template_smoke/` |
| `results/template_legacy_match/` | 33,590 | 0.03 MB | ARCHIVE to `archive/template_checks/template_legacy_match/` |
| `results/template_ladder_reference/` | 33,521 | 0.03 MB | ARCHIVE to `archive/template_checks/template_ladder_reference/` |
| `experiments/_template/results/template/` | 158,677 | 0.16 MB | ARCHIVE to `archive/template_checks/template_run/` |
| `data/processed/` | 1,063,005,089 | 1.06 GB | KEEP. The template NESO code reads `data/raw/demanddata_*.csv` and writes `neso_demand_halfhourly.parquet`, percentile `.npy` files, and `stage2_with_neso_demand.parquet` into the experiment `results/prepared/` (`PROCESSED_DIR = PREP_DIR`). It does not rewrite `data/processed/`. Do not delete that folder until a later check shows a run can rebuild those four files from `data/raw` |
| `results/ladder_state.json` | 417 | | KEEP and update in Phase 2. It currently describes v1 e07, so Phase 2 resets it when exp_01 starts |
| `mlflow.db` | 3,846,144 | 3.8 MB | KEEP until Phase 3. Gitignored. This is the old production store, not the per-experiment stores |
| `mlflow_artifacts/` | 2,185,676 | 2.2 MB | KEEP until Phase 3. Gitignored |
| `logs/` | 13,106 | 0.01 MB | KEEP until Phase 3. Gitignored |
| `README.md`, `README_EXPERIMENTS.md`, `RERUN_PLAN.md`, `RERUN_PLAN_V2.md`, `CLEANUP_PLAN.md`, `CLEANUP_LOG.md`, `eda_results.md`, notebooks, `requirements.txt`, `LICENSE` | | | KEEP |
| `.venv_wind_energy/` | not measured | | KEEP on disk, already gitignored. Training uses this environment. `.venv_cleanup/` was removed on 2026-12-10 |

Top-level `results/*.parquet` (forecast and stage-1 predictions, 19.9 MB) are gitignored production outputs. They are Phase 3 candidates, not part of the Phase 1 deletion list.

`experiments/_template/results/`, `models/`, `logs/`, and `mlflow_artifacts/` are generated template-check artefacts, not source. Proposed irreversible deletion in §6.4. The template **source** stays.

### 6.4 Irreversible deletions

A git tag does not contain these. Deleting them cannot be undone from git. Phase 1 only archives and verifies checksums. Deletion of this list is a separate step after you confirm the manifest. `e08` was stopped on 2026-12-10 before the archive, so its size is the stopped snapshot, not a live write. The paths below have since moved: `experiments/e01` and the other v1 folders are now `archive/ladder_v1_expanded/<id>/`, with the same tails (`results/prepared/`, `models/`, and so on). The deletion step uses those archived paths.

| Path | Bytes | Size | Reason |
| --- | ---: | ---: | --- |
| `experiments/e01/results/prepared/` | 2,304,487,234 | 2.30 GB | Regenerable from `data/raw` |
| `experiments/e01/results/_previous/` | 1,004,173,474 | 1.00 GB | Same |
| `experiments/e01/models/`, `logs/`, `mlflow_artifacts/` | 5,177,201 | 5.2 MB | Regenerable |
| `experiments/e01/results/e01_A` … `e01_D` | about 633,000 | 0.6 MB | Duplicate of `results/A`–`D`. Confirm by hash, then delete the smaller copy |
| `experiments/e01b/results/prepared/` | 2,304,257,108 | 2.30 GB | Regenerable |
| `experiments/e01b/models/`, `logs/`, `mlflow_artifacts/` | 3,028,753 | 3.0 MB | Regenerable |
| `experiments/e01b/results/e01b/` | 158,018 | 0.2 MB | Duplicate of the root result JSON |
| `experiments/e02/results/prepared/` | 2,303,302,207 | 2.30 GB | Regenerable |
| `experiments/e02/models/`, `logs/`, `mlflow_artifacts/` | 20,245,258 | 20.2 MB | Regenerable |
| `experiments/e02/results/e02/` | 157,110 | 0.2 MB | Duplicate |
| `experiments/e03/results/prepared/` | 2,290,952,502 | 2.29 GB | Regenerable |
| `experiments/e03/models/`, `logs/`, `mlflow_artifacts/` | 18,464,856 | 18.5 MB | Regenerable |
| `experiments/e03/results/e03/` | 158,026 | 0.2 MB | Duplicate |
| `experiments/e04/results/prepared/` | 1,004,172,261 | 1.00 GB | Partial stage-1 data from the collapse |
| `experiments/e04/mlflow_artifacts/` | 1,032,192 | 1.0 MB | Failed run store |
| `experiments/e05/results/prepared/` | 2,292,302,381 | 2.29 GB | Regenerable |
| `experiments/e05/results/_previous/` | 1,004,174,079 | 1.00 GB | Interrupted first attempt |
| `experiments/e05/models/`, `logs/`, `mlflow_artifacts/` | 14,991,153 | 15.0 MB | Regenerable |
| `experiments/e06/results/prepared/` | 2,292,297,254 | 2.29 GB | Regenerable |
| `experiments/e06/models/`, `logs/`, `mlflow_artifacts/` | 14,972,530 | 15.0 MB | Regenerable |
| `experiments/e07/results/prepared/` | 2,311,346,245 | 2.31 GB | Regenerable |
| `experiments/e07/models/`, `logs/`, `mlflow_artifacts/` | 20,814,839 | 20.8 MB | Regenerable |
| `experiments/e08/results/prepared/` | 2,363,464,593 | 2.36 GB | Partial, still growing. Delete only after the process is stopped |
| `experiments/e08/models/`, `logs/`, `mlflow_artifacts/` | 7,854,017 | 7.9 MB | Partial |
| `experiments/_template/results/prepared/` | 2,311,350,799 | 2.31 GB | Template-check cache |
| `experiments/_template/results/_previous/` | 3,339,731,062 | 3.34 GB | Earlier template-check caches |
| `experiments/_template/models/`, `logs/`, `mlflow_artifacts/` | 25,561,240 | 25.6 MB | Template-check models and store |
| `experiments/_template/results/*.parquet` | 20,102,257 | 20.1 MB | Template forecasts. The numbers also live in `results/ladder_reference.json` |
| `data/processed/` | 1,063,005,089 | 1.06 GB | KEEP for now. Removed from the deletion list. See §6.3 |

Not in this list, and not deleted in Phase 1: `data/raw/`, `data/prep/`, top-level `src/`, `models/`, `mlflow.db`, `mlflow_artifacts/`, `logs/`, `results/evaluation.json`, and the top-level `results/*.parquet`.

Forecast parquets, `metrics.json`, `decision.json`, `bootstrap.json`, and `train_config.json` under each v1 experiment are **kept inside the archive**, including the gitignored parquets. They are copied into `archive/ladder_v1_expanded/` before any prepared-data deletion. The manifest records the copy and the checksum.

### 6.5 Phase 3 candidates (list only, no action)

| Path | Bytes | Size |
| --- | ---: | ---: |
| `src/` | 472,477 | 0.5 MB |
| `models/*.joblib`, `models/*.cbm` | 15,966,608 | 16.0 MB |
| `models/inference_config.json` | 168 | |
| `data/prep/features_stage2.parquet` | 849,328,009 | 849 MB |
| `data/prep/features.parquet` | 427,330,084 | 427 MB |
| `data/prep/stage2_train.parquet` | 337,301,522 | 337 MB |
| `data/prep/stage1_train.parquet` | 217,088,904 | 217 MB |
| `data/prep/scada_merged.parquet` | 128,395,582 | 128 MB |
| `data/prep/stage2_val.parquet` | 52,647,331 | 53 MB |
| `data/prep/stage1_val.parquet` | 31,983,498 | 32 MB |
| `data/prep/power_available.parquet` | 29,501,785 | 30 MB |
| `data/prep/power_available_raw.parquet` | 29,501,785 | 30 MB |
| `data/prep/flag_table.parquet` | 19,351,041 | 19 MB |
| `data/prep/stage2_test.parquet` | 9,018,382 | 9 MB |
| `data/prep/stage1_test.parquet` | 4,611,311 | 5 MB |
| remaining `data/prep/*.json` and `onset_manifest.parquet` | under 0.1 MB | |
| `results/forecast_val.parquet` | 12,503,619 | 12.5 MB |
| `results/stage1_val_predictions.parquet` | 4,434,854 | 4.4 MB |
| `results/forecast_test.parquet` | 2,312,815 | 2.3 MB |
| `results/stage1_test_predictions.parquet` | 681,379 | 0.7 MB |
| `results/evaluation.json` | 12,841 | |
| `mlflow.db` | 3,846,144 | 3.8 MB |
| `mlflow_artifacts/` | 2,185,676 | 2.2 MB |
| `logs/` | 13,106 | |

## 7. Ambiguities and inconsistencies

1. **e08 was stopped** with approval on 2026-12-10. The partial run has no `metrics.json`. It is archived with the other v1 folders. Its prepared data stays until the irreversible-deletion step.
2. **e07 was run and accepted** (val 37.5285, test 34.6648, threshold 0.80). The request described e07–e13 as generated and never run. The archive note for e07 must say it ran. e09–e13 and a1–a3 did not run.
3. **The working tree is dirty** on top of `9aa676e`. Uncommitted: the LightGBM categorical fix in `_template` and every experiment’s `modelling_s1.py`, `APPLY_STAGE1_CAP=False` on e06–e13 and a1–a3 (e06 and e07 were trained with that correction), `RERUN_PLAN.md`, `tools/experiment_specs.py`, two notebooks, and untracked `results/` JSON plus `results/ladder_state.json`. A tag of HEAD `9aa676e` does not contain the fix exp_01 needs. Proposed order: commit that fix and the v1 bookkeeping, then tag `pre-archive` on the new commit, then archive. The tag name and the commit both wait for approval.
4. **exp_06’s parent** is expected to be exp_04, because the recorded exp_05 validation MAE is worse. The config is generated with `PARENT` left as a placeholder. Immediately before the exp_06 run, set `PARENT` from `ladder_state.json`. If that parent is exp_05, stop (§2).
5. **`--preset` stays on `main_*.py`.** When `CAP_RATIO_SWEEP` is false, passing it raises before training. A later NESO run that also leaves `CAP_RATIO_SWEEP` false will hit that error and will need its own switch. That is not part of exp_01–exp_06.
6. **Duplicate trees.** `experiments/E*` and `experiments/_archive/` match in total bytes. Hash-confirm before dropping one. Inside e01, keep `results/A`–`D` and drop `results/e01_A`–`e01_D` after a hash check. The nested `results/e01b`, `results/e02`, and similar folders are small duplicates of the root JSON. Keep the root copy.
7. **`data/processed/` stays.** Template `neso_demand.py` rebuilds the half-hourly table, percentile references, and stage-2 join from `data/raw/demanddata_*.csv`, but it writes them under the experiment `results/prepared/`, not back into `data/processed/`. Deletion waits until that regeneration is checked against `data/raw`.
8. **Reference numbers** for exp_01–exp_05 are the values you supplied. This plan did not re-read every `metrics.json` to re-derive them. Phase 2 compares the new `metrics.json` with those figures and does not edit the figures.
9. **v1 `ladder_state.json` says the parent is e07.** That must not be copied into exp_06. Phase 2 writes a new state when exp_01 finishes.
10. **Windows and `mlflow_ui.sh`.** The script is still added as requested. `mlflow_ui.ps1` is the one that works in the current terminal. Paths contain a space (`Pet Projects`), so the URI has to be one quoted argument. `Start-Process -ArgumentList` splits on that space and the UI exits immediately.

## 8. Phase 1 sequence

1. Stop e08. Approved and done.
2. Commit the LightGBM categorical fix and the v1 bookkeeping, including this plan. Tag `pre-archive` on that commit. Approved.
3. Create `rerun/ladder-v2` at that tag. Archive work happens on the new branch.
4. Write `archive/archive_manifest.json` with path, bytes, SHA-256, action, and reason. `git mv` the tracked trees. Gitignored files that move with the directory are hashed again at the destination. This step does not delete §6.4.
5. After you confirm the verified manifest, delete the irreversible paths in a separate step. Confirmed and done on 2026-12-10: 27,278,269,764 bytes across 45 paths. `results/e01_A`–`e01_D` and the nested `results/<id>/` plot folders were kept because they are not hash subsets of the larger copies. `e04` logs were kept. `data/processed/` was kept.
6. Write `archive/README.md`: purpose, layout, the old-id → new-id map, where each kept result file lives, and the sentence “read-only: nothing here is edited or run”.
7. Extend `.gitignore` so `archive/**/models/`, `mlflow_artifacts/`, `logs/`, and `*.parquet` stay ignored.
8. Point `README_EXPERIMENTS.md` at the archive for old numbers. The v2 table is empty until Phase 2 writes real `metrics.json` files. Cells stay `not recorded` rather than filled from memory.
9. Apply §5 to the template. Set exp_06 `PARENT` to the placeholder `"exp_04"` before the consistency check. Regenerate `experiments/exp_01` … `experiments/exp_06`. Run the consistency checker and the parent-config check. Show the diffs. Stop.

## 9. Phase 2 sequence (not started)

For each of exp_01, exp_02, exp_03, exp_04, exp_05, exp_06:

1. Train from scratch with `.venv_wind_energy`. One process at a time. Do not edit scripts while it runs.
2. For exp_01–exp_05, compare delivered MAE with the reference. Outside 0.01 kW: stop.
3. Run `compare_to_parent.py` (not for exp_01).
4. Apply the decision rules in §3. Stop and ask if exp_02, exp_03, or exp_04 is not `ACCEPTED`, or if exp_05 is not `REJECTED`. On `NO_MEANINGFUL_DIFFERENCE` or a guard failure, stop. A `REJECTED_COLLAPSED` exp_06 does not become the parent.
5. Run `cleanup_run()` only under the §4 conditions. A `REJECTED_COLLAPSED` run cleans up once `decision.json` is written.
6. Update that experiment’s README (task, architecture, why this change, pros, cons, results, bootstrap, secondary diagnostics, decision, next step, files), `README_EXPERIMENTS.md`, `eda_results.md`, `EXPERIMENT_LOG.md`, and `results/experiments_expanded.csv` with a `ladder_version` column. Existing rows, if any are imported, are labelled `v1`. New rows are `v2`. Update `results/ladder_state.json`.
7. Commit as `ladder-v2 exp_0X: <decision>` after you have approved commits. This plan does not commit by itself.

`docs/GLOSSARY.md` is written in Phase 1, before the first run, so the READMEs can use one definition of MAE, RMSE, bias, skill vs persistence, OOF, monotone constraint, Quantile loss, early stopping, and weekly-block bootstrap.

Sleep and Windows Update rebooted the machine during the v1 e05 run. Phase 2 keeps the machine awake the same way as that rerun, and does not assume a reboot will not happen.

Do not start exp_07 or later.
