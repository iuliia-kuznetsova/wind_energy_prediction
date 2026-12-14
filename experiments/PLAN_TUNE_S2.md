# Plan: tune_s2 and exp_10

The stage-2 table guard and the validation-forecast guard are applied. The three stage-2 tables and `forecast_val.parquet` are copied. The 3-trial pilot is trials 0, 1 and 2 in `optuna_stage2.db`. The continuation is a fresh study, `tune_s2_r2`, because trial 1's depth 7 is outside the new depth range. Those three trials are imported, not refit. `experiments/exp_07/` and `experiments/exp_09/` results were not written. tune_s1 stays closed. `experiments/tune_s1/results/best_params.json` stays as it is. exp_08 stays `SKIPPED_BELOW_STAGE1_BAR`. Stage 1 is frozen at exp_04's parameters and is not tuned again.

There was no earlier `PLAN_TUNE_S2.md` before the planning turn. The tune_s2 section inside `PLAN_OPTUNA.md` is superseded by this file. The parent rule from 2026-12-13 applies: after exp_10 finishes, write `RULE_STATUS` and stop. The 0.15 kW rule is the reported status. It does not promote a parent.

## 1. Role

`tune_s2` is a tool. It is never a parent and it is not in `LADDER_ORDER`. Its scientific parent is exp_09, by the user decision of 2026-12-13. exp_09's `RULE_STATUS` stays `NO_MEANINGFUL_DIFFERENCE`. exp_04 stays `best_by_rule`.

The study tunes the stage-2 regressor only. The classifier probabilities are copied and held fixed. Stage 1 is not fit.

`exp_10` is the ladder step that freezes the chosen stage-2 parameters. It is not created in this phase.

## 2. Files copied in

Nothing under `experiments/exp_07/` or `experiments/exp_09/` was written. Each copied file was read through `_check_read`, listed in `experiments/tune_s2/results/files_read.txt`, and recorded with its SHA-256.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `stage2_train.parquet` | 341,344,258 | `d26ab984a4231ec880762d0e2478bc0b276ba6fdab7e2012cf95877421d882f8` |
| `stage2_val.parquet` | 53,377,849 | `ee664e27604f4af5951ad6f579234e1b922eb0c26670acc0a2530a1c1ee5707e` |
| `stage2_test.parquet` | 9,140,257 | `8484514e1883012f253bcc11c9ec180e0174432497de41b136ba145cff25eae7` |

The copies are `experiments/tune_s2/results/prepared/`. Source and copy hashes match. The same three hashes are in `experiments/tune_s2/results/stage2_table_sha256.json`.

`features_stage2.parquet` was not added to this allow-list and was not copied.

The stage-1 cache was not copied in this step. A sampled trial still needs it, from `experiments/exp_09/results/stage1_cache/`, before any fit. `config_tune_s2.py` sets `STAGE1_REUSE_FROM = "exp_09"` and `STAGE1_PREPARED_HASH_WAIVER = True`. The waiver covers only a later fingerprint comparison. This study does not rebuild prepared files and does not fit stage 1.

Classifier probabilities are the column `p_stopped_or_derated_next` on the three copied tables. Those tables are also the stage-2 design matrices. They hold `availability_correction` and the stage-2 features. They do not hold `power_actual` or `power_available`. `stage2_test.parquet` is not read by a trial. It is read only after `best_params.json` exists, for the top-5 information scores.

## 3. Read guard, applied

`STAGE2_TABLES_FROM_PARENT` defaults to `False` beside `STAGE1_PREPARED_HASH_WAIVER` in `experiments/_template/src/config_template.py`. `tools/check_parent_config.py` includes it in `ALWAYS_ALLOWED`. `config_tune_s2.py` sets it `True`. The same `utils.py` bytes were copied to exp_09, tune_s1, and tune_s2.

```diff
         waiver_files = {"stage1_train.parquet", "stage1_val.parquet", "features.parquet"}
         if STAGE1_PREPARED_HASH_WAIVER and path.parent == prepared and path.name in waiver_files:
             return True
+        try:
+            from src.config import STAGE2_TABLES_FROM_PARENT
+        except ImportError:
+            STAGE2_TABLES_FROM_PARENT = False
+        stage2_tables = {"stage2_train.parquet", "stage2_val.parquet", "stage2_test.parquet"}
+        if STAGE2_TABLES_FROM_PARENT and path.parent == prepared and path.name in stage2_tables:
+            return True
```

`features_stage2.parquet` is not in `stage2_tables`.

## 4. Forecast check

Trial 0 is not a refit. It is exp_09's recorded validation delivered MAE, 36.7321, entered as a completed trial with the note `imported from exp_09, not refit`. The SHA-256 of `experiments/exp_09/results/metrics.json` is `13ed4fdb8d1dc732117f94f3d0c57c89d444e364679017bc47f8918ad527e379`.

Before the import, the objective is recomputed on the saved validation forecast: `clip(power_available × availability_correction_pred, 0, 2150)`, then MAE against `power_actual` on the 314,308 labelled rows. In `prediction.py` the multiplicand is `power_available`. That column is the stage-1 prediction. The predicted correction is `availability_correction_pred`. Both columns are on `forecast_val.parquet`.

`STAGE2_VAL_FORECAST_FROM_PARENT` defaults to `False` in the template, is in `ALWAYS_ALLOWED`, and is `True` only in `config_tune_s2.py`. The allow is read-only and matches only `experiments/exp_09/results/forecast_val.parquet` while `EXPERIMENT_ID` is `tune_s2`. `forecast_test.parquet` is not allowed.

```diff
         if STAGE2_TABLES_FROM_PARENT and path.parent == prepared and path.name in stage2_tables:
             return True
+        try:
+            from src.config import EXPERIMENT_ID, STAGE2_VAL_FORECAST_FROM_PARENT
+        except ImportError:
+            EXPERIMENT_ID = None
+            STAGE2_VAL_FORECAST_FROM_PARENT = False
+        forecast_val = (experiments / "exp_09" / "results" / "forecast_val.parquet").resolve()
+        if (
+            STAGE2_VAL_FORECAST_FROM_PARENT
+            and EXPERIMENT_ID == "tune_s2"
+            and path == forecast_val
+        ):
+            return True
```

## 5. Objective and search

Each sampled trial fits stage 2 on the copied training table, with early stopping on the copied 2023 table, `use_best_model=True`. Delivered power on validation is `clip(stage-1 prediction × predicted correction, 0, 2150)`. The objective is that validation delivered MAE, rounded to 4 decimal places the same way as `metrics.json`. Direction is minimize. A trial does not read 2024.

There is no enqueued depth-5 trial. Trial 0 is the imported score, not a draw and not a fit.

The pilot sampled `depth` from 4 to 7. Trials 1 and 2 ran with an iteration cap of 2000. Trial 1 drew depth 7. That value and its `IntDistribution(4, 7)` cannot stay in a joint search whose later trials use `IntDistribution(3, 6)`: Optuna drops a parameter when the distribution object differs, and depth 7 is outside 3 to 6. The continuation is therefore a new SQLite study, `experiments/tune_s2/results/optuna_stage2_r2.db`, study name `tune_s2_r2`. The pilot database is kept. Trials 0, 1 and 2 are imported as completed, with their values, parameters, best iteration, seconds, and model paths. Trial 1 is marked `outside_current_search` and is not a TPE observation. Trial 2's depth 4 is inside 3 to 6, so it is stored on the new distribution and is a TPE observation. Its imported record still says the original range was 4 to 7 and the cap was 2000.

Further trials, including the enqueued one:

- `depth` 3 to 6, integer
- `learning_rate` 0.05 to 0.15, log
- `l2_leaf_reg` 1 to 30, log
- `random_strength` 0.1 to 10, log

`border_count` is fixed at 254. The training pool and the validation pool are quantized once with that border count and reused by every fit. Loss stays RMSE. Further trials use 4000 iterations. `od_wait` stays 100. `use_best_model` and `thread_count` 8 stay fixed. `grow_policy` stays SymmetricTree on CPU. `random_seed` stays 42. Each further trial stores `iterations_cap` 4000 and the note that trials 1 and 2 ran with a 2000 cap.

The first new trial is enqueued with trial 2's stored parameters: depth 4, learning rate 0.05934850914813896, `l2_leaf_reg` 1.218418650222176, `random_strength` 5.3994844097874335, and the 4000-iteration cap.

These are not searched: `subsample`, `bootstrap_type`, `rsm`, and `boosting_type`.

Sampler: TPE, seed 42, `n_startup_trials` 5, no pruning. The sampler skips the imported trial 0 and trial 1. Optuna still counts every completed trial toward `n_startup_trials`, so after the three imports the enqueued trial is fixed and the next draw is the last random startup draw. The old `sampler_rng.pkl` belongs to the depth 4–7 pilot and is not loaded into this sampler.

MLflow: the pilot parent run stays. The continuation adds one parent run named `tune_s2_r2` in the shared `kelmarsh_wind` store, and one nested run per new trial. The UI already on port 5000 is not replaced.

## 6. Budget

10 trials in total, counting the 3 pilot trials and the enqueued 4000-iteration copy of trial 2. That is 3 imported trials, the enqueue, and 6 further draws. The pilot has finished. Measured times are in `experiments/tune_s2/results/pilot_report.json`. Do not refit trials 0, 1 or 2, and do not start another pilot of the old depth range.

Hard limit: 4 hours from the start of this continuation, recorded in `continuation_clock.json`. Do not start a trial after that mark. A trial already running may finish. Then stop.

Early stop, only once, after five new trials have finished (the enqueue counts as one): if the best validation delivered MAE is not at least 0.05 kW lower than the best of the three pilot trials, stop. The pilot best is trial 2 at 36.3742. Report which condition ended the study: 10 trials, the 4-hour limit, or this 0.05 kW check.

## 7. After the study

Save every trial model under `experiments/tune_s2/results/trial_models/`, with the trial number, parameters, best iteration, and validation delivered MAE. Do not delete them. The imported trial has no new model file.

Write `best_params.json` from the full-validation MAE only, before any 2024 read. Then score the top 5 saved models on 2024, with no refit, for information. The test rows come from the copied `stage2_test.parquet`, `power_actual` on the already-allowed parent `features.parquet`, and `power_available` in the stage-1 cache. `forecast_test.parquet` is not read. Test scores do not change the selected trial.

Half-year check, after the best trial is known: validation delivered MAE of the best trial and of trial 0, separately for January–June 2023 and July–December 2023. The best trial must beat trial 0 in both halves. If it does not, report it as not robust. `best_params.json` still records the full-validation winner. exp_10 is not generated from a not-robust winner unless you approve that winner.

## 8. exp_10

Not generated until you approve it. Parent exp_09. One change: the stage-2 parameters, written as literals in `config_exp_10.py`. `TUNING_SOURCE = "tune_s2"`. `TUNING_PARAMS_SHA256` is the SHA-256 of `best_params.json`, also a literal. exp_10 does not read the tuning folder at run time.

It copies the same stage-1 cache and the same three stage-2 tables. It fits stage 2 once. It does not fit stage 1 and does not fit the classifier. After `metrics.json` exists, compute `RULE_STATUS` against exp_09 (validation delivered MAE 36.7321) and stop. Update `results_experiments.ipynb` with that run's numbers. Do not change the parent unless you say so.

## 9. Environment

`.venv_optuna` only. Do not install anything and do not modify `.venv_wind_energy`.

## 10. Proposed specs and checkers, not applied

`tools/experiment_specs.py` stays as it is until you approve the numbering. `LADDER_ORDER` stays `exp_01` … `exp_07`, `exp_09` until a later id is generated.

`tools/check_experiment_consistency.py` already lists `tune_s2`. The `tune_clf` line is not applied:

```diff
-TUNE_EXTRA = {"tune_s1": {"optuna_stage1.py"}, "tune_s2": {"optuna_stage2.py"}}
-TUNE_MISSING = {"tune_s1": set(), "tune_s2": set()}
+TUNE_EXTRA = {
+    "tune_s1": {"optuna_stage1.py"},
+    "tune_s2": {"optuna_stage2.py"},
+    "tune_clf": {"optuna_classifier.py"},
+}
+TUNE_MISSING = {"tune_s1": set(), "tune_s2": set(), "tune_clf": set()}
```

`tune_clf` is not generated here. Replace the current `exp_10` … `exp_16` entries only when you approve that numbering. Those entries still describe the old chain.

- `tune_s2`: tool, parent exp_09, `STAGE1_REUSE_FROM` `"exp_09"`, `STAGE1_PREPARED_HASH_WAIVER` true, `STAGE2_TABLES_FROM_PARENT` true. Not in `LADDER_ORDER`.
- `exp_10`: parent exp_09. Frozen tune_s2 stage-2 literals. `TUNING_SOURCE` `"tune_s2"`.
- `tune_clf`: tool. Not in `LADDER_ORDER`. See `PLAN_TUNE_CLF.md`. Not started.
- `exp_11`: frozen tune_clf parameters. The learning rate and iterations are the ones this classifier study selects. Parent is the baseline you name when you approve it.
- `exp_12` extra derate classifier. `exp_13` multiclass. `exp_14` gated stage 2. `exp_15` stage-1 calibrator. `exp_16` stage-1 sample weights. `exp_17` NESO small. `exp_18` NESO full. Specs only. Not generated. After each finished id, write `RULE_STATUS` and stop.
