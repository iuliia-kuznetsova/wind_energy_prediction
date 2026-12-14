# Plan: tune_clf and exp_11

Plan only. tune_clf is not created, and exp_11 is not created. No training, no install, and no change to stage 1 or stage 2. The parent rule from 2026-12-13 applies: this study does not promote a parent. exp_11 starts only if you approve it, and you may decide to skip it.

`RULE_STATUS` of exp_09 stays `NO_MEANINGFUL_DIFFERENCE`. PR-AUC is a proxy. It is not delivered MAE, and it is not acceptance.

## 1. What exp_09 recorded

Sources: `experiments/exp_09/logs/logs_outage_classifier.json`, `experiments/exp_09/results/prepared/outage_classifier_report.json`, and `experiments/exp_09/src/outage_classifier.py`. The run log `run_20261213T131402Z_exp_09.log` does not contain the classifier lines. Those went to the JSON log.

Inputs, from the report's `features` list, which matches `BASE_OUTAGE_FEATURES`:

`turbine_id`, `availability_lag1`, `availability_lag6`, `availability_roll_6h_mean`, `availability_roll_6h_std`, `availability_roll_24h_mean`, `availability_roll_24h_std`, `pitch_angle`, `rotor_speed`, `yaw_error`, `wind_speed`, `wind_gust`, `wind_speed_lag1`, `wind_speed_lag3`, `wind_speed_std_30m`, `wind_speed_ramp_1h`, `farm_wind_speed_mean`, `farm_power_others_total`, `farm_availability_others`, `state_label_lag1`, `days_since_last_stop`, `recent_stop_count_6h`, `recent_stop_count_24h`, `current_stop_duration_hours`, `power_available`.

`wind_speed_lag1` and `wind_speed_lag3` are not stored on the stage-2 tables. `_attach_context` builds them with `shift(1)` and `shift(3)` of `wind_speed` inside the turbine.

Label: `is_stopped_or_derated_next`. `_power_based_labels` sets it from `state` at that row's timestamp, 1 when `state` is `stopped` or `derated`. The row timestamp is the target time. The power-based stop and derate flags are agreement only. Agreement on 2,839,104 rows was 0.958375. The label column is not stored on the three stage-2 tables. `state` is on `experiments/exp_09/results/prepared/features_stage2.parquet`. The id column on that file is `turbine`, not `turbine_id`. The caller aliases `turbine` to `turbine_id`.

Protocol: `CLASSIFIER_OOF` is true. Five chronological timestamp folds. Each fold fits on the other folds with `eval_set` equal to the 2023 validation pool and `use_best_model=True`. The final model then fits all labelled training rows with the same validation pool and `use_best_model=True`. Training probabilities on `stage2_train.parquet` are the OOF values (2,154,565 rows). Validation and test probabilities are from the final model. The selected threshold was 0.80, validation F1 0.7292. Parameters: Logloss, depth 5, learning rate 0.03, `l2_leaf_reg` 3.0, `auto_class_weights` Balanced, iterations 2000, `od_wait` 100, seed 42, SymmetricTree.

Recorded validation scores in the report: PR-AUC 0.8959, Brier 0.026. The report and the log do not record ROC-AUC or logloss.

The code times one interval, from before the OOF loop to after the final fit. That interval is 11844.4 s. It is not the time of one trial, and it is not used for the exp_11 estimate below. The JSON log writes the OOF probabilities at 2026-12-13 16:37:42 and the final-fit line at 17:34:54.

## 2. Trial 0 from the saved column

Trial 0 is not a refit. Join `state` from `features_stage2.parquet` onto `stage2_val.parquet` by timestamp and turbine id, drop rows with a null `state` or a null probability, and score the saved column `p_stopped_or_derated_next`. Label = `state` in `{stopped, derated}`.

That join, read as `timestamp`, `turbine`, and `state` plus the saved probability, gave:

| Score | Value | Rounded to 4 decimals |
| --- | ---: | ---: |
| rows | 312,174 | |
| positives | 6,693 | |
| PR-AUC | 0.8959203086615054 | 0.8959 |
| ROC-AUC | 0.9891548215243026 | 0.9892 |
| logloss | 0.0985335095953469 | 0.0985 |

Probabilities on those rows run from 5.649321582025806e-05 to 0.9999627208975909. None are 0 or 1, so the logloss clip does not change the value. PR-AUC at 4 decimals is the required 0.8959. This was an offline column read. It is not a tune_clf run, and the guard below was not applied.

## 3. features_stage2 guard, not applied

`features_stage2.parquet` needs its own flag, `FEATURES_STAGE2_STATE_FROM_PARENT`, default `False`. It is not added to `STAGE2_TABLES_FROM_PARENT`. The allow is only the parent's prepared file. A column check applies only to that parent path, so an experiment reading its own `features_stage2.parquet` is unchanged. The stored id column is `turbine`. Allowed columns are `timestamp`, `turbine`, and `state`.

```diff
         if STAGE2_TABLES_FROM_PARENT and path.parent == prepared and path.name in stage2_tables:
             return True
+        try:
+            from src.config import FEATURES_STAGE2_STATE_FROM_PARENT
+        except ImportError:
+            FEATURES_STAGE2_STATE_FROM_PARENT = False
+        if (
+            FEATURES_STAGE2_STATE_FROM_PARENT
+            and path.parent == prepared
+            and path.name == "features_stage2.parquet"
+        ):
+            return True
     return False
```

```diff
 def _read_parquet_guarded(source, *args, **kwargs):
     _check_read(source)
+    path = Path(str(source)).resolve()
+    try:
+        from src.config import FEATURES_STAGE2_STATE_FROM_PARENT, PARENT
+    except ImportError:
+        FEATURES_STAGE2_STATE_FROM_PARENT = False
+        PARENT = None
+    parent_file = None
+    if FEATURES_STAGE2_STATE_FROM_PARENT and PARENT:
+        parent_file = (
+            REPO_ROOT / "experiments" / PARENT / "results" / "prepared" / "features_stage2.parquet"
+        ).resolve()
+    if parent_file is not None and path == parent_file:
+        columns = kwargs.get("columns")
+        if columns is None and args:
+            columns = args[0]
+        allowed = {"timestamp", "turbine", "state"}
+        if not isinstance(columns, (list, tuple)) or set(columns) - allowed:
+            raise RuntimeError(
+                "features_stage2.parquet may be read only as timestamp, turbine, state"
+            )
     return _ORIG_READ_PARQUET(source, *args, **kwargs)
```

`ALWAYS_ALLOWED` would gain `FEATURES_STAGE2_STATE_FROM_PARENT` when this is approved. It is not applied now. tune_clf does not start until you approve this diff.

The three stage-2 tables use the guard already applied for tune_s2. Copy them with SHA-256 recorded when the study is approved. Do not write into exp_09 or exp_07.

## 4. Search

Trial 0 is the imported score in section 2, with the note `imported, not refit`. It is not enqueued as a fit. Sampled trials:

- `depth` 4 to 8, integer
- `learning_rate` 0.06 to 0.15, log
- `l2_leaf_reg` 1 to 30, log
- `random_strength` 0.1 to 10, log
- `auto_class_weights` in `{Balanced, SqrtBalanced}`

`border_count` is fixed at 254. Quantize the training and validation pools once and reuse them. Loss stays Logloss. Iterations are 1000. `od_wait` is 50. `use_best_model` and `thread_count` 8 stay fixed. Seed stays 42. SymmetricTree stays. Do not search `subsample`, `bootstrap_type`, `rsm`, or `boosting_type`.

The learning rate and the iteration count selected here are the ones exp_11 would use.

Stage 1 parameters and stage 2 parameters are not in this search. One chronological fit on the training years, early stopping on 2023, `use_best_model=True`. That is the final-fit protocol, not the five-fold OOF. The objective is validation average precision. Direction is maximize. Also record ROC-AUC and logloss on every trial. Test is not read until after `best_params.json`.

Sampler: TPE, seed 42, no pruning, SQLite with `load_if_exists=True`. One nested MLflow run per trial in the shared `kelmarsh_wind` store. The UI on port 5000 is not replaced.

## 5. Budget, after approval

Do not start the pilot until you approve this plan and the `features_stage2` guard. The pilot is 3 trials: the imported trial 0 and the first 2 sampled trials. Report seconds per fit, then stop.

Hard limit for a later full study: 4 hours. Do not start a trial after that mark. If the pilot shows that fewer than 8 trials fit in 4 hours, say so and recommend skipping tune_clf. You decide.

Early stop, only if five trials have actually finished: if the best validation PR-AUC is not at least 0.002 higher than the best before those five trials, stop.

Environment: `.venv_optuna` only. Do not install anything.

## 6. exp_11

Validation PR-AUC is not validation delivered MAE. exp_11 is the end-to-end test of the frozen classifier, only after you approve it. It rebuilds the classifier with the learning rate and iterations this study selects, writes the new probabilities, then fits stage 2 once with the stage-2 parameters of the baseline you name. If you do not name one, that baseline is exp_09. Stage 1 stays the reused exp_09 cache.

The exp_11 time estimate uses the measured tune_clf trial time and the higher learning rate. It does not use the 11,844.4 s block. There is no measured trial yet, so no exp_11 duration is stated here.

After exp_11 writes `metrics.json`, compute `RULE_STATUS` against the baseline you named and stop. Do not promote a parent from that status.

## 7. Artifacts

Save every trial model. Write `best_params.json` from validation PR-AUC only, before any 2024 read. Then score the top 5 saved models on the copied test table, with no refit, for information. Test PR-AUC, logloss, and ROC-AUC do not change the selected trial.
