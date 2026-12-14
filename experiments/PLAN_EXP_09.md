# Plan: exp_09 only

Parent rule from 2026-12-13: after a finished experiment, write `RULE_STATUS` from the 0.15 kW rule and stop. The parent of the next step changes only when the user says so. exp_09's `RULE_STATUS` is `NO_MEANINGFUL_DIFFERENCE`. By user decision on 2026-12-13, exp_09 is the baseline and the parent of following steps. That decision does not write `ACCEPTED` for exp_09. exp_04 remains best by the rule.

Phase A. This file does not authorize code, a run, a `ladder_state.json` edit, a commit, or a deletion. exp_08 is not generated and is not trained. tune_s2 is not started.

## 1. State that was read

`results/ladder_state.json` now says current `exp_07`, status `REJECTED`, parent and last accepted `exp_04`, next `exp_08`, validation delivered MAE 36.8344, test delivered MAE 35.0026, validation delta +0.1621 kW. The note says exp_07 is rejected, its stage-1 predictions matched exp_04 at max abs diff 0, exp_06 is `NO_MEANINGFUL_DIFFERENCE`, and exp_05 is `REJECTED`.

`experiments/exp_04/results/metrics.json` validation delivered MAE is 36.6723 on 314,308 rows. Test delivered MAE in that file is 35.007 on 52,604 rows. Stage-1 validation is MAE 41.4703, RMSE 58.6198, bias +6.4594, on 218,426 rows. Stage-1 test is MAE 46.4258, RMSE 64.8709, bias +27.8895, on 31,514 rows.

`experiments/exp_04/results/stage1_cache/` is not on disk. `experiments/exp_07/results/stage1_cache/` is on disk and contains `fingerprint.json`, `model_report_stage1.json`, `power_available.parquet`, `power_available_raw.parquet`, `stage1_model.cbm`, `stage1_model.joblib`, `stage1_val_predictions.parquet`, and `stage1_test_predictions.parquet`. Its fingerprint SHA-256 is `0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a`. The stored stage-1 parameters are RMSE, depth 6, learning rate 0.03, `l2_leaf_reg` 3.0, `random_seed` 42, SymmetricTree, `od_wait` 100, cap off, monotone off, sample weights off. That is exp_04's stage-1 configuration. `verbose` is not part of the fingerprint.

`experiments/exp_07/results/metrics.json` stage-1 validation and test MAE, RMSE, and bias equal the exp_04 figures above, on the same row counts. `experiments/exp_07/logs/run_20261211T233820Z_exp_07.log` records `stage1_val_predictions.parquet max abs diff vs exp_04 = 0.0` and the same for the test file. This phase did not recompute that diff.

tune_s1 is closed. Trial 4 validation MAE is 41.3897 and trial 0 is 41.4703, both on 218,426 rows. The gain is 0.0806 kW, below the 0.10 kW bar. `experiments/tune_s1/results/best_params.json` stays as it is. `study_report.json` records its SHA-256 as `254d118c75feb5ed3669f09365a42fa1a476581af62fe9114ef85d45deb51eac`. The saved models under `experiments/tune_s1/results/trial_models/` stay. tune_s1 is a tool and is not a parent. exp_05, exp_06, and exp_07 are not parents.

`tools/experiment_specs.py` still describes exp_09 as a child of exp_08, with `STAGE1_REUSE_FROM` `"exp_08"` and a nested stage-1 depth of 5. That entry is stale. It is not edited in this phase. `LADDER_ORDER` is still exp_01 through exp_07.

## 2. Proposed ladder_state.json diff

Not applied.

The file has one current-experiment record. It does not list exp_09 or later ids, so those ids are unchanged apart from `next`. The three delivered-score fields become null because exp_08 has no delivered MAE. Leaving exp_07's scores under `current: exp_08` would attach the wrong run to the skip.

```diff
--- results/ladder_state.json
+++ results/ladder_state.json
@@ -1,13 +1,13 @@
 {
   "ladder": "v2",
   "phase": 2,
-  "current": "exp_07",
+  "current": "exp_08",
   "parent": "exp_04",
   "last_accepted": "exp_04",
-  "status": "REJECTED",
-  "val_delivered_mae": 36.8344,
-  "test_delivered_mae": 35.0026,
-  "val_delta_vs_parent_kw": 0.1621,
-  "next": "exp_08",
-  "note": "exp_07 validation is 0.1621 kW worse than exp_04, so it is rejected. Stage-1 val and test predictions matched exp_04 with max abs diff 0. exp_06 remains NO_MEANINGFUL_DIFFERENCE and is not a parent. exp_05 is REJECTED. LightGBM reference misses stay open."
+  "status": "SKIPPED_BELOW_STAGE1_BAR",
+  "val_delivered_mae": null,
+  "test_delivered_mae": null,
+  "val_delta_vs_parent_kw": null,
+  "next": "exp_09",
+  "note": "exp_08 was not trained. tune_s1 trial 4 validation MAE 41.3897 versus trial 0 41.4703 on 218426 rows, a gain of 0.0806 kW, below the 0.10 kW bar. best_params.json SHA-256 254d118c75feb5ed3669f09365a42fa1a476581af62fe9114ef85d45deb51eac. Parent stays exp_04. exp_07 remains REJECTED and is not a parent. exp_06 remains NO_MEANINGFUL_DIFFERENCE. exp_05 remains REJECTED. LightGBM reference misses stay open."
 }
```

## 3. exp_09

Parent: exp_04. One modelling change: `USE_OUTAGE_CLF` true. `OUTAGE_MODE` stays `"binary"`, which is already the template value and the exp_04 value. The classifier writes `p_stopped_or_derated_next` onto the stage-2 train, validation, and test files, and stage 2 receives that column as its only added input.

Unchanged from exp_04: stage-1 CatBoost parameters (RMSE, depth 6, learning rate 0.03, `l2_leaf_reg` 3.0, SymmetricTree, iterations 2000, `od_wait` 100, seed 42), stage-1 features, cap off, monotone off, sample weights off, stage-2 parameters and loss (RMSE, depth 6, learning rate 0.03, `l2_leaf_reg` 3.0), `RATIO_MAX` 1.25, seed 42, thread count 8, `CLASSIFIER_OOF` true. No NESO column. No calibrator. No gate.

`STAGE1_REUSE_FROM` is `"exp_07"`. That key is cache identity, not a modelling change. `tools/check_parent_config.py` already lists it in `ALWAYS_ALLOWED`. exp_04's config has no `STAGE1_REUSE_FROM` line. The scientific parent and the cache source are different ids.

No stage-1 fit. If the fingerprint or either prediction check fails, the run stops and asks. It does not train stage 1 unless you approve that fallback separately.

### Folder

`experiments/exp_09/` is a normal ladder directory: `src/` copied from the live template, `config_exp_09.py` in place of `config_template.py`, `main_exp_09.py`, `template_sha256.txt`, then `logs/`, `models/`, and `results/` when it is trained. `models/` receives the copied `stage1_model.joblib` and `stage1_model.cbm`, plus the classifier and stage-2 files this run fits. `results/stage1_cache/` is the copied cache. `results/stage1_reuse.json` is written by the reuse step, before stage 2.

### Config diff

Against the live template, the intended config changes are:

| Key | Template | exp_09 |
| --- | --- | --- |
| `EXPERIMENT_ID` | `"template"` | `"exp_09"` |
| `PARENT` | `None` | `"exp_04"` |
| `STAGE1_REUSE_FROM` | `None` | `"exp_07"` |
| `USE_OUTAGE_CLF` | `False` | `True` |

Against exp_04, the modelling change is `USE_OUTAGE_CLF` false to true. `PARENT` moves from `"exp_03"` to `"exp_04"`. `STAGE1_REUSE_FROM` is added as `"exp_07"`. Stage-1 and stage-2 parameter dicts stay exp_04's dicts. `OUTAGE_MODE`, `CLASSIFIER_OOF`, cap, monotone, and sample weights do not move.

`STAGE2_EXTRA_FEATURES` stays `[]` in the config file. `outage_classifier.py` appends `p_stopped_or_derated_next` at runtime and passes it through `stage2_model_features()`.

The stale `experiment_specs.py` entry must be replaced before the directory is created: parent exp_04, `STAGE1_REUSE_FROM` `"exp_07"`, no depth-5 override, declared change `USE_OUTAGE_CLF` only. That edit is not part of Phase A.

### Files read

`data/raw`, then this experiment's own `results/prepared`. The reuse step reads `experiments/exp_07/results/stage1_cache/**`, exp_07's `results/stage1_val_predictions.parquet`, `results/stage1_test_predictions.parquet`, and `results/metrics.json`. The added identity check reads exp_04's `results/stage1_val_predictions.parquet` and `results/stage1_test_predictions.parquet`.

exp_09 does not read `experiments/tune_s1/` and does not read `best_params.json`.

### Files created

The usual prepared files, forecasts, `metrics.json`, `evaluation.json`, `train_config.json`, and `files_read.txt`. Stage-1 model files are copies, not new fits. New fits are `models/outage_clf.joblib`, `models/outage_clf.cbm`, the stage-2 model files, and `results/prepared/outage_classifier_report.json`. `results/stage1_reuse.json` records the two roles. A nested stage-1 MLflow run logs the copied model. The parent run name is `exp_09` in the shared `experiments/mlflow/mlflow.db` experiment `kelmarsh_wind`.

### Checks, in order

1. exp_09 builds its own prepared stage-1 files, then `reuse_stage1` builds a fingerprint from those files, the exp_09 stage-1 config, library versions, and the bytes of its own `modelling_s1.py`, `features_engineering_s1.py`, `data_splitting_s1.py`, and `data_preprocessing.py`. The SHA-256 must equal the copied exp_07 fingerprint `0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a`. A mismatch stops the run. Stage 1 is not trained.
2. The copied cache predictions must match exp_07's published `stage1_val_predictions.parquet` and `stage1_test_predictions.parquet` at max abs diff 0, and the MAE, RMSE, and bias from those copied files must equal exp_07's `metrics.json` `stage1_power` values. This is the check `reuse_stage1` already implements against its source id.
3. The same copied validation and test predictions must match exp_04's `results/stage1_val_predictions.parquet` and `results/stage1_test_predictions.parquet` at max abs diff 0. This check is not in the current function. The exp_07 log already recorded 0.0 for both files. exp_09 still computes it. A non-zero diff stops the run. Stage 1 is not trained.
4. `stage1_reuse.json` is written before the classifier and before stage 2. Required fields:

```json
{
  "scientific_parent": "exp_04",
  "cache_source": "exp_07",
  "source_fingerprint": "0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a",
  "current_fingerprint": "0f9ba1e07bc61ea361ac2144caed2552c207365d572be31edd6d2e6d753f6f5a",
  "prediction_max_abs_diff_vs_cache_source": {"val": 0.0, "test": 0.0},
  "prediction_max_abs_diff_vs_scientific_parent": {"val": 0.0, "test": 0.0}
}
```

The copied-file SHA-256 map that the function already writes stays. The single `source` field is not used for this run, because one field cannot hold both roles.

### Acceptance

Against exp_04's validation delivered MAE of 36.6723. Accepted only if the validation delivered MAE is at least 0.15 kW better (36.5223 or lower) and the run is not `INCONSISTENT`. `INCONSISTENT` still means validation improved but test delivered MAE is more than 0.1 kW worse, or the stopped-only or derated-only test MAE is more than 10% worse. The validation-improved condition applies to both slice clauses. A result inside 0.15 kW is `NO_MEANINGFUL_DIFFERENCE`, is not accepted, and the ladder continues from exp_04. A result worse by more than 0.15 kW is `REJECTED` and is not a parent. Test does not select the parent.

After a run that writes `results/metrics.json`, including a rejection or `NO_MEANINGFUL_DIFFERENCE`, `results_experiments.ipynb` is updated before the next id. A stop before `metrics.json` does not update the notebook. The final-solution section stays on exp_04 unless this run is accepted.

### Expected time

Stage 1 is not fit. exp_04 `model_report_stage2.json` records one stage-2 fit at 1334.7 s (22.2 min) on 2,207,520 training rows, depth 6, RMSE, and it used 2000 trees. exp_04's notebook wall was 83.8 min against 81.8 min of stage-1 OOF, stage-1 final fit, and this stage-2 fit, so the non-fit overhead on that run was about 2 minutes.

The classifier duration is not in any v2 log. The code fits five chronological OOF models plus one final model, CatBoost Logloss, depth 5, learning rate 0.03, up to 2000 iterations, `od_wait` 100, `auto_class_weights` `"Balanced"`. The only measured depth-5 fit in this project is tune_s1 trial 1 at 533.8 s, against the depth-6 trial 0 at 753.7 s, both on the stage-1 training file of 1,671,694 rows. That ratio is 0.708. Applied to the stage-2 fit, one depth-5 fit on the stage-2 row count would be about 945 s. Five fold fits on about four fifths of the rows plus one full fit would be about 4725 s (79 min). This is a sketch, not a measurement. Logloss, balanced weights, the classifier feature list, and early stopping can move it. The run reports `fit_seconds` from `outage_classifier_report.json`. A working total to plan around is 1334.7 s plus that classifier fit plus a few minutes of preprocessing and stage-2 features: about 1.7 hours if the sketch holds, and longer if the six classifier fits run closer to the depth-6 stage-2 duration.

### Leakage

`CLASSIFIER_OOF` is true and exp_09 does not change it.

Training rows written onto `stage2_train.parquet` are out-of-fold. `chronological_fold_map` assigns five chronological timestamp bins, the same helper stage 1 uses. Each held-out bin is scored by a model fit on the other training bins. Stage 2 trains on those held-out probabilities, not on in-sample probabilities from a model that saw the same training row.

Each of those fold models, and the final model, calls `fit(..., eval_set=val_pool, use_best_model=True)`. The 2023 validation labels choose the iteration. They do not supply the numeric probability written on a training row. That probability is still the held-out fold's prediction.

Validation and test probabilities are not out-of-fold. They come from one final model fit on all labelled training rows and early-stopped on the validation pool. The classification threshold is then chosen by validation F1 on `OUTAGE_THRESHOLD_GRID`. The report note in `outage_classifier.py` says test is not used for that threshold. Stage 2 early-stops on the same validation rows whose classifier feature was produced by a model that already used those labels for early stopping.

The label `is_stopped_or_derated_next` is `state` at the target timestamp being in `{"stopped", "derated"}`. It is not shifted past the target. `state` itself is not a classifier feature. `state_label_lag1` is `state.shift(1)` within the turbine. The power-based stop and derate flags are computed and written into the agreement report. The code comment says they are not merged into the training label.

`power_available` is a classifier feature. It is joined from `power_available.parquet`. `features_engineering_s2.py` describes that series as the stage-1 prediction, OOF on the training period. exp_09 uses the copied series and does not refit it. `power_actual` is not in `BASE_OUTAGE_FEATURES`.

### Template change

One change is required. The live `reuse_stage1` writes a single `source` and compares predictions only to that source. The read guard's parent-prediction branch is an `elif` after `STAGE1_REUSE_FROM`, so with the cache source set it does not allow exp_04's prediction parquets.

Phase B, after approval, changes the live template only as follows:

- `stage1_cache.py`: keep the fingerprint refusal and the cache-source prediction check. Add the exp_04 max-abs-diff check on both prediction files. Write `scientific_parent` and `cache_source` as separate fields, with the two diff maps named above. Do not train stage 1 on failure.
- `utils.py`: when `STAGE1_REUSE_FROM` is set, still allow that source cache, its two prediction files, and its `metrics.json`, and also allow the scientific parent's two stage-1 prediction parquets. Archive paths stay refused.

exp_00 through exp_06 stay on `experiments/_template_frozen/src`. exp_07 stays on `experiments/_template_frozen_exp07/src`. Those freezes are not edited. tune_s1 was copied from the live template, and its checker allows no template-module diff. Phase B copies the updated `stage1_cache.py` and `utils.py` into `experiments/tune_s1/src/` so that checker still passes. tune_s1 has `STAGE1_REUSE_FROM` none, so the new branch does not run there. No other template module needs an edit. `main_template.py` already calls `reuse_stage1(STAGE1_REUSE_FROM)` at step 5 and the classifier at step 8.

### Risks

The fingerprint includes prepared-file content digests, the four module hashes, and `library_versions()`. Any one of those differing from the stored exp_07 fingerprint aborts reuse. The likely causes are a template edit to one of the four stage-1 modules since exp_07 was copied, or a package version drift. This phase did not re-hash those modules and did not rebuild the prepared files.

The read-guard edit is load-bearing. Without it, the exp_04 diff check cannot open the parent parquets and the run stops before stage 2. That is the correct failure if the edit is missing. It is not a reason to skip the check.

Validation is used twice: classifier early stopping and threshold, then stage-2 early stopping on a feature that already saw those labels. Training-row probabilities are out-of-fold, so this is not in-sample leakage on the stage-2 training rows. It can still make the validation delivered MAE look better than a classifier that never saw 2023.

The classifier adds one column to a stage-2 model that previously had none. A gain under 0.15 kW is `NO_MEANINGFUL_DIFFERENCE` and exp_04 stays the parent.

`experiment_specs.py` still says exp_09's parent is exp_08 and stage-1 depth is 5. Generating from that entry would not be this experiment.

### tune_s2, not started

tune_s2 runs only after exp_09 has a status. It is a tool and is not a parent.

If exp_09 is accepted, tune_s2's scientific parent is exp_09 and its stage-1 cache is `experiments/exp_09/results/stage1_cache/`, the copy this run stored after the checks. The classifier is fit once from that accepted run's stage-1 series and then held fixed. It is not fit inside a trial.

If exp_09 is not accepted, tune_s2's scientific parent is exp_04 and its inputs have no classifier column. exp_04 has no `stage1_cache`. The cache source is `experiments/exp_07/results/stage1_cache/`, under the same rule as exp_09: fingerprint match, prediction max abs diff 0 against exp_04, and the two roles stored separately. It does not train stage 1 inside the study.

## 4. Not verified in this phase

- The exp_07 fingerprint was not rebuilt, and the four source-module hashes were not recomputed against the live template.
- The max abs diff against exp_04 was not recomputed. The recorded exp_07 log lines are the evidence on disk.
- No classifier fit has been timed on this ladder. The 4725 s figure is a sketch from the depth-5 to depth-6 ratio and the stage-2 fit.
- `best_params.json` was not re-hashed here. The SHA-256 above is the one stored in `experiments/tune_s1/results/study_report.json` after the study.
- The stale exp_09 spec in `experiment_specs.py` was read and left unchanged.
