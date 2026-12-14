# Plan: Optuna tuning on ladder v2

Parent rule from 2026-12-13: after a finished experiment, write `RULE_STATUS` from the 0.15 kW rule and stop. The parent of the next step changes only when the user says so. The rule is the reported status, not an automatic gate. This supersedes sentences below that continue the ladder from the last accepted experiment without asking. tune_s1 stays closed. The tune_s2 study that may run is the one in `PLAN_TUNE_S2.md`, with parent exp_09 by user decision, and it is not started here.

Approved with the amendments in the next section. Those amendments replace any conflicting sentence below.

## Approved amendments

1. If exp_08 is not accepted, exp_09 and tune_s2 may reuse `experiments/exp_07/results/stage1_cache/`, provided its fingerprint matches the required stage-1 configuration and the prediction identity checks are max abs diff 0. exp_04 remains the scientific parent. exp_07 is only the cache source. `stage1_reuse.json` records those roles separately.
2. tune_s1 does not prune.
3. Trial 0 is exp_04's unchanged parameters, with the reproduction checks. Trial 1 is those parameters with only depth changed to 5. The pilot is exactly 3 trials, including these two. The third trial is the first sampled startup trial.
4. The target is 20 trials total per study, including the pilot, not 20 additional trials. The pilot reports measured timings and projections for both 20 and 30 total trials. The final budget is proposed after the pilot and waits for approval.
5. `TUNING_PARAMS_SHA256` is a literal in the frozen experiment config, next to `TUNING_SOURCE`. exp_08 and exp_10 do not read the tuning folder at runtime. `train_config.json` does not otherwise copy config constants. `main_template.py` now adds those two literals to the train-config payload when the config defines them. The template was frozen for exp_07 before that edit.
6. There is no post-study refit. Each completed trial saves the exact model used for its validation objective under `results/trial_models/`, with the trial number, effective parameters, best iteration, validation MAE, and feature schema. Trials do not read 2024. After the full study, the best trial and the top 5 are chosen on validation only, and `best_params.json` is written before any 2024 scoring. The top 5 saved models are then scored on 2024 for information. Test scores do not change the selected trial, the ranking, or the frozen parameters. Model-file sizes are reported after the pilot. Saved models are not deleted without a separate approval. `models/README.md` points at `results/trial_models/` and does not hold the trial models. exp_08 and exp_10 still train from scratch, or from the stage-1 cache, only after their own approval.

Phase A of the original draft is closed. Phase B is the 3-trial tune_s1 pilot. The full study, exp_08, `ladder_state.json`, power settings, commits, and deletions stay stopped.

This replaces the exp_08–exp_16 depth-5 / classifier / NESO sequence in `PLAN_EXP_07_16.md`. The rules already approved there stay: CatBoost only, one shared MLflow store, stage-1 cache reuse with a content-digest fingerprint, `NO_MEANINGFUL_DIFFERENCE` is not accepted and the ladder continues from the last accepted experiment, `INCONSISTENT` stops and asks, the 0.15 kW validation rule, and test is reporting only.

## 0. Blocker before Phase B

`.venv_cleanup` is not on disk. `RERUN_PLAN_V2.md` records that it was removed on 2026-12-10. The training environment `.venv_wind_energy` has CatBoost 1.2.10 and does not have an `optuna` module (`importlib.util.find_spec("optuna")` is `None`). No version can be reported. Optuna was not installed.

Phase B does not start until you name an environment that already contains Optuna, or you explicitly say to install it. This plan does not install it.

Because Optuna is not installed, `optuna.integration.CatBoostPruningCallback` was not imported. Phase B checks that import in the environment you approve. If the import fails, the studies run with no pruning, and the report says so.

## 1. State that was read

`results/ladder_state.json` already says:

| Field | Value |
| --- | --- |
| ladder | v2 |
| current | exp_07 |
| parent | exp_04 |
| last_accepted | exp_04 |
| status | REJECTED |
| val_delivered_mae | 36.8344 |
| test_delivered_mae | 35.0026 |
| val_delta_vs_parent_kw | 0.1621 |
| next | exp_08 |

The note says exp_07 is 0.1621 kW worse than exp_04, the stage-1 val and test predictions matched exp_04 with max abs diff 0, exp_06 is `NO_MEANINGFUL_DIFFERENCE` and is not a parent, exp_05 is `REJECTED`, and the LightGBM reference misses stay open.

Phase B does not rewrite this file. Those three fields are already `exp_07` / `REJECTED`, parent `exp_04`, next `exp_08`. A note that exp_08 is now the tuned-parameter step, rather than the old depth-5 step, waits until you ask for it.

Delivered MAE from each `metrics.json` (validation / test):

| Experiment | Val | Test | Rule result |
| --- | ---: | ---: | --- |
| exp_04 | 36.6723 | 35.007 | Best accepted. The file stores test MAE as 35.007 |
| exp_05 | 37.238 | 35.209 | REJECTED. Validation is 0.5657 kW worse than exp_04 |
| exp_06 | 36.7865 | 35.3352 | NO_MEANINGFUL_DIFFERENCE. Validation is 0.1142 kW worse than exp_04 |
| exp_07 | 36.8344 | 35.0026 | REJECTED. Validation is 0.1621 kW worse than exp_04 |

Parent of every new step, until one is accepted, is exp_04. exp_05, exp_06, and exp_07 are not parents.

`experiments/exp_07/results/stage1_cache/` does exist. It contains `fingerprint.json`, `model_report_stage1.json`, `power_available.parquet`, `power_available_raw.parquet`, `stage1_model.cbm`, `stage1_model.joblib`, `stage1_val_predictions.parquet`, and `stage1_test_predictions.parquet`.

`experiments/exp_04/results/stage1_cache/` does not exist. exp_04 still has `results/prepared/` and `results/stage1_val_predictions.parquet` because cleanup never ran. exp_08 trains stage 1 from scratch anyway (`STAGE1_REUSE_FROM` is `None`, and the parameters will differ from exp_04). exp_08 does not read the exp_07 cache. That cache belongs to a rejected run.

No `decision.json` exists. Statuses above are the selection rule applied to `metrics.json`.

## 2. Rules that stay

Shared with exp_04 unless a later accepted step changes them: train all turbines 2016–2022, validation all turbines 2023, test turbine 2 2024, seed 42, CatBoost `thread_count` 8, 5 chronological timestamp OOF folds on a ladder training run, delivered = `clip(stage1 × correction, 0, 2150)`, correction clip `[0, 1.25]`, `APPLY_STAGE1_CAP` false, both backends CatBoost.

MLflow stays one store: `experiments/mlflow/mlflow.db`, experiment name `kelmarsh_wind`. `tune_s1` and `tune_s2` are run names in that experiment, with one nested run per trial. They do not get their own `mlflow.db`. Ladder steps still write models under their own `models/`. The tuning folders' `models/` directory holds a README only.

Selection of exp_08 and exp_10 is validation delivered MAE only.

| Status | Rule |
| --- | --- |
| ACCEPTED | Validation MAE at least 0.15 kW better than the parent, and not INCONSISTENT |
| NO_MEANINGFUL_DIFFERENCE | Validation change within 0.15 kW. Not accepted. Record it and continue. Parent stays the last accepted experiment |
| REJECTED | Validation worse by more than 0.15 kW. Parent unchanged |
| INCONSISTENT | Validation improves, but test delivered MAE is more than 0.1 kW worse, or stopped-only or derated-only test MAE is more than 10% worse. Do not accept. Stop and ask |

A rejected or `NO_MEANINGFUL_DIFFERENCE` run never becomes the parent. Later steps drop that change and keep the last accepted parent's parameters. A later step that needs a feature the parent does not have still stops and asks.

`tune_s1` and `tune_s2` are tools. Status `TOOL`. They are never parents and never appear in `LADDER_ORDER`.

After each successful exp_08–exp_17 run that writes `results/metrics.json`, including `REJECTED` and `NO_MEANINGFUL_DIFFERENCE`, update `results_experiments.ipynb` before the next id is launched. A collapse that stops before `metrics.json` does not update the notebook. The final-solution section changes only when a run is accepted.

## 3. Where 41.4703 comes from

exp_04 `val.stage1_power` is MAE 41.4703 on 218,426 rows. That is not an OOF score.

Verified in the current template, which exp_04's stage-1 code matched before the exp_07 edits, and which exp_07's rebuild matched with max abs diff 0:

1. `TRAIN_END` is 2023-01-01 UTC and `VAL_END` is 2024-01-01 UTC.
2. `stage1_frame` keeps normal, unconstrained rows with non-null non-negative `power_actual` and `ws`. `stage1_train.parquet` is those rows before `TRAIN_END`. `stage1_val.parquet` is those rows in 2023.
3. The final stage-1 model is one `fit_regressor` on that training file with `eval_frame` equal to the 2023 file, `use_best_model=True`, and `od_wait` 100. The five OOF fits write training-period predictions for stage 2. They are not the model that is saved, and they are not what `val.stage1_power` measures.
4. `prediction.py` loads that saved model and predicts `stage1_val.parquet`. `evaluation.stage1_power` is `regression_metrics` on those rows (null actual or prediction dropped, MAE rounded to 4 d.p.).

`tune_s1` uses that same single fit and the same 218,426-row MAE. It does not run the five OOF fits. Trial 0 passes the exp_04 `CATBOOST_PARAMS_STAGE1` dict unchanged: RMSE, depth 6, `learning_rate` 0.03, `l2_leaf_reg` 3.0, `grow_policy` SymmetricTree, iterations 2000, `od_wait` 100, `random_seed` 42, `thread_count` 8. It does not add `random_strength` or `border_count`. Those keys are absent on exp_04, so adding the documented defaults (1 and 254) is not how trial 0 is enqueued.

Trial 0 must come back at 41.4703 within 0.01 kW. The same comparison also reports the max absolute difference against `experiments/exp_04/results/stage1_val_predictions.parquet`. If the MAE gap is larger than 0.01, or the max absolute difference is not 0, stop and report both numbers. Do not run the other two pilot trials.

`PARENT` on the tool config is `exp_04` so the existing read guard can allow those prediction files. `STAGE1_REUSE_FROM` stays `None`. The study calls `fit_regressor`. It does not call `modelling_s1.run()`, so it does not write a stage-1 cache and does not pretend to be a ladder parent.

## 4. Search space

Source: CatBoost training-parameter docs (https://catboost.ai/docs/en/references/training-parameters/common), read for this plan. CPU, `grow_policy=SymmetricTree`, loss RMSE.

Searched, because CatBoost uses them in this setup:

| Parameter | tune_s1 | tune_s2 |
| --- | --- | --- |
| depth | 4 to 8, integer | 4 to 8, integer |
| learning_rate | 0.03 to 0.10, log | 0.02 to 0.10, log |
| l2_leaf_reg | 1 to 30, log | 1 to 30, log |
| random_strength | 0.1 to 10, log | 0.1 to 10, log |
| border_count | 128 or 254 | 128 or 254 |

`random_strength` is a CPU split-score multiplier. The documented default is 1. `border_count` is the number of splits for numerical features. The documented CPU default is 254. Both are used with SymmetricTree. GPU is not used. The GPU default of `border_count` is 128 and is irrelevant here.

Fixed on every trial, including trial 0: loss RMSE, `grow_policy` SymmetricTree, iterations 2000, `od_type` Iter, `od_wait` 100, `use_best_model=True`, `random_seed` 42, `thread_count` 8, monotone off, no sample weights. Stage 2 does not switch to Quantile. exp_07 rejected that loss.

Excluded from the search because CatBoost does not use them with SymmetricTree on CPU:

| Parameter | Why it is excluded |
| --- | --- |
| `max_leaves` / `num_leaves` | Lossguide only |
| `min_data_in_leaf` / `min_child_samples` | Lossguide and Depthwise only |
| `bootstrap_type=Poisson` | GPU only |
| `bagging_temperature` | Used only when `bootstrap_type` is Bayesian. For CPU regression the documented default bootstrap is MVS, with `subsample` 0.8. Bayesian bagging is not turned on |
| `task_type=GPU` | The ladder is CPU |

Not searched, and not invalid: `subsample` (the MVS default 0.8 stays), `rsm`, and `depth` above 8. CPU allows depth up to 16. The approved range stops at 8. The stage-1 learning-rate floor is 0.03, which is exp_04's value, so the search cannot try a slower stage-1 rate. A cheaper protocol, if the pilot is too long, would raise that floor or cut iterations, and waits for a separate approval. Rows are not subsampled.

Sampler: TPE, seed 42, `n_startup_trials` 10, direction minimize. Trial 0 is enqueued with the parent parameters, so it is the first completed trial and counts toward the 10 startup trials. A 3-trial pilot is trial 0 plus two startup samples. TPE does not start until 10 trials have completed. Storage is SQLite with `load_if_exists=True`: `experiments/tune_s1/results/optuna_stage1.db` and `experiments/tune_s2/results/optuna_stage2.db`. The pilot trials stay in that file. The full study resumes them. It does not create a second study.

Pruning, if the callback imports, reports CatBoost's eval metric. That metric is RMSE, because the loss is RMSE and `eval_metric` is not set. Setting `eval_metric=MAE` would change early stopping and can make trial 0 miss 41.4703, so it is not set. A pruned trial is pruned on RMSE, while the study objective is MAE. That can drop a trial that would have won on MAE. If you would rather have no pruning than that mismatch, say so before Phase B. Otherwise Phase B uses the callback when the import works, and says so either way.

Nothing from 2024 enters the objective. After the full study, the top 5 trials are refit once each and scored on the test split for information. Those five refits are not part of the pilot. The best trial is the best validation score. Test does not break a tie.

Both studies write `best_params.json`, the top 5 trials, `trials.csv`, parameter importance, an optimization-history plot, the SQLite file, and `results/README.md`. The same artifacts are logged on the parent MLflow run. Trial models are not kept.

The machine stays awake for a full study. The earlier v1 e05 run was killed by a reboot. Phase C (and the stage-2 full study) sets the AC sleep timeout aside for the run and restores it afterwards. That is not done in Phase A or in the 3-trial pilot unless you ask.

## 5. tune_s1

Not a ladder step. Parent for the enqueue and the trial-0 check: exp_04. Status `TOOL`.

What changes: nothing in the ladder. The study searches the stage-1 space in §4.

Files created: `experiments/tune_s1/src/` as byte copies of the live template modules, plus `optuna_stage1.py`, `config_tune_s1.py`, and `main_tune_s1.py`. Also `logs/`, `models/README.md`, and `results/` (`optuna_stage1.db`, `best_params.json`, `trials.csv`, top-5 file, importance plot, history plot, `README.md`).

Files read: `data/raw` while the tool builds its own prepared stage-1 files once; then only `experiments/tune_s1/results/prepared/stage1_train.parquet` and `stage1_val.parquet` inside a trial. Trial 0 also reads exp_04 `results/metrics.json` and `results/stage1_val_predictions.parquet`. It does not read exp_07. It does not read 2024 until the post-study top-5 report.

One-time setup is preprocessing, stage-1 features, and the stage-1 split. On the exp_07 log that block ran from 00:38:20 to the first fit at 00:40:24.

Expected time, using exp_04 `model_report_stage1.json` `final_fit_seconds` 1185.5 (the OOF 2386.9 s is not part of a trial):

| | Time |
| --- | ---: |
| One trial at the exp_04 final-fit duration | 1185.5 s (19.8 min) |
| Pilot, 3 trials | 3556.5 s (59.3 min), plus the one-time setup |
| 30 trials at that same duration | 35565 s (9.88 h) |

Depth 8 was not measured and can be slower. A higher learning rate can stop earlier than 1185.5 s. The pilot replaces this projection with measured seconds per trial. If that projection is too long, the report proposes a cheaper protocol and waits. It does not subsample rows and it does not start the full study.

Objective: stage-1 validation MAE on the 218,426 rows, rounded to 4 d.p. the same way as `regression_metrics`. Full training file. Monotone off. No sample weights.

After the full study, keep the top 2 trials, not only the best. exp_08 uses the best. Training the second as its own experiment needs your approval. If the best trial's stage-1 validation MAE is less than 0.10 kW better than trial 0 (41.4703), report it and ask whether to run exp_08 at all. Do not generate exp_08 in that case until you say so.

## 6. exp_08

Parent: exp_04. One change: stage-1 CatBoost parameters frozen from `tune_s1/results/best_params.json`. This replaces the old depth-5 step. The current `experiment_specs.py` entry that still says depth 5 is replaced in Phase D, before the directory is created. It is not edited in Phase A.

`STAGE1_REUSE_FROM` is `None`. Stage 1 is trained with the full ladder path: five OOF folds plus the final fit. That run writes `results/stage1_cache/`. Stage 2 stays RMSE, depth 6, `learning_rate` 0.03, `l2_leaf_reg` 3.0. Loss stays RMSE. Monotone stays off. No sample weights. No classifier. Cap stays off. `RATIO_MAX` stays 1.25.

exp_08 does not import Optuna and does not read the tuning folder at run time. Phase D copies the chosen values into `config_exp_08.py` as literals, including `random_strength` and `border_count` when the best trial set them. `TUNING_SOURCE = "tune_s1"`. The SHA-256 of `best_params.json` is stored in `results/train_config.json` (see §11). Reproducing exp_08 does not require Optuna or the study database.

Files created: the usual experiment tree from the live template, then `results/` and `models/` when you train it. Phase D stops before training.

Files read: `data/raw` and its own prepared files. The identity check against exp_04 does not apply, because the stage-1 signature changes. The read of exp_04 predictions is only for tools that still have the parent's signature. exp_08 must not require max abs diff 0 against exp_04.

Expected fit time if the chosen parameters train like exp_04: OOF 2386.9 s + final fit 1185.5 s + stage 2 1334.7 s = 4907.1 s (81.8 min), plus preprocessing. exp_04's wall clock on the notebook table was 83.8 min. Depth 8 or a lower learning rate was not measured.

Acceptance: validation delivered MAE at least 0.15 kW better than 36.6723, and not `INCONSISTENT`. Otherwise exp_04 stays the parent and keeps its stage-1 parameters. The ladder continues. The separate stage-1 gate of §5 still applies first: a stage-1 gain under 0.10 kW does not reach this training run unless you approve it.

## 7. exp_09

Parent: the last accepted experiment after exp_08. On the all-accepted path that is exp_08. If exp_08 is not accepted, the parent is exp_04, and §13 says to stop before creating this directory.

One change: `USE_OUTAGE_CLF` true, `OUTAGE_MODE` `"binary"`. Stage 1 is not trained. `STAGE1_REUSE_FROM` is that parent. The copy is the existing reuse path: fingerprint check, new mtimes, model files copied into this experiment's `models/`, uncalibrated predictions max abs diff 0, then a nested stage-1 MLflow run. The classifier is trained here. Its probability column is appended at runtime. Stage-2 parameters stay the parent's, which are still RMSE unless exp_08 changed only stage 1.

Files read: the parent's `results/stage1_cache/**`, that parent's `stage1_val_predictions.parquet` and `stage1_test_predictions.parquet`, and that parent's `metrics.json` for the reuse check. Plus `data/raw` for the stage-2 feature build.

Expected time: no stage-1 fit. One stage-2 fit at the exp_04 measurement is 1334.7 s, plus a classifier fit that has not been measured on this ladder. Do not invent that duration.

Acceptance: the same 0.15 kW rule against this parent. If it is not accepted, later steps do not get the binary probability column.

Stop and ask if the parent has no binary classifier and a later step needs one. This step is that classifier. It itself stops if the parent has no `stage1_cache` (§13).

## 8. tune_s2

Not a ladder step. It runs only after exp_09 has a status. Status `TOOL`.

Parent: the last accepted experiment at that moment. If exp_09 was accepted, that is exp_09, and the binary probabilities are computed once and then fixed for every trial. The classifier is not fit inside a trial. If exp_09 was not accepted, the study tunes the parent's stage-2 inputs, with no classifier column. Re-tuning stage 2 after NESO is not part of this plan. It is optional and would need a separate approval.

Stage-1 predictions and the OOF series come from that parent's `stage1_cache`, copied in, passed through `_check_read`, and checked with the content fingerprint. A fingerprint mismatch refuses the study. It does not train stage 1 as a fallback.

Objective: validation delivered MAE of the full chain, the same selection metric, rounded to 4 d.p. Trial 0 uses the parent's `CATBOOST_PARAMS_STAGE2` unchanged and must reproduce that parent's validation delivered MAE. The stop rule is the same shape as tune_s1: tolerance 0.01 on the MAE, and report the difference. For a parent whose delivered MAE was produced by this same code, the expected difference is 0. If it is not, stop.

Search space: §4, stage-2 column. Loss stays RMSE.

Anti-overfitting check, reported for trial 0 and for the best trial, not used as the objective: validation delivered MAE on January–June 2023 and on July–December 2023. The cut is 2023-07-01 UTC, on the same non-null delivered rows as `val.delivered_power`. The best trial must beat trial 0 in both halves. If it does not, report it as not robust and ask. Do not freeze those parameters into exp_10 until you say so.

Files created: `experiments/tune_s2/` in the same shape as tune_s1, with `optuna_stage2.py` and `results/optuna_stage2.db`.

Expected time, using exp_04 stage-2 `fit_seconds` 1334.7:

| | Time |
| --- | ---: |
| One trial | 1334.7 s (22.2 min) |
| Pilot, 3 trials | 4004.1 s (66.7 min) |
| 30 trials at that duration | 40041 s (11.12 h) |

The classifier, if it is on, is fit once before the trials. That duration is unmeasured. The pilot is what proposes the trial count and, if needed, a higher learning-rate floor. A floor of 0.02 can make a trial slower than 22.2 min. The full study waits for your approval of that count.

Top 5 get a test delivered MAE after the study, by refit, for information only.

## 9. exp_10

Parent: the last accepted experiment after tune_s2. On the all-accepted path that is exp_09.

One change: stage-2 CatBoost parameters frozen as literals from `tune_s2/results/best_params.json`. `TUNING_SOURCE = "tune_s2"`. The SHA-256 of that file is stored in `train_config.json`. No Optuna import at run time. `STAGE1_REUSE_FROM` is the parent. Stage 1 is not trained. If the parent has the binary classifier, exp_10 trains that classifier again on the reused stage 1 (probabilities are not copied from the study) and then fits stage 2 with the frozen parameters. The study's "fit the classifier once" rule is only inside tune_s2.

Acceptance: validation delivered MAE at least 0.15 kW better than this parent, and not `INCONSISTENT`. Otherwise the parent keeps its stage-2 parameters and the ladder continues.

Expected fit time: one stage-2 fit. At the exp_04 measurement that is 1334.7 s, plus the unmeasured classifier fit when the classifier is on, plus prediction and evaluation.

## 10. exp_11 to exp_17 (specs only, not generated)

Parents below are the all-accepted path. If a step is not accepted, the next directory is not created until its spec is revised to the last accepted parent and that parent's parameters.

| Id | Was | Change | Stage 1 | Stop and ask |
| --- | --- | --- | --- | --- |
| exp_11 | exp_10 | `OUTAGE_MODE` `"derate_extra"` | Reuse parent cache | Parent must be an accepted binary classifier |
| exp_12 | exp_11 | `OUTAGE_MODE` `"multiclass"`, replacing the binary column with the three probabilities | Reuse | Parent must have the binary classifier |
| exp_13 | exp_12 | `GATED_CORRECTION` true | Reuse | Needs `p_stopped_or_derated_next`. If exp_12 was accepted, do not launch until you say how the gate should see the multiclass columns. The normal branch keeps the parent's stage-2 loss, which stays RMSE unless exp_10 was accepted |
| exp_14 | exp_13 | `USE_STAGE1_CALIBRATOR` true. Option A: reuse, max abs diff 0 on the uncalibrated copy, write that in `stage1_reuse.json`, then calibrate. Final stage-1 metrics are expected to differ | Reuse | No |
| exp_15 | exp_14 | `STAGE1_SAMPLE_WEIGHT` true. Weight 2 on target-time `wind_speed` in `[6, 10)`, weight 1 outside. Same column and edges as now | Retrain with the last accepted stage-1 parameters. No new search. `STAGE1_REUSE_FROM` None | No |
| exp_16 | exp_15 | `NESO_PRESET` `"small"` | Reuse if the fingerprint matches | No |
| exp_17 | exp_16 | `NESO_PRESET` `"full"` | Reuse | If exp_16 was accepted, exp_17 must also beat exp_16 by at least 0.15 kW. If exp_16 was not accepted, that extra bar does not apply |

`LADDER_ORDER` gains an id only when that directory is created. exp_11–exp_17 are not created in Phases B–D.

## 11. Template changes

One change is required, and it is not done in Phase A.

`main_template.py` builds the `extra` dict passed to `write_train_config`. That is the only place a new `train_config.json` field can be added without a per-experiment copy of `main`. exp_08 and exp_10 are allowed to differ from the template only in `config_exp_XX.py`. Their `main` files have to stay byte-identical to the template.

The change, when you approve Phase D: if the config defines `TUNING_SOURCE`, hash `experiments/<TUNING_SOURCE>/results/best_params.json` and add `tuning_source` plus `tuning_params_sha256` to `extra`. Experiments that do not define `TUNING_SOURCE` write the same `train_config.json` as today.

That edit would make the live template differ from exp_07. Before editing it, freeze the current template the same way exp_00–exp_06 are pinned to `experiments/_template_frozen/src`, and point the exp_07 consistency check at that freeze. exp_07's sources are not edited.

`check_parent_config.ALWAYS_ALLOWED` gains `TUNING_SOURCE` and `TUNING_PARAMS_SHA256` so those bookkeeping keys are not a second scientific change. The declared change for exp_08 is each `CATBOOST_PARAMS_STAGE1` key whose literal differs from exp_04. For exp_10, the same for `CATBOOST_PARAMS_STAGE2`. The values are not known until the studies finish.

`check_experiment_consistency.py` gains a tune-tool exception, same idea as exp_00. Compared with the live template, the only allowed differences are `config_tune_s1.py` or `config_tune_s2.py`, `main_tune_s1.py` or `main_tune_s2.py`, and the extra module `optuna_stage1.py` or `optuna_stage2.py`. No template module is omitted if the copy is complete. If a module is omitted, it is listed in that exception and any other extra or missing file is a failure. Nothing else may differ. The tools are not in `LADDER_ORDER`.

No other template change. The reuse path, fingerprint, collapse guard, and shared MLflow paths stay as they are.

## 12. Config diffs

The live template already matches exp_04's modelling defaults: stage-1 RMSE depth 6, stage-2 RMSE depth 6, cap off, monotone off, classifier off, `STAGE1_REUSE_FROM` None. Numeric tuned values are unknown until Phase C. The keys that are allowed to move are listed here.

exp_08 against the template and against exp_04 (those two match on the modelling keys):

| Key | Template and exp_04 | exp_08 |
| --- | --- | --- |
| `EXPERIMENT_ID` | `template` / `exp_04` | `exp_08` |
| `PARENT` | `None` / `exp_03` | `exp_04` |
| `CATBOOST_PARAMS_STAGE1` | RMSE, depth 6, learning rate 0.03, `l2_leaf_reg` 3.0, no `random_strength`, no `border_count` | Literals from the best tune_s1 trial. Any key that still equals exp_04 is not a diff |
| `CATBOOST_PARAMS_STAGE2` | RMSE, depth 6, learning rate 0.03 | Unchanged |
| `STAGE1_REUSE_FROM` | `None` | `None` |
| `TUNING_SOURCE` | absent | `"tune_s1"` |

exp_09 against the template, and against its parent once that parent is known:

| Key | Template | exp_09 |
| --- | --- | --- |
| `USE_OUTAGE_CLF` | `False` | `True` |
| `OUTAGE_MODE` | `"binary"` | `"binary"` (unchanged) |
| `STAGE1_REUSE_FROM` | `None` | parent id |
| `STAGE2_EXTRA_FEATURES` | `[]` | `[]` in the file. The classifier appends `p_stopped_or_derated_next` at runtime |
| Stage-1 and stage-2 params | exp_04 defaults | The parent's, including exp_08's frozen stage-1 params if exp_08 was accepted |

The declared modelling change is `USE_OUTAGE_CLF`. `STAGE1_REUSE_FROM` stays in `ALWAYS_ALLOWED`.

exp_10 against the template and against its parent:

| Key | Parent | exp_10 |
| --- | --- | --- |
| `CATBOOST_PARAMS_STAGE2` | Parent's stage-2 dict (RMSE unless a later accepted step changed it; on the current path it is still RMSE) | Literals from the best tune_s2 trial |
| `CATBOOST_PARAMS_STAGE1` | Parent's | Unchanged |
| `STAGE1_REUSE_FROM` | `None` or the previous source | This parent |
| `TUNING_SOURCE` | absent | `"tune_s2"` |
| `USE_OUTAGE_CLF` | Whatever the parent has | Unchanged |

## 13. Ambiguities

These are not resolved by the code or by this plan. Phase B can still build tune_s1 after you answer §0. The items below block later steps, not the stage-1 pilot.

1. Optuna's environment (§0). Phase B waits.
2. If exp_08 is not accepted, exp_09's parent is exp_04, and exp_04 has no `stage1_cache`. exp_07's cache matches exp_04's stage-1 predictions with max abs diff 0, but exp_07 is rejected and is not a reuse source unless you explicitly allow it. Stop before exp_09 and ask. Do not point `STAGE1_REUSE_FROM` at exp_07.
3. tune_s2 has the same hole. If the last accepted parent has no cache, the study cannot copy one. exp_04's `results/prepared/power_available.parquet` is still on disk, but it is not a fingerprint cache and the read guard does not treat it as one. Stop and ask. Do not invent a cache by training stage 1 inside the study.
4. CatBoost trial-0 identity is expected, because exp_07's full rebuild matched exp_04 at max abs diff 0, but it is not guaranteed for a fresh process. The stop rule in §3 is the check. The tolerance is not widened if it fails.
5. The pruning callback, if it exists, prunes on RMSE (§4). Say if you want it off.
6. A stage-1 win does not imply a delivered-MAE win. exp_06 is the example: its validation delivered MAE was 0.1142 kW worse than exp_04. That is why §5 keeps the second stage-1 trial and why exp_08 can still be rejected.
7. `gated_stage2.py` still requires the binary probability. An accepted exp_12 removes that column. exp_13 does not retarget the gate in this plan.
8. Classifier fit time, depth-8 fit time, and Quantile stage-2 time are unmeasured. Quantile is not used. The plans in §5–§9 use only 2386.9 s, 1185.5 s, and 1334.7 s.

## 14. Later phases (not started)

Phase B: build `tune_s1` only, run exactly 3 trials, report seconds per trial and the projected time for 30 trials and for whatever count you name, then stop.

Phase C: after you approve the count, finish the study, report the top 5, the plots, the half of §5 about the 0.10 kW stage-1 bar, and stop. Do not generate exp_08 if that bar is missed.

Phase D: generate exp_08 with the frozen literals, show the consistency and parent-config diffs, and stop before training.

tune_s2 repeats B–C after exp_09 has a status. exp_10 repeats Phase D after that study. exp_11–exp_17 are not generated here.
