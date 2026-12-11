# exp_00 plan

Amendment, 11 Dec 2026. This replaces the persistence definition and the acceptance check. The first run used a clipped full-series shift and failed the old checks (validation 314,240 rows at 94.3191 kW, test 52,598 rows at 98.4066 kW). Those reference numbers stay. The code is not adjusted until this amendment is approved.

exp_00 is a reference, not a ladder step. Status `REFERENCE`. No parent. It is never written into `results/ladder_state.json`. No `decision.json`. No bootstrap against a parent. exp_00 code does not read `experiments/exp_01`.

Phase B starts only when no `main_exp_*` process is running. The check is the process list, not the open terminals: a command line that contains `main_exp_` blocks the run.

## 1. Files Phase B will create

Only under `experiments/exp_00/`, plus `tools/compare_exp00_to_exp01.py`. No file under `experiments/exp_01` … `experiments/exp_06`, `archive/`, or `results/ladder_state.json` is edited. `README_EXPERIMENTS.md` and `results/experiments_expanded.csv` are not written in this phase.

| Path | Role |
| --- | --- |
| `experiments/exp_00/README.md` | Task, definition, split, metrics, results, limits, files |
| `experiments/exp_00/src/config_exp_00.py` | Copy of `config_template.py` with the exp_00 settings below |
| `experiments/exp_00/src/main_exp_00.py` | Orchestrator. Not a copy of `main_template.py` |
| `experiments/exp_00/src/modelling_persistence.py` | The only prediction and metrics code |
| `experiments/exp_00/src/*.py` | Every other current `_template/src` module, byte-identical, including `modelling_s1.py` and `modelling_s2.py` **omitted** |
| `experiments/exp_00/models/README.txt` | The text `no model, persistence rule` |
| `experiments/exp_00/logs/` | Created by the run |
| `experiments/exp_00/mlflow_artifacts/mlflow.db` | This run’s MLflow store. Not the shared ladder database |
| `tools/compare_exp00_to_exp01.py` | Read-only on exp_01. Writes only under `experiments/exp_00/results/` |
| `experiments/exp_00/results/` | Written by the run |

Run outputs, all inside `experiments/exp_00/results/`:

- `metrics.json`
- `train_config.json` (existing writer, plus the template commit and the dirty-tree flag below)
- `files_read.txt`
- `run_summary.md`
- `forecast_val.parquet`, `forecast_test.parquet`
- `cleanup_manifest.json` if cleanup runs
- plots logged to MLflow and saved beside the metrics

`results/prepared/` is rebuilt from `data/raw/` and deleted by `cleanup_run()` after `metrics.json`, `files_read.txt`, and a `FINISHED` MLflow run exist. `PARENT` is `None`, so cleanup does not look for `decision.json`. Forecasts, metrics, and logs stay.

`README_EXPERIMENTS.md` still says `not recorded` for exp_01–exp_06. `results/experiments_expanded.csv` does not exist. Those two files stay untouched until the ladder process has written the exp_01–exp_06 rows. Phase B does not invent that table. `experiments/exp_00/README.md` is the experiment file and is written after acceptance. It is not a substitute for the ladder table.

`train_config.json` is the existing `write_train_config` payload. `main_exp_00.py` adds two fields through the `extra` dict, so `utils.py` stays byte-identical:

- `template_commit`: `git log -1 --format=%H -- experiments/_template`, the last commit that touched that tree
- `working_tree_dirty`: true when `git status --porcelain` prints anything, otherwise false

`git_commit` remains the `HEAD` already stored by the writer.

## 2. What is copied from `_template/src`

Copied byte-identical, so the row set, target, state labels, and origin features stay the template’s:

`__init__.py`, `config.py`, `config_loader.py`, `data_preprocessing.py`, `data_splitting_s1.py`, `data_splitting_s2.py`, `derate_classifier.py`, `evaluation.py`, `features_engineering_s1.py`, `features_engineering_s2.py`, `gated_stage2.py`, `inference_config.py`, `logging_setup.py`, `mlflow_tracking.py`, `multiclass_outage_classifier.py`, `neso_demand.py`, `outage_classifier.py`, `paths.py`, `prediction.py`, `residual_calibrator.py`, `utils.py`, `wind_bins.py`.

Not copied: `modelling_s1.py`, `modelling_s2.py`, `main_template.py`, `config_template.py`.

`main_exp_00.py` calls preprocessing and stage-1 feature engineering only. It does not fit a model, does not call `features_engineering_s2.run` (that function requires `power_available.parquet` from a stage-1 model), and does not call `evaluation.run` (that function requires stage-1 predictions and a `power_available` column). `modelling_persistence.py` imports the metric helpers from the copied `evaluation.py` (`regression_metrics`, the power-band edges, the wind-bin helper) so the shared slices use the same formulas.

Config changes inside `config_exp_00.py`:

- `EXPERIMENT_ID = "exp_00"`
- `PARENT = None`
- `STATUS = "REFERENCE"`
- `NAIVE_LAG_MINUTES = 10`
- `RATED_KW = 2050`, `TECH_MAX_KW = 2150`, `SEED = 42` (unchanged)
- Split dates and turbine exclusions unchanged: train through 2022 is unused for fitting; validation is all turbines with `timestamp < 2024-01-01` and `>= 2023-01-01`; test is 2024 and `EXCLUDE_TEST = (1, 3, 4, 5, 6)`, so turbine 2 only

MLflow for exp_01–exp_05 is the shared store. `experiments/mlflow/mlflow.db` holds exp_01 (one `FINISHED`, one `FAILED`), exp_02 (two `FINISHED`), and one `FINISHED` run each for exp_03, exp_04, and exp_05. Their current `mlflow_tracking.py` points at that file. exp_03–exp_05 have no local database. exp_01 and exp_02 still have `mlflow_artifacts/mlflow.db` from before the switch.

exp_00 must not write this rerun there. That database is the ladder’s training record. exp_00 fits no model and is not a ladder step; another parent run in `kelmarsh_wind` would sit in the same list as exp_01–exp_05. The first exp_00 run is already one `FINISHED` row in the shared file. This rerun leaves that row alone and logs only to `experiments/exp_00/mlflow_artifacts/mlflow.db`.

`mlflow_tracking.py` stays byte-identical, so it still defines `TRACKING_DB` as the shared path. `main_exp_00.py` assigns `src.mlflow_tracking.TRACKING_DB` and `ARTIFACT_DIR` to the exp_00 database before `pipeline_run` and before cleanup. `cleanup_run` imports `TRACKING_DB` inside `_mlflow_finished`, so it sees that assignment. The MLflow experiment name stays `kelmarsh_wind` and the run name stays `exp_00`.

## 3. State and the full grid

`state` does not depend on stage 1. `features_engineering_s1.run` calls `data_preprocessing.fit_power_curve` on the training rows, then `data_preprocessing.assign_state`. The curve is the median of `power_actual` in 0.5 m/s bins. `assign_state` labels each row from `is_curtailment`, `power_actual`, `ws`, and that curve, in the order curtailed, stopped, derated, normal. The module docstring says `features.parquet` does not contain `power_available`. If a `power_available` column is present, `features_engineering_s1.run` drops it before writing. No stage-1 model file is read.

The full grid is every 10-minute timestamp, not the scored subset. `data_splitting_s2.run` writes it as `stage2_val.parquet` (315,360 rows, all turbines, 2023) and `stage2_test.parquet` (52,704 rows, turbine 2, 2024). `stage2_frame` keeps every timestamp and does not carry `state`. exp_00 does not call `data_splitting_s2.run`, because that path needs stage-2 features and a stage-1 `power_available`. It takes the same rows from `features.parquet`: `timestamp < 2024-01-01` and `>= 2023-01-01` for validation, 2024 and `EXCLUDE_TEST = (1, 3, 4, 5, 6)` for test. `state` is already on those rows. The forecast files must have 315,360 and 52,704 rows before any null-target drop.

## 4. Formulas

`power_actual` is the column produced from SCADA `Power (kW)`. The row timestamp is the target time. There is no model, so there is no model `power_pred` to filter on. No variant calls `fill_nan`.

Three predictions are stored. `persistence_template` is the primary. The other two are reported beside it and do not enter the acceptance check or the ladder table.

**`persistence_template`.** Inside one split, keep rows with non-null `power_actual`. Sort by `turbine_id`, `timestamp`. The prediction is unclipped `power_actual` shifted one row within `turbine_id`. Drop the first remaining row of each turbine, where that shift is null. This is `evaluation._split_report` without the model-prediction filter.

That filter removes nothing on the finished exp_01 forecasts, checked outside exp_00 on 11 Dec 2026. `forecast_val.parquet` has 314,308 rows with non-null `power_actual` and 314,308 with both `power_actual` and model `power_pred` non-null (0 rows have a target and a null model prediction). `forecast_test.parquet` has 52,604 and 52,604, again with 0 extra drops. The non-null-`power_actual` set is the template’s filtered set. Validation has six turbines and test has turbine 2, so dropping the first remaining row leaves 314,302 and 52,603.

The shift is inside the split. The first validation row of a turbine is dropped even when the last 2022 row has power. The same applies to the first 2024 row of turbine 2.

**`persistence_strict`.** On the full prepared series, sorted by turbine and timestamp, the origin is raw `power_actual.shift(1)`. A split row is scored only when that previous row exists, its `power_actual` is non-null, and its timestamp is exactly 10 minutes earlier. No clipping. This is the full-series rule, so the first validation row of each turbine can use the last 2022 row, and the first 2024 row of turbine 2 can use the last 2023 row.

**`persistence_clipped`.** Same rows and same origin as `persistence_strict`. The prediction is `clip(origin, 0, 2150)`.

Error on a scored row, for every variant:

```
error = prediction - power_actual
abs_error = |error|
MAE = mean(abs_error)
RMSE = sqrt(mean(error^2))
bias = mean(error)
```

Bias is prediction minus actual, the same sign as `evaluation.regression_metrics`. Each variant stores `rows`, `mae`, `rmse`, and `bias` under its own key, for val and for test.

`delivered_power` is the `persistence_template` block. `delivered_power.persist_mae = delivered_power.mae` and `skill_vs_persistence = 0.0` by definition.

`delivered_excluding_turbine_4` is the same block on validation rows with `turbine_id != "4"`. It stores `rows`, `mae`, `rmse`, and `bias`. Test is turbine 2 only, so the key is validation only. It is reported, not gated on a target MAE.

A template origin is stale when its timestamp is more than 10 minutes before the target. That happens when one or more null-`power_actual` rows were skipped by the in-split shift. `metrics.json` records, per split, `stale_origin.rows_lag_over_10`, `stale_origin.rows_lag_eq_10`, and `stale_origin.lag_minutes_counts` (minute lag → row count, stale lags only). `persistence_strict` has no stale origin: a row that is not exactly 10 minutes earlier is unscored. `run_summary.md` prints the count and the distribution.

Wind-speed bins, operating states, power bands, turbines, years, months, hours, wind-direction sectors, origin state, transitions, ramps, the error distribution, and the weekly bootstrap all use `persistence_template` scored rows. Their formulas are listed below. `persistence_strict` and `persistence_clipped` do not get those groups.

Wind-speed bins use `ws` on the `persistence_template` origin row, labelled with the template edges `[0, 4, 6, 8, 10, 11, 12.5, 15, 25]` and labels `0-4`, `4-6`, `6-8`, `8-10`, `10-11`, `11-12.5`, `12.5-15`, `15-25`. A bin is `[lower, upper)` except the last bin, which keeps the remainder, matching `wind_bins.ws_bin_expr`. Normalised MAE is `MAE / 2050`.

Operating state at the target time is the template `state` on that row: `curtailed`, `stopped`, `derated`, `normal`, or null. Slice definitions match `evaluation._split_report`:

- `stopped`: `state == "stopped"`
- `derated`: `state == "derated"`
- `stopped_derated`: state in `{stopped, derated}`
- `normal_production`: state not in `{stopped, derated}` (this includes `normal`, `curtailed`, and null)
- `low_power`: target `power_actual < 0.10 * 2050` = 205 kW

Power bands of the target, copied from `evaluation.POWER_BANDS`, are `(-inf, 50]`, `(50, 205]`, `(205, 500]`, `(500, 1000]`, `(1000, 1500]`, `(1500, inf)`.

`by_turbine` and `by_year` use the target timestamp’s UTC year and `turbine_id`. `by_month` and `by_hour` use the Europe/London month and hour already built by `add_calendar` (not UTC).

Wind-direction sectors use `wind_dir` (`Wind direction (°)`) on the `persistence_template` origin row, not nacelle position. Sector `k` for `k = 0..11` is `floor(wind_dir / 30)` after wrapping into `[0, 360)`. Each sector is `[30k, 30k+30)`. Null origin direction is excluded from the sector table and counted.

Origin state is `state` on that same origin row. Transitions, each with rows, MAE, and bias:

| Name | Origin state | Target state |
| --- | --- | --- |
| `normal_to_normal` | `normal` | `normal` |
| `normal_to_stopped` | `normal` | `stopped` |
| `normal_to_derated` | `normal` | `derated` |
| `stopped_to_normal` | `stopped` | `normal` |
| `derated_to_normal` | `derated` | `normal` |

`curtailed` is not in those five. Those rows remain in the headline MAE and are counted as `other_transition`.

Ramp size is `|power_actual - persistence_template origin|` on scored rows. The origin in that difference is unclipped. Bins, same edge style as the power bands: `(-inf, 50]`, `(50, 200]`, `(200, 500]`, `(500, 1000]`, `(1000, inf)`. Each bin reports rows, share of scored rows, MAE, and bias.

Error distribution on scored rows: median, 90th, 95th, and 99th percentiles of `abs_error`, maximum `abs_error`, `R2 = 1 - SS_res / SS_tot`, Pearson correlation of actual and prediction, and `MAE / 2050`.

`frac_actual_above_available` and every `stage1_*` and `stage2_*` key are JSON `null`. One note is stored on the split: `"not applicable, single stage"`. The template computes `frac_actual_above_available` from stage-1 `power_available`. There is no stage-1 prediction here, and the persistence prediction will not be substituted for it.

Weekly-block interval, val and test separately: group scored rows by ISO week of the target timestamp (`strftime("%G-%V")`, the key `compare_to_parent.py` uses). Draw 1000 resamples of those weeks with replacement, seed 42. Each resample’s MAE is the row-weighted MAE of the drawn weeks (a week drawn twice contributes twice). The reported interval is the 2.5 and 97.5 percentiles. This is an interval for the headline MAE. It is not the unweighted mean of week-MAEs that `compare_to_parent.py` uses for a parent comparison, and there is no parent.

Forecast parquet columns:

| Column | Meaning |
| --- | --- |
| `timestamp` | Target time |
| `turbine_id` | Same name as the other forecast files |
| `power_actual` | Target delivered power. The other files use this name, not `actual` |
| `power_pred` | `persistence_template`, unclipped. Null on unscored rows, including the first remaining row of each turbine |
| `wind_speed` | Origin wind speed for that template origin, `ws` on the origin row. Null when `power_pred` is null |
| `state` | Operating state at the target time |
| `abs_error` | `|power_pred - power_actual|` on `persistence_template` rows, null when unscored |

## 5. Checker change

`tools/check_experiment_consistency.py` only. `tools/experiment_specs.py` and `LADDER_ORDER` stay as they are, so exp_00 is not offered as a ladder parent.

When the checker runs with no id, it checks `LADDER_ORDER` and then exp_00. `check_one` for exp_00 does not read `SPECS`. It allows exactly:

- content differences in `config_exp_00.py` and `main_exp_00.py`
- one extra file, `modelling_persistence.py`
- two missing template files, `modelling_s1.py` and `modelling_s2.py`

Any other extra file, missing file, or content difference fails. The archive-path scan is unchanged.

## 6. Ambiguities, and the choice this plan makes

**Primary origin.** `persistence_template` takes `power_actual` from the previous row that still has non-null `power_actual` inside the same split. It does not look across the train/validation or validation/test boundary.

**Strict origin.** `persistence_strict` and `persistence_clipped` take the previous row of the full series. The clock requirement is part of strict: the previous timestamp must be exactly 10 minutes earlier. On the first run that gap count was 0, so the non-null rule was the one that dropped rows. The clock rule stays in this amendment.

**Template row set.** Confirmed above from exp_01’s forecast files, outside exp_00: dropping the model-prediction filter changes 0 rows. Acceptance rows are 314,302 and 52,603, which are that set after the first row of each turbine is dropped. The forecast files remain larger (315,360 validation rows and 52,704 test rows).

**Where 94.2661 and 98.3977 come from.** They are `delivered_power.persist_mae` in exp_01 `metrics.json`. Recomputing `evaluation._split_report`’s persistence block on exp_01’s forecast files returned those MAEs on 314,302 and 52,603 rows. exp_00 must reproduce them from its own series. It must not open exp_01 to do so.

**Wind direction.** Origin `wind_dir`, not nacelle position. Nacelle is available as `nacelle_pos` if this choice is rejected.

**`normal_production`.** Matches the template, so curtailed and unlabelled rows are inside it. The transition table uses the raw label `normal` only.

**`frac_actual_above_available`.** Null, with the single-stage note. It needs `power_available`.

**Bootstrap weighting.** Row-weighted, so the interval belongs to the headline MAE.

**CSV shape.** Held. `results/experiments_expanded.csv` and the v2 table in `README_EXPERIMENTS.md` are ladder files. They stay as they are until exp_01–exp_06 have rows there.

## 7. Acceptance

Two checks. The expected numbers are not edited if either fails.

`persistence_template` only. Tolerance is 0.01 kW.

| Split | Rows | MAE (kW) |
| --- | ---: | ---: |
| Validation | 314,302 | 94.2661 |
| Test | 52,603 | 98.3977 |

Rows with non-null `power_actual`, before the first-row drop. Slice predicates match `evaluation._split_report`: `stopped` and `derated` are those labels, `stopped_derated` is their union, `normal_production` is `state` not in `{stopped, derated}` (a null `state` fails that test and is not counted), and `low_power` is `power_actual < 0.10 * 2050`. These counts match the same keys in exp_01 `metrics.json`. exp_00 computes them from its own `state` column and does not read exp_01.

| Slice | Validation | Test |
| --- | ---: | ---: |
| Non-null target | 314,308 | 52,604 |
| `stopped` | 6,476 | 379 |
| `derated` | 217 | 44 |
| `stopped_derated` | 6,693 | 423 |
| `normal_production` | 305,481 | 52,181 |
| `low_power` | 106,162 | 16,283 |

Phase B stops on a miss, reports the difference, and does not change exp_00 to force a match. `persistence_strict` and `persistence_clipped` are reported either way.

| Check | Failure looks like | Likely cause |
| --- | --- | --- |
| Rows 314,302 and 52,603 | Six extra validation rows, or one extra test row | Shift ran on the full series, so the first row of the split kept an origin from the previous year |
| Same counts, short by about 68 and 6 | Those rows missing | Null immediate origin was treated as unscored. The template skips those nulls and uses an older non-null `power_actual` |
| Same counts, far below | Tens of thousands missing | A stage-1 normal-only filter. Delivered rows include stopped, derated, and curtailed |
| MAE outside 0.01 kW of 94.2661 and 98.3977 | Close | A clip to `[0, 2150]`, or a full-series shift mixed into the primary |
| MAE far from those numbers | Several kW | Target and origin swapped, or a different power column |

`run_summary.md` contains:

- the acceptance result for `persistence_template`
- this table, val and test, for all three variants:

| Variant | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: | ---: |
| `persistence_template` | | | | |
| `persistence_strict` | | | | |
| `persistence_clipped` | | | | |

- the stale-origin count and the lag distribution for `persistence_template`
- validation `delivered_excluding_turbine_4`: rows, MAE, RMSE, bias
- the one comparison with exp_01

`tools/compare_exp00_to_exp01.py` runs once, after `metrics.json` exists. It reads exp_01’s `forecast_val.parquet` and `forecast_test.parquet` and exp_00’s forecasts, joins on `(timestamp, turbine_id)`, and records row differences and where `power_pred` differs from the template shift. It writes `experiments/exp_00/results/exp01_comparison.md` and a short section in `run_summary.md`. It does not write anywhere else, and it does not modify exp_01. Nothing under `experiments/exp_00/src` opens an exp_01 path.

## 8. Phase B, after approval

1. Check the process list for a command line containing `main_exp_`. An open terminal is not enough. If one is running, do not start.
2. The checker exception and the exp_00 tree already exist. Edit `modelling_persistence.py` and the MLflow assignment in `main_exp_00.py` to this amendment. Add `tools/compare_exp00_to_exp01.py`. Do not edit exp_01–exp_06, `archive/`, `results/ladder_state.json`, `README_EXPERIMENTS.md`, or `results/experiments_expanded.csv`.
3. Run `tools/check_experiment_consistency.py`. An unexpected diff stops the work before the rerun. The exp_03 docstring diff is already accepted and stays.
4. Run `main_exp_00.py` once.
5. Report both acceptance checks, the three-variant table, validation `delivered_excluding_turbine_4`, and the stale-origin distribution. If a check fails, stop. Still write those reports. Do not write the ladder README or the csv.
6. Run `tools/compare_exp00_to_exp01.py`.
7. Stop before any commit.
