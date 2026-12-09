# Cleanup plan (Phase 1 only — no moves or deletes applied)

**Status:** approved and applied on `cleanup/final-solution`. Phase 2 moves/edits are in `CLEANUP_LOG.md`. Phase 3 verification passed 2026-12-09 (see `eda_results.md`). Nothing pushed.

Safety already done on this machine:

| Action | Result |
| --- | --- |
| Working tree | Clean on `iuliia_data_preprocessing` at `b2e3fd9` (“3-stage solution on expanded dataset”) |
| Tag | `pre-cleanup` → `b2e3fd90561970a259c038308278525beeccc292` |
| Branch | `cleanup/final-solution` created from that commit. `main` was not touched. Nothing was pushed. |
| Backup | `C:\Users\iulii\Documents\Pet Projects\wind_energy_prediction\pre-cleanup-backup-2026-12-09\` holds copies of `results/` (19.0 MB), `models/` (54.5 MB), `output/` (9.46 GB), `data/prep/` (2.35 GB). Robocopy exit code 1 = “files copied successfully”. Raw Zenodo/NESO files were not copied. |

`eda_results.md` does not exist in the repo. Phase 3 will create or refresh it from `eda_results.ipynb` after the clean rerun.

E16 is the final production configuration (expanded split + binary stop/derate classifier). The query’s “E16 = E09” is treated as a numbering slip. **No `E16_*` folder.**

---

## 1. Final pipeline dependency chain

Current production artefacts (`models/inference_config.json`, `results/evaluation.json`, `data/prep/split_report.json`, `data/prep/model_report_stage2.json`) match the required solution:

- Split: train all turbines 2016–2022, val all turbines 2023, test turbine 2 2024. Seed 42.
- Stage 1: CatBoost RMSE, depth 5, monotone `ws_capped`, unweighted, no residual calibrator.
- Stage 2: CatBoost Quantile α=0.5, depth 6, extras `['p_stopped_or_derated_next']` only (43 features).
- Caps 1.25 / 2150 kW. No NESO in the model. No gated blender. No `p_derated_next`. No multiclass.

Recorded metrics in `results/evaluation.json` (`run_name`: `expanded_binary_baseline`):

| Split | Delivered MAE | Skill | Stage 1 MAE | Stage 1 bias | Stopped-only | Derated-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test T2 2024 | 34.6821 | 0.6475 | 42.321 | +5.5634 | 50.9121 | 585.4181 |
| Val 2023 all turbines | 37.6413 | 0.6007 | 43.1767 | −13.1604 | 9.5779 | 458.6819 |

### Entry point

`python -m src.main` (`src/main.py`)

| Step | Module | Reads | Writes |
| --- | --- | --- | --- |
| 1 | `main.py` | — | creates `data/raw`, `data/prep`, `models`, `results`, `logs` |
| 2 | `data_preprocessing.py` | `data/raw/Kelmarsh_SCADA_*` | `data/prep/scada_merged.parquet`, `features` inputs, `preprocessing_report.json`, `data/prep/_cache/` |
| 3 | `features_engineering_stage1.py` | `scada_merged.parquet` | `data/prep/features.parquet`, `feature_report_stage1.json` |
| 4 | `data_splitting_stage1.py` | `features.parquet` | `stage1_{train,val,test}.parquet`, `split_report_stage1.json` |
| 5 | `modelling_stage1.py` | stage 1 splits, `features.parquet` | `power_available.parquet`, `power_available_raw.parquet`, `models/stage1_model.{joblib,cbm}`, `model_report_stage1.json` |
| 6 | `features_engineering_stage2.py` | `features.parquet`, `power_available.parquet`, **NESO CSVs via `add_neso_demand.py`** | `features_stage2.parquet`, `feature_report_stage2.json` |
| 7 | `data_splitting_stage2.py` | `features_stage2.parquet` | `stage2_{train,val,test}.parquet`, `split_report.json` |
| **7b (not in `main.py`)** | `outage_classifier.py` | stage 2 splits + `features.parquet` | `models/outage_clf.{joblib,cbm}`, `p_stopped_or_derated_next` on the stage 2 parquets, `outage_classifier_report.json`, updates `models/inference_config.json` |
| 8 | `modelling_stage2.py` | stage 2 splits; feature list = `BASE_STAGE2_FEATURES` + `SETTINGS.stage2_extra_features` or `inference_config.stage2_extra_features` | `models/stage2_model.{joblib,cbm}`, `model_report_stage2.json` |
| 9 | `prediction.py` | stage 1/2 splits, both models, `inference_config.json` | `results/stage1_{val,test}_predictions.parquet`, `results/forecast_{val,test}.parquet` |
| 10 | `evaluating.py` | those prediction files, `features.parquet` | `results/evaluation.json`, `output/{run_name}/*.png` |

Supporting modules used on the production path: `config.py`, `inference_config.py`, `logging_setup.py`, `mlflow_tracking.py`, `wind_bins.py`, `__init__.py`.

Presentation notebook: `eda_results.ipynb` (SHAP is computed inside the notebook, not in `src/`).

### Gap (needs a decision before Phase 3)

`main.py` does **not** call `outage_classifier.py`. A from-scratch `python -m src.main` will rebuild stage 2 splits without `p_stopped_or_derated_next`, then `modelling_stage2` will fail because `inference_config.json` currently lists that column in `stage2_extra_features`.

The working production sequence used by the expanded-split runner is: stage 1 OOF → stage 2 features → stage 2 split → **binary outage classifier** → stage 2 model → predict → evaluate.

Recommended Phase 2 wiring (does not change model behaviour if the classifier is the same CatBoost Logloss / threshold 0.80 setup): insert step 7b in `main.py` after the stage 2 split. Alternative: document a two-command run (`python -m src.outage_classifier` then continue). **I will not add the step until you choose.**

---

## 2. Experiment mapping (E01–E16)

Order E01–E06 was reconstructed from write-ups, not from a numbered log. Where a dedicated artefact is missing, the row is marked **needs decision**.

| Id | Title | Status | Split | Val MAE | Test MAE | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | Two-stage LightGBM / LightGBM (variant D; A–D cap/ratio grid) | superseded | original | 35.35 (D) | 36.64 (D) | `output/rated_power_and_ratio_fix.md`, `output/{A,B,C,D}/` |
| E02 | Two-stage CatBoost RMSE / RMSE, depth 6 | superseded | original | 35.25 | 35.80 | `output/catboost_variant_d.md`, `output/catboost_D/` |
| E03 | Stage 1 CatBoost monotone `ws_capped`; stage 2 CatBoost | superseded | original | not recorded as a separate run | not recorded | CatBoost D already had `{ws_capped: 1}`. No separate no-monotone CatBoost artefact. |
| E04 | Stage 1 CatBoost quantile, monotone; stage 2 CatBoost | rejected | original | stage 1 MAE 465.25 (collapsed) | stage 1 MAE 529.02; delivered 35.30 in the same JSON (likely mixed with E06) | `output/pipeline/evaluation.json`; `output/rmse_stage1_quantile_stage2.md` mentions “collapsed ~410 kW quantile-stage-1 model”. No dedicated write-up. |
| E05 | Stage 1 CatBoost RMSE monotone; stage 2 CatBoost quantile | superseded | original | 34.47 | 35.30 | `output/rmse_stage1_quantile_stage2.md`, `output/rmse_s1_quantile_s2/` |
| E06 | Two-stage basic (baseline, original split) | baseline, superseded | original | 34.47 | 35.30, skill 0.641, bias +2.87, stopped/derated 154.86 | Same architecture as E05; frozen snapshot `output/baseline_rmse_s1_quantile_s2/` |
| E07 | Combined stop/derate classifier | accepted (code stays in `src/`) | original | 34.47 → 34.21 | 35.30 → 34.85, skill 0.641 → 0.646, stopped/derated 154.86 → 120.42. Classifier: PR-AUC 0.899, Brier 0.025, threshold 0.80, F1 0.744, precision 0.646, recall 0.877, stopped recall 0.891, derated recall 0.474 | `output/four_step_improvement.md` Part 2, `output/part2_outage_prob/`, `output/production_none/` |
| E08 | Stage 1 residual calibration | rejected | original | 34.47 → 34.77 | 35.30 → 35.48; 6–8 m/s bias +27.85 → +38.59; 8–10 +32.34 → +47.69; >11 −17.73 → −0.53 (table in the four-step write-up; query’s −0.53 vs JSON +0.53 is a sign convention on residual vs bias) | `src/calibrate_stage1.py`, `output/part1_s1_residual/` |
| E09 | NESO none/small/full | rejected | original | 34.21 / 34.39 / 34.35 | 34.85 / 35.08 / 35.03 | `output/four_step_improvement.md` Part 4, `output/part4_neso_{none,small,full}/`, `output/neso_demand_merge_report.md` |
| E10 | Gated stop/derate correction | rejected | original | 34.21 → 34.74 | 34.85 → 35.22; stopped-only 65.14 → 21.51; derated-only 596.64 → 560.47; normal 34.15 → 34.87 | `src/gated_stage2.py`, `output/gated_stop_derate_correction.md` |
| E11 | Stage 1 sample weighting 2.0 on 6–10 m/s | rejected | original | 34.21 → 34.30 | 34.85 → 34.82; 6–8 bias +27.85 → +28.11; 8–10 +32.34 → +32.50 | `src/run_stage1_sample_weighting.py`, `output/stage1_sample_weighting.md` |
| E12 | Derate-specific classifier | rejected | original | 34.21 → 34.17 (needed 0.15); PR-AUC 0.064; 717 / 1,297,713 positives | 34.85 → 34.82; derated-only test 596.64 → 573.57, val 458.34 → 461.77; stopped-only test 65.14 → 68.03 | `src/derate_classifier.py`, `output/derate_classifier.md` |
| E13 | Multiclass outage classifier | rejected | original | 34.21 → 34.29 | 34.85 → 35.02; stopped-only 65.14 → 90.77; derated-only 596.64 → 631.03 | `src/multiclass_outage_classifier.py`, `output/multiclass_outage_classifier.md` |
| E14 | Expanded training window | accepted (final) | expanded | 37.64 (new val set, not comparable) | 34.85 → 34.68, skill 0.646 → 0.647, s1 MAE 44.07 → 42.32, s1 bias +16.86 → +5.56, stopped-only 65.14 → 50.91, derated-only 596.64 → 585.42 | `output/expanded_split_multiclass.md`, `output/expanded_binary_baseline/`, live `results/evaluation.json` |
| E15 | Multiclass rerun on expanded split | rejected | expanded | 37.64 → 37.03 | 34.68 → 34.84; stopped-only 50.91 → 80.92; derated-only 585.42 → 634.09 | `src/run_expanded_split_multiclass.py`, `output/expanded_split_multiclass/` |
| E16 | Final production = E14 + E07 classifier, no NESO | accepted | expanded | 37.64 | 34.68 | No separate folder |

**Rerun note:** archived experiment *code* is runnable at tag `pre-cleanup`. E01 LightGBM source is **not** on that tag; it was replaced in place. Last LightGBM modelling commit is `c89ee3d` (“two lgboost models”). E01/E02/E04 have write-ups and metrics only.

---

## 3. Classification table

Sizes are on-disk. Tracked = present in `git ls-files`. Grouped rows are used for bulk gitignored trees (raw SCADA, experiment parquet dumps). Individual paths are listed wherever a decision differs inside a folder.

### 3.1 `src/` (30 files, 1.17 MB including `__pycache__`)

| Path | Size | Group | Reason | Experiment |
| --- | ---: | --- | --- | --- |
| `src/__init__.py` | 0.0 KB | KEEP | Package init | — |
| `src/_init_.py` | 0.1 KB | NEEDS DECISION | Typo duplicate of `__init__.py`; unused by imports | — |
| `src/main.py` | 8.2 KB | KEEP | Orchestrator. Planned: drop NESO wording; optional step 7b | — |
| `src/config.py` | 6.2 KB | KEEP | Shared constants. Planned: strip experiment-only flags (diff below) | — |
| `src/inference_config.py` | 1.4 KB | KEEP | Live flags. Planned: drop rejected keys | — |
| `src/logging_setup.py` | 1.9 KB | KEEP | Logging | — |
| `src/mlflow_tracking.py` | 4.6 KB | KEEP | MLflow wrapper. Harmless `lightgbm` branch can stay | — |
| `src/data_preprocessing.py` | 49.3 KB | KEEP | Expanded-split defaults already `DEFAULT_EXCLUDE_YEARS=()`, `DEFAULT_EXCLUDE_TRAIN=()` | — |
| `src/features_engineering_stage1.py` | 15.3 KB | KEEP | Stage 1 features | — |
| `src/features_engineering_stage2.py` | 15.8 KB | KEEP | Stage 2 features. Planned: stop NESO join (diff below) | E09 path |
| `src/data_splitting_stage1.py` | 6.7 KB | KEEP | Stage 1 split | — |
| `src/data_splitting_stage2.py` | 8.9 KB | KEEP | Stage 2 split. Planned: stop copying NESO columns | E09 path |
| `src/modelling_stage1.py` | 18.7 KB | KEEP | RMSE OOF. Planned: remove sample-weight + calibrator hook | E08/E11 path |
| `src/modelling_stage2.py` | 5.4 KB | KEEP | Quantile stage 2. Planned: drop NESO validation/logging | E09 path |
| `src/prediction.py` | 4.9 KB | KEEP | Product + clip. Planned: drop calibrator/gated branches | E08/E10 path |
| `src/evaluating.py` | 15.6 KB | KEEP | Metrics + plots. Wind-bin labels stay (production reporting) | — |
| `src/outage_classifier.py` | 14.1 KB | KEEP | E07 accepted; production feature. Planned: drop NESO extras | E07 |
| `src/wind_bins.py` | 0.8 KB | KEEP | Used by `evaluating.py`. `season_expr` only used by calibrator | — |
| `src/add_neso_demand.py` | 30.6 KB | MOVE | NESO merge (E09 rejected). Still imported by stage 2 features | E09 |
| `src/calibrate_stage1.py` | 12.9 KB | MOVE | Residual calibrator | E08 |
| `src/gated_stage2.py` | 15.2 KB | MOVE | Gated blender | E10 |
| `src/derate_classifier.py` | 10.1 KB | MOVE | Derate-only classifier | E12 |
| `src/multiclass_outage_classifier.py` | 14.0 KB | MOVE | Three-class classifier | E13/E15 |
| `src/run_cap_ratio_experiments.py` | 10.6 KB | MOVE | A–D LightGBM cap/ratio grid | E01 |
| `src/run_four_step_improvements.py` | 29.3 KB | MOVE | E07–E09 runner | E07–E09 |
| `src/run_gated_correction.py` | 29.2 KB | MOVE | Gated runner | E10 |
| `src/run_stage1_sample_weighting.py` | 21.3 KB | MOVE | Weighting runner | E11 |
| `src/run_derate_classifier.py` | 24.7 KB | MOVE | Derate runner | E12 |
| `src/run_multiclass_outage_classifier.py` | 27.4 KB | MOVE | Multiclass original-split runner | E13 |
| `src/run_expanded_split_multiclass.py` | 23.1 KB | MOVE | Expanded split + E15 runner. Split defaults already live in preprocessing | E14/E15 |
| `src/__pycache__/` | ~0.5 MB | DELETE | Bytecode | — |

### 3.2 Root docs and notebooks

| Path | Size | Group | Reason | Experiment |
| --- | ---: | --- | --- | --- |
| `README.md` | 11.5 KB | KEEP | Repo docs (Phase 3: pin library versions) | — |
| `LICENSE` | 1.1 KB | KEEP | License | — |
| `requirements.txt` | 5.2 KB | KEEP | Deps | — |
| `.gitignore` | 5.0 KB | KEEP | Update in Phase 2 | — |
| `eda_results.ipynb` | 1.90 MB | KEEP | Presentation notebook | — |
| `eda.ipynb` | 540 KB | NEEDS DECISION | Exploratory EDA, not the production notebook | — |
| `eda_normal_operation.ipynb` | 2.31 MB | NEEDS DECISION | Earlier instruction: do not modify unless asked. Not used by the pipeline | — |
| `notes_iuliia.md` | 43.8 KB | NEEDS DECISION | Personal notes | — |
| `notes_deepali.md` | 0 KB | NEEDS DECISION | Empty teammate notes | — |
| `notes_nazifa.md` | 0 KB | NEEDS DECISION | Empty teammate notes | — |
| `output_derate_classifier.md` | 5.9 KB | MOVE | Duplicate of E12 write-up | E12 |
| `output_multiclass_outage_classifier.md` | 6.9 KB | MOVE | Currently the **expanded-split** write-up (overwrote E13) | E14/E15 |

### 3.3 `models/` (25 files, 54.5 MB, all tracked)

| Path | Size | Group | Reason | Experiment |
| --- | ---: | --- | --- | --- |
| `models/inference_config.json` | <1 KB | KEEP | Live production flags | E16 |
| `models/stage1_model.joblib` | 2.77 MB | KEEP | Current stage 1 | E14 |
| `models/stage1_model.cbm` | 0.89 MB | KEEP | Current stage 1 | E14 |
| `models/stage2_model.joblib` | 4.77 MB | KEEP | Current stage 2 | E14 |
| `models/stage2_model.cbm` | 2.07 MB | KEEP | Current stage 2 | E14 |
| `models/outage_clf.joblib` | 3.71 MB | KEEP | E07 classifier retrained on expanded split | E07/E14 |
| `models/outage_clf.cbm` | 1.03 MB | KEEP | Same | E07/E14 |
| `models/derate_clf.joblib` | 2.33 MB | DELETE | Rejected-run binary | E12 |
| `models/derate_clf.cbm` | 0.08 MB | DELETE | Rejected-run binary | E12 |
| `models/multiclass_outage_clf.joblib` | 8.79 MB | DELETE | Rejected-run binary | E15 |
| `models/multiclass_outage_clf.cbm` | 0.75 MB | DELETE | Rejected-run binary | E15 |
| `models/stage1_model_weighted.joblib` | 2.74 MB | DELETE | Rejected-run binary | E11 |
| `models/stage1_model_weighted.cbm` | 1.18 MB | DELETE | Rejected-run binary | E11 |
| `models/stage2_model_weighted.joblib` | 4.50 MB | DELETE | Rejected-run binary | E11 |
| `models/stage2_model_weighted.cbm` | 2.25 MB | DELETE | Rejected-run binary | E11 |
| `models/outage_clf_gated.joblib` | 2.70 MB | DELETE | Rejected-run binary | E10 |
| `models/gated_blend.json` | <1 KB | DELETE | Rejected gated rule | E10 |
| `models/stage2_normal.joblib` / `.cbm` | 4.45 / 2.25 MB | DELETE | Gated normal model | E10 |
| `models/stage2_abnormal.joblib` / `.cbm` | 0.17 / 0.12 MB | DELETE | Gated abnormal model | E10 |
| `models/stage2_normal_gated.joblib` / `.cbm` | 4.45 / 2.25 MB | DELETE | Gated copies | E10 |
| `models/stage2_abnormal_gated.joblib` / `.cbm` | 0.17 / 0.12 MB | DELETE | Gated copies | E10 |

No `models/stage1_residual.joblib` on disk (deleted after E08). Snapshots remain under `output/part1_s1_residual/` and `output/baseline_rmse_s1_quantile_s2/`.

Phase 2 gitignore: `git rm --cached` all `models/*.{joblib,cbm}` including KEEP binaries (they stay on disk; only tracking stops). Keep `models/inference_config.json` tracked.

### 3.4 `results/` (5 files, 19.0 MB)

| Path | Size | Group | Reason | Experiment |
| --- | ---: | --- | --- | --- |
| `results/evaluation.json` | 14 KB | KEEP | Live production metrics (tracked despite `*.json` gitignore) | E14 |
| `results/forecast_val.parquet` | 11.92 MB | KEEP | Live val forecasts | E14 |
| `results/forecast_test.parquet` | 2.21 MB | KEEP | Live test forecasts | E14 |
| `results/stage1_val_predictions.parquet` | 4.23 MB | KEEP | Live stage 1 val | E14 |
| `results/stage1_test_predictions.parquet` | 0.65 MB | KEEP | Live stage 1 test | E14 |

Parquet is gitignored. JSON is tracked.

### 3.5 `data/raw/` — **leave in place** (183 files, 40.09 GB)

| Path | Size | Group | Reason | Experiment |
| --- | ---: | --- | --- | --- |
| `data/raw/Kelmarsh_SCADA_2016_3082/` … `_2024_5962/` | ~40 GB | KEEP | Zenodo Kelmarsh SCADA. Do not move or delete | — |
| `data/raw/Kelmarsh_Grid_Meter_4458/` | 32 MB | KEEP | Zenodo supporting meter | — |
| `data/raw/Kelmarsh_PMU_4459/` | 277 MB | KEEP | Zenodo PMU | — |
| `data/raw/Kelmarsh_PMU_2023_2024_5968/` | 105 MB | KEEP | Zenodo PMU | — |
| `data/raw/Kelmarsh_12.3MW_6xSenvion_MM92.kmz` | 38 KB | KEEP | Zenodo site file | — |
| `data/raw/Kelmarsh_WT_dataSignalMapping.csv` | 3 KB | KEEP | Zenodo mapping | — |
| `data/raw/Kelmarsh_WT_static.csv` | 1 KB | KEEP | Zenodo static | — |
| `data/raw/demanddata_2016.csv` … `demanddata_2024.csv` | 13.5 MB | KEEP | NESO CSVs. Leave in place even though E09 is rejected | E09 data |
| `data/raw/kelmarsh_v4_derived/` | 0.3 MB | NEEDS DECISION | Derived helper; pipeline uses Zenodo SCADA folders | — |

Entire `data/` is gitignored.

### 3.6 `data/prep/` (2.41 GB)

**KEEP** (production I/O; regenerable in Phase 3 but required for the live pipeline during Phase 2):

| Path | Size |
| --- | ---: |
| `data/prep/features.parquet` | 407.5 MB |
| `data/prep/features_stage2.parquet` | 865.1 MB |
| `data/prep/scada_merged.parquet` | 122.5 MB |
| `data/prep/flag_table.parquet` | 18.5 MB |
| `data/prep/onset_manifest.parquet` | 0.01 MB |
| `data/prep/power_curve_train.parquet` | 0.01 MB |
| `data/prep/power_available.parquet` | 28.1 MB |
| `data/prep/power_available_raw.parquet` | 28.1 MB |
| `data/prep/stage1_train.parquet` | 207.0 MB |
| `data/prep/stage1_val.parquet` | 30.5 MB |
| `data/prep/stage1_test.parquet` | 4.4 MB |
| `data/prep/stage2_train.parquet` | 329.4 MB |
| `data/prep/stage2_val.parquet` | 51.3 MB |
| `data/prep/stage2_test.parquet` | 9.7 MB |
| `data/prep/feature_report_stage1.json` | <1 KB |
| `data/prep/feature_report_stage2.json` | <1 KB |
| `data/prep/model_report_stage1.json` | <1 KB |
| `data/prep/model_report_stage2.json` | <1 KB |
| `data/prep/split_report.json` | <1 KB |
| `data/prep/split_report_stage1.json` | <1 KB |
| `data/prep/outage_classifier_report.json` | <1 KB |
| `data/prep/preprocessing_report.json` | 41 KB |

**DELETE** (rejected-run leftovers; regenerable at `pre-cleanup`):

| Path | Size | Experiment |
| --- | ---: | --- |
| `data/prep/p_derated_next.parquet` | 16.5 MB | E12 |
| `data/prep/p_multiclass_outage_next.parquet` | 62.7 MB | E15 |
| `data/prep/power_available_calibrated.parquet` | 28.8 MB | E08 |
| `data/prep/power_available_uncalibrated.parquet` | 28.8 MB | E08 |
| `data/prep/derate_classifier_report.json` | 10 KB | E12 |
| `data/prep/multiclass_outage_classifier_report.json` | 10 KB | E15 |
| `data/prep/gated_stage2_report.json` | 10 KB | E10 |
| `data/prep/stage1_residual_report.json` | <1 KB | E08 |
| `data/prep/_cache/` (109 files) | 167.2 MB | preprocessing cache |

### 3.7 `output/` (375 files, 9.69 GB)

Rule: **MOVE** write-ups (`.md`) and small metrics (JSON/CSV/PNG under 1 MB). **DELETE** rejected-run `.joblib`, `.cbm`, and `.parquet` (regenerable at `pre-cleanup`). Copy the small files with `git mv` when tracked.

| Path | Size | Group | Experiment |
| --- | ---: | --- | --- |
| `output/rated_power_and_ratio_fix.md` | small | MOVE | E01 |
| `output/cap_ratio_comparison.json` | small | MOVE | E01 |
| `output/availability_correction_before_after.png` | small | MOVE | E01 |
| `output/{A,B,C,D}/` (5 small files each, 0.1 MB) | 0.4 MB | MOVE (whole; all <1 MB) | E01 |
| `output/catboost_variant_d.md` | small | MOVE | E02 |
| `output/catboost_D/` (6 small files) | 0.2 MB | MOVE | E02 |
| `output/pipeline/` (5 files; stage 1 MAE shows collapse) | 0.1 MB | MOVE | E04 |
| `output/rmse_stage1_quantile_stage2.md` | small | MOVE | E05 |
| `output/rmse_s1_quantile_s2/` | 0.1 MB | MOVE | E05 |
| `output/baseline_rmse_s1_quantile_s2/*.md` json png | ~0.2 MB | MOVE | E06 |
| `output/baseline_rmse_s1_quantile_s2/*.joblib` | ~4.5 MB | DELETE | E06 |
| `output/four_step_improvement.md` | small | MOVE | E07–E09 |
| `output/four_step_state.json` | small | MOVE | E07–E09 |
| `output/part2_outage_prob/` small json/png | ~0.2 MB | MOVE | E07 |
| `output/part2_outage_prob/*.joblib` | ~7 MB | DELETE | E07 |
| `output/production_none/` small json/png | ~0.2 MB | MOVE | E07 |
| `output/production_none/*.joblib` | ~7 MB | DELETE | E07 |
| `output/part1_s1_residual/` small | ~0.2 MB | MOVE | E08 |
| `output/part1_s1_residual/*.joblib` | ~5 MB | DELETE | E08 |
| `output/part1_rejected_restored_baseline/` small | ~0.2 MB | MOVE | E08 |
| `output/part1_rejected_restored_baseline/*.joblib` | ~4.5 MB | DELETE | E08 |
| `output/neso_demand_merge_report.md` | small | MOVE | E09 |
| `output/part4_neso_{none,small,full}/` small | ~0.6 MB | MOVE | E09 |
| `output/part4_neso_*/*.joblib` | ~20 MB | DELETE | E09 |
| `output/gated_stop_derate_correction.md` | small | MOVE | E10 |
| `output/gated_correction/*.md` json png | ~0.3 MB | MOVE | E10 |
| `output/gated_correction/**/*.{joblib,cbm,parquet}` | ~36 MB | DELETE | E10 |
| `output/stage1_sample_weighting.md` | small | MOVE | E11 |
| `output/stage1_sample_weighting/*.md` json png | ~0.3 MB | MOVE | E11 |
| `output/stage1_sample_weighting/**/*.{joblib,cbm,parquet}` | ~1.28 GB | DELETE | E11 |
| `output/derate_classifier.md` + `output/derate_classifier/*.md` json png | ~0.3 MB | MOVE | E12 |
| `output/derate_classifier/**/*.{joblib,cbm,parquet}` | ~1.20 GB | DELETE | E12 |
| `output/multiclass_outage_classifier.md` + folder `*.md` json png | ~0.3 MB | MOVE | E13 |
| `output/multiclass_outage_classifier/**/*.{joblib,cbm,parquet}` | ~1.23 GB | DELETE | E13 |
| `output/expanded_split_multiclass.md` + `comparison.json` `decision.json` `split_counts.json` `expanded_baseline/summary.json` + `expanded_baseline` json/png | ~0.5 MB | MOVE | E14 |
| `output/expanded_binary_baseline/` (6 small files) | 0.2 MB | MOVE | E14 |
| `output/expanded_split_multiclass/expanded_baseline/**/*.{joblib,cbm,parquet}` | large | DELETE | E14 |
| `output/expanded_split_multiclass/old_restricted_snapshot/**/*.{joblib,cbm,parquet}` | large | DELETE | E14 snapshot |
| `output/expanded_split_multiclass/old_restricted_snapshot/**/*.json` | small | MOVE | E14 |
| `output/expanded_split_multiclass/multiclass/*.md` json | small | MOVE | E15 |
| `output/expanded_multiclass/` (6 small files) | 0.2 MB | MOVE | E15 |
| `output/expanded_split_multiclass/multiclass/**/*.{joblib,cbm,parquet}` | ~5.9 GB folder total | DELETE | E15 |

Duplicate write-ups (`output/X.md` and `output/X/X.md`) are both MOVE into the same experiment folder; README will list both original paths.

### 3.8 Logs, MLflow, caches

| Path | Size | Group | Reason |
| --- | ---: | --- | --- |
| `logs/` (23 files) | 0.35 MB | DELETE | Regenerable run logs (already gitignored) |
| `mlflow.db` | 3.5 MB | DELETE | Tracking store |
| `mlflow_artifacts/` (219 files) | 43.9 MB | DELETE | Tracking artefacts |
| `mlruns/` | empty | DELETE | Empty tracking dir |
| `.ipynb_checkpoints/` | none found at repo root | DELETE if present | — |
| `.venv_wind_energy/` | not inventoried | KEEP as-is | Already gitignored; not part of cleanup |

No `tests/` directory exists.

---

## 4. Summary by group

| Group | What is counted | Approx. files | Approx. size |
| --- | --- | ---: | ---: |
| KEEP | Production code, live models, live results, live `data/prep` tables, raw data, README/LICENSE/requirements, `eda_results.ipynb` | ~240 | **~42.3 GB** (40.1 GB of that is raw SCADA left in place) |
| MOVE | Experiment scripts + write-ups + small JSON/PNG | ~120 | **~5 MB** |
| DELETE | Rejected binaries, experiment parquet dumps, leftover prep, logs, MLflow, pycache, `_cache` | ~500 | **~9.9 GB** |
| NEEDS DECISION | Notes, extra notebooks, `_init_.py`, derived raw folder, `main.py` classifier wiring, E02/E03 and E05/E06 folder merge, NESO join removal | 8 items | ~2.9 MB + 0.3 MB derived |

KEEP excluding raw data: **~2.2 GB** (`data/prep` production tables + live models/results).

---

## 5. Rejected-experiment code in shared files (planned diff, not applied)

### Separate files (move whole)

| File | Experiment |
| --- | --- |
| `src/add_neso_demand.py` | E09 |
| `src/calibrate_stage1.py` | E08 |
| `src/gated_stage2.py` | E10 |
| `src/derate_classifier.py` | E12 |
| `src/multiclass_outage_classifier.py` | E13/E15 |
| `src/run_cap_ratio_experiments.py` | E01 |
| `src/run_four_step_improvements.py` | E07–E09 |
| `src/run_gated_correction.py` | E10 |
| `src/run_stage1_sample_weighting.py` | E11 |
| `src/run_derate_classifier.py` | E12 |
| `src/run_multiclass_outage_classifier.py` | E13 |
| `src/run_expanded_split_multiclass.py` | E14/E15 |

`outage_classifier.py` stays.

### Shared files — lines to remove

#### `src/config.py`

Remove: `CATBOOST_PARAMS_RESIDUAL` (L47–59), `CATBOOST_PARAMS_MULTICLASS_CLF` (L74–88), `CATBOOST_PARAMS_ABNORMAL_STAGE2` (L89–101), `STAGE1_WEIGHT_*` (L106–110), `NESO_PRESET_SMALL/FULL`, `NESO_FEATURES`, `active_neso_features()`, `validate_neso_features()`. Keep `NESO_PRESET_NONE` only if something still references it; otherwise delete all NESO helpers.

`RuntimeSettings`: drop `neso_features`, `use_stage1_calibrator`, `gated_correction`, `blend_mode`, `blend_threshold`, `stage1_sample_weight`. Keep `apply_stage1_cap`, `ratio_max`, `run_name`, `stage2_extra_features`.

Keep `CATBOOST_PARAMS_OUTAGE_CLF`, `RESIDUAL_WS_EDGES`, `RESIDUAL_WS_LABELS` (evaluation bins).

Planned excerpt:

```diff
- CATBOOST_PARAMS_RESIDUAL = { ... }
- CATBOOST_PARAMS_MULTICLASS_CLF = { ... }
- CATBOOST_PARAMS_ABNORMAL_STAGE2 = { ... }
- STAGE1_WEIGHT_COL = "wind_speed"
- STAGE1_WEIGHT_LOW_MS = 6.0
- STAGE1_WEIGHT_HIGH_MS = 10.0
- STAGE1_WEIGHT_IN_BAND = 2.0
- STAGE1_WEIGHT_OUT_BAND = 1.0
- NESO_PRESET_NONE: list[str] = []
- NESO_PRESET_SMALL: list[str] = [ ... ]
- NESO_PRESET_FULL: list[str] = [ ... ]
- NESO_FEATURES: list[str] = list(NESO_PRESET_NONE)
  @dataclass
  class RuntimeSettings:
      apply_stage1_cap: bool = True
      ratio_max: float = RATIO_MAX
      run_name: str = "pipeline"
-     neso_features: list[str] | None = None
      stage2_extra_features: list[str] = field(default_factory=list)
-     use_stage1_calibrator: bool = True
-     gated_correction: bool = False
-     blend_mode: str = "soft"
-     blend_threshold: float = 0.5
-     stage1_sample_weight: bool = False
```

#### `src/inference_config.py`

```diff
  DEFAULT_INFERENCE_CONFIG = {
-     "stage1_calibrator": False,
      "outage_prob_feature": False,
-     "gated_correction": False,
-     "blend": "soft",
      "threshold": 0.5,
-     "neso_preset": "none",
-     "neso_features": [],
      "stage2_extra_features": [],
      "run_name": "pipeline",
-     "stage1_sample_weight": False,
-     "derate_prob_feature": False,
-     "derate_threshold": 0.5,
-     "multiclass_outage_feature": False,
  }
```

Live `models/inference_config.json` after Phase 2:

```json
{
  "outage_prob_feature": true,
  "threshold": 0.8,
  "stage2_extra_features": ["p_stopped_or_derated_next"],
  "run_name": "expanded_binary_baseline"
}
```

#### `src/modelling_stage1.py`

- Drop weight-constant imports (L44–48).
- Delete `stage1_sample_weights` (L112–130).
- `fit_regressor`: delete `sample_weight` argument and the `apply_stage1_weights` block (L140, L153–163, L175–178); always build an unweighted `Pool`.
- `publish_power_available`: delete calibrator hook L250–255 (`if calibrator.exists() and SETTINGS.use_stage1_calibrator`).
- Delete `sample_weight` key from `model_report_stage1` (L425–434).

```diff
- def stage1_sample_weights(frame: pl.DataFrame) -> np.ndarray:
-     ...
  def fit_regressor(..., sample_weight: np.ndarray | None = None) -> CatBoostRegressor:
-     apply_stage1_weights = (
-         sample_weight is not None
-         or (SETTINGS.stage1_sample_weight and target == TARGET and STAGE1_WEIGHT_COL in trainable.columns)
-     )
-     if apply_stage1_weights:
-         weights = ...
-     ...
-     if weights is None:
          train_pool = Pool(pdf, y, cat_features=cats or None)
-     else:
-         train_pool = Pool(pdf, y, cat_features=cats or None, weight=weights)
```

Public functions `run`, `publish_power_available`, `fit_regressor`, `predict_values`, `categorical_features`, `model_matrix` stay.

#### `src/prediction.py`

```diff
- from src.calibrate_stage1 import apply_to_stage1_predictions
- from src.inference_config import load_inference_config
  def _stage2_correction(...):
-     if inference.get("gated_correction") or SETTINGS.gated_correction:
-         from src.gated_stage2 import predict_gated
-         return predict_gated(stage2_rows)
      ...
          power_pred = predict_values(...)
-         if inference.get("stage1_calibrator") and SETTINGS.use_stage1_calibrator:
-             power_pred = apply_to_stage1_predictions(stage1_rows, power_pred)
```

Keep loading `inference_config` only if still needed; after gated/calibrator removal it is unused in this file unless we keep a comment. Planned: stop importing it from `prediction.py`.

#### `src/features_engineering_stage2.py`

```diff
- from src.add_neso_demand import attach_demand_features
- from src.config import (..., NESO_PRESET_FULL, active_neso_features, validate_neso_features)
  STAGE2_COLUMNS = [
      ...
      "time_since_last_curtailment",
-     *NESO_PRESET_FULL,
  ]
  BASE_STAGE2_FEATURES = [
      ...
-         *NESO_PRESET_FULL,
  ]
  def stage2_model_features() -> list[str]:
      extras = ...
-     neso = active_neso_features()
-     banned = [name for name in extras + neso if name in LEAKAGE_COLUMNS]
+     banned = [name for name in extras if name in LEAKAGE_COLUMNS]
      ...
-     return unique_keep_order(BASE_STAGE2_FEATURES + neso + extras)
+     return unique_keep_order(BASE_STAGE2_FEATURES + extras)
  def run():
      ...
-     published = attach_demand_features(published)
-     require_columns(published.columns, NESO_PRESET_FULL, "features_stage2 NESO join")
-     validate_neso_features(published.columns, "features_stage2")
```

**Behaviour note:** this changes `features_stage2.parquet` schema (drops 18 NESO columns). The production model does not use those columns (`neso_features: []`). Predictions should match after a rebuild. If you want zero schema change, keep the join and only stop adding NESO names to the **model** feature list. **Please choose.**

#### `src/data_splitting_stage2.py`

```diff
- from src.config import MIN_DENOM_FRAC, NESO_PRESET_FULL, RATED_KW, SETTINGS
+ from src.config import MIN_DENOM_FRAC, RATED_KW, SETTINGS
          "time_since_last_curtailment",
-         *NESO_PRESET_FULL,
      ).select(STAGE2_COLUMNS)
```

#### `src/modelling_stage2.py`

```diff
- from src.config import (..., active_neso_features, validate_neso_features)
  def run():
      features = stage2_model_features()
-     neso = active_neso_features()
      require_columns(...)
-     validate_neso_features(train.columns, "stage2_train")
-     validate_neso_features(features, "stage 2 model feature list")
-     log.info("stage 2 NESO demand features (%s): %s", len(neso), neso)
      ...
-             "neso_features": neso,
      report = {
-         "neso_demand_features": neso,
      }
-                 "n_neso_features": len(neso),
```

#### `src/outage_classifier.py`

```diff
- from src.config import (..., active_neso_features, ...)
  def outage_feature_list() -> list[str]:
-     extras = [name for name in active_neso_features() if name not in BASE_OUTAGE_FEATURES]
-     return BASE_OUTAGE_FEATURES + extras
+     return list(BASE_OUTAGE_FEATURES)
```

Production already uses NESO none, so the feature list is unchanged.

#### `src/main.py`

```diff
-         logger.info('STEP 6: Feature engineering for stage 2 (includes NESO demand join)')
+         logger.info('STEP 6: Feature engineering for stage 2')
```

Optional (NEEDS DECISION): after STEP 7, call `from src.outage_classifier import run as run_outage_clf`.

#### `src/wind_bins.py`

Keep `ws_bin_expr`. After moving `calibrate_stage1.py`, `season_expr` is unused. Planned: leave it (harmless) unless you prefer deleting it.

#### `src/mlflow_tracking.py`

Keep the `lightgbm` branch. It is dead on the production path and does not change results.

#### `src/evaluating.py`

No experiment-only code paths. Wind-bin reporting stays.

---

## 6. Proposed `experiments/` layout (Phase 2, after approval)

```
README_EXPERIMENTS.md                          # repo root
experiments/
  README.md                                    # points at ../README_EXPERIMENTS.md
  E01_two_stage_lightgbm/
  E02_two_stage_catboost/
  E03_catboost_monotone_ws_capped/             # write-up only unless you merge with E02
  E04_catboost_quantile_stage1/
  E05_rmse_s1_quantile_s2/
  E06_two_stage_basic_original_split/
  E07_stop_derate_classifier/                  # write-ups + metrics only; code stays in src/
  E08_stage1_residual_calibration/
  E09_neso_demand_features/
  E10_gated_stop_derate_correction/
  E11_stage1_sample_weighting/
  E12_derate_classifier/
  E13_multiclass_original_split/
  E14_expanded_training_window/                # write-ups + metrics; production code stays
  E15_multiclass_expanded_split/
```

No `E16_*` folder. Optional grouping `E01_E02_E09_reference/` is **not** used unless you prefer write-ups-only experiments bundled that way.

Each experiment README will say: rerun at tag `pre-cleanup`; do not expect the archived scripts to run against the cleaned `src/`.

---

## 7. `.gitignore` updates (Phase 2)

Current file already ignores `data/`, `*.parquet`, `logs/`, `mlflow.db`, `mlflow_artifacts/`, `__pycache__/`. It also ignores `*.json`, which is too broad (production JSON is force-tracked).

Planned:

```
# Generated models (keep inference_config.json)
models/*.joblib
models/*.cbm
!models/inference_config.json

# Tracking / caches
mlflow.db
mlflow_artifacts/
mlruns/
logs/
__pycache__/
.ipynb_checkpoints/

# Data (raw + prep stay local)
data/
*.parquet
```

Stop ignoring all `*.json`. Then `git rm --cached` already-tracked `.joblib`/`.cbm` under `models/` and `output/`. Note those paths in `CLEANUP_LOG.md`.

---

## 8. Decisions I need before Phase 2

1. **Wire `outage_classifier` into `main.py`?** Recommended yes (new STEP 7b). Otherwise a clean `python -m src.main` cannot reproduce production.
2. **Remove the NESO join from stage 2 features?** Recommended yes (E09 rejected; model unused). Schema of `features_stage2.parquet` changes; predictions should not.
3. **E02 vs E03:** merge into one folder (`E02_E03_catboost_rmse_monotone`) because monotone was on from the first CatBoost run, or keep an empty E03 README stating “no separate artefact”?
4. **E05 vs E06:** keep two folders (E05 = the run, E06 = frozen baseline snapshot) or merge?
5. **`eda.ipynb`, `eda_normal_operation.ipynb`, `notes_*.md`:** keep in repo root, move to `experiments/notes/`, or leave as NEEDS DECISION and do nothing?
6. **`src/_init_.py`:** delete?
7. **`data/raw/kelmarsh_v4_derived/`:** leave with raw data?

I will not move, delete, edit shared files, or push until you approve this plan (and answer the items above, or tell me to use the recommended defaults: 1 yes, 2 yes, 3 merge E02+E03 with a note, 4 keep E05 and E06 as two folders, 5 leave notes/EDA untouched, 6 delete `_init_.py`, 7 leave derived folder in `data/raw`).
