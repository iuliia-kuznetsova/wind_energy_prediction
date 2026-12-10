# Expanded-split experiment rerun — plan

**Status: Phase 2 — e07 ACCEPTED (val 37.5285 / test 34.6648); next e08** on branch `rerun/expanded-ladder` (from `cleanup/final-solution`). Tag `pre-cleanup` is the original-split archive snapshot; tag `phase1-done` is the Phase 1 template/tools state. Nothing is pushed, merged, or tagged without approval.

**References (expanded split, template production config).**

| | Test delivered MAE | Val delivered MAE | Classifier probabilities |
| --- | ---: | ---: | --- |
| Legacy in-sample (check a) | **34.6821** | **37.6413** | in-sample (`results/legacy_reference.json`) |
| Ladder reference (check b) | **34.6648** | **37.5285** | OOF, 5 chronological folds (`results/ladder_reference.json`) |

The final pipeline uses **OOF** classifier probabilities. 34.6821 / 37.6413 remain the legacy in-sample match to cleaned production, not the ladder target.

Working rule: every hyperparameter is copied from an archived script or write-up, with the path named.

## Decisions (Q1–Q13, locked)

| Q | Decision |
| --- | --- |
| Q1 | **A** — no NESO until e09. e06 freeze has 42 stage-2 features, no classifier. |
| Q2 | e04 stage 2 stays **RMSE depth 6**. |
| Q3 | Re-select the classifier threshold by **F1 on expanded validation** and log it. |
| Q4 | **B** — OOF classifier probabilities (5 chronological folds) in all classifier experiments. |
| Q5 | Re-select the gated blend on expanded validation; log mode and threshold. |
| Q6 | Pin **`thread_count=8`** (CatBoost) and **`n_jobs=8`** (LightGBM); record in `train_config.json` with CPU model and core count. |
| Q7 | Gated ACCEPTED only if val MAE improves by **≥ 0.15 kW**. Drop the 0.3 kW clause. |
| Q8 | **Identical `src/` file set** in every experiment. Flags skip unused modules. |
| Q9 | LightGBM OOF = **five chronological timestamp folds**. |
| Q10 | Install a **pinned lightgbm** in `.venv_cleanup` and record the version. |
| Q11 | Smoke test **~2 weeks** (`SMOKE_MAX_TIMESTAMPS=2016`); window **must contain stopped and derated rows**. |
| Q12 | a1–a3 are **ANALYSIS** only; never a parent. |
| Q13 | Branch **`rerun/expanded-ladder`**. |

**Design changes (locked).**

1. **Two-stage template check** (not part of the ladder). (a) Legacy mode: in-sample classifier probabilities, threads unset — must match test 34.6821 / val 37.6413 within 0.01 kW. (b) Switch to the new defaults (OOF classifier, `thread_count=8` / `n_jobs=8`), run again, and record that as the **ladder reference**.
2. **e01b**: winning e01 preset **without** the monotone constraint. It is the parent of e02, so e02 changes the backend only.
3. **e02–e05**: each step is compared with its **predecessor** and the status is reported, but the chain **always continues with the defined configuration**. Accept/reject parent switching applies from **e06** onward. e06 freezes **e05** (RMSE depth 5 + quantile depth 6), not “best of e01–e05”.
4. **Limitation:** validation is used for early stopping, threshold selection and the gated blend grid, so validation MAE is slightly optimistic.
5. **Before e09:** verify NESO CSVs cover 2016–2017 and report missing rows.

---

## 1. The ladder

**Split for every new run (except a1–a3 training windows).** Train all turbines 2016–2022, validate all turbines 2023, test turbine 2 2024. Seed 42. Origin-safe features only. Five chronological timestamp OOF folds for stage 1 whenever stage 1 is trained (`N_OOF_FOLDS = 5`, current `src/modelling_stage1.py`). Stage 2 targets are rebuilt from those OOF predictions. Final delivered power = clip(stage1 × correction, 0, 2150) kW. Correction clip `[0, RATIO_MAX]`.

**Parent rule.**

- **e01 → e01b → e02 → e03 → e04 → e05:** `PARENT` is always the defined predecessor. Compare and report status vs that predecessor; **do not switch the chain** if the step is rejected.
- **e06 onward:** ACCEPTED → becomes parent for later steps. REJECTED / REJECTED_COLLAPSED / INCONSISTENT / NO_MEANINGFUL_DIFFERENCE → parent unchanged.
- `PARENT` is declared in `config_<id>.py` and the experiment README. Live pointer: repo-level `results/ladder_state.json`.

**Acceptance (fixed).** Selection uses expanded validation delivered MAE only. Test is reporting. ACCEPTED iff val delivered MAE is ≥ 0.15 kW better than the parent. Within 0.15 kW: `NO_MEANINGFUL_DIFFERENCE`, update files, stop, ask. If val improves but test delivered MAE is > 0.1 kW worse, or stopped-only or derated-only test MAE is > 10% worse: `INCONSISTENT`, do not accept. Test never breaks a tie the other way.

Old original-split numbers stay in a labelled appendix of `README_EXPERIMENTS.md`. They are not used as parents or as acceptance numbers.

### Shared constants (all CatBoost experiments unless an experiment overrides)

From `pre-cleanup:src/config.py` and current `src/config.py`:

| Name | Value | Source |
| --- | --- | --- |
| `RATED_KW` | 2050 | `src/config.py` |
| `TECH_MAX_KW` | 2150 | `src/config.py` |
| `RATED_WS` | 12.5 | `src/config.py` |
| `RATIO_MAX` | 1.25 (e01 presets A/B use 1.00) | `src/config.py`; E01 write-up |
| `MIN_DENOM_FRAC` | 0.05 | `src/config.py` |
| `RANDOM_STATE` | 42 | `src/config.py` |
| `N_OOF_FOLDS` | 5 chronological timestamp folds | current `modelling_stage1.py`; E01 write-up |
| Stage 1 features | 29, including `wind_speed` and `ws_capped` (index 7) | `src/features_engineering_stage1.py` |
| Stage 1 target | `power_actual` on normal unconstrained rows, unclipped | E01/E02 write-ups |
| Stage 2 base features | 42 (no NESO, no classifier probability) | `BASE_STAGE2_FEATURES` in `features_engineering_stage2.py` |
| Stage 1 cat features | `turbine_id` | E02 write-up |
| Stage 2 cat features | `turbine_id`, `state_label_lag1` | E02 write-up |
| Early stopping | 2023 validation split, `use_best_model=True` | E02 write-up |

**NESO.** None until e09 (Q1 A). e05/e06/e07/e08 have 42 stage-2 base features (plus classifier columns when those experiments add them). Before the e09 run, verify NESO files cover 2016–2017 and report missing rows.

### e01 (old E01) — Two-stage LightGBM / LightGBM, cap×ratio grid

| | |
| --- | --- |
| Directory | `experiments/e01/` |
| Parent | none (starts the ladder) |
| Single change | First two-stage stack + rated-power/ratio grid A–D |
| How to run | `python experiments/e01/src/main_e01.py --preset A` (then B, C, D) |
| Choose | variant with the best **expanded** validation delivered MAE. That variant is the first parent. |

**Hyperparameters.** LightGBM constructor recovered from `c89ee3d:src/modelling_stage1.py` (stage 2 called the same `fit_regressor`):

```
n_estimators=120, learning_rate=0.05, num_leaves=31,
subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
random_state=42, n_jobs=8, verbose=-1
```

(`n_jobs` pinned at 8 per Q6; archived code used `-1`.)

Not on `c89ee3d` but required by `experiments/E01_two_stage_lightgbm/rated_power_and_ratio_fix.md` (the A–D run that produced the archived metrics):

- `ws_capped` with LightGBM `monotone_constraints` `+1` at index 7, `0` elsewhere (including raw `wind_speed`)
- OOF = **five chronological timestamp folds**, not the year-holdout OOF in `c89ee3d`
- Variants:

| Preset | `apply_stage1_cap` | `RATIO_MAX` |
| --- | --- | --- |
| A | false | 1.00 |
| B | true | 1.00 |
| C | false | 1.25 |
| D | true | 1.25 |

Results under `experiments/e01/results/<preset>/`. Archive copy first: `experiments/_archive/E01/original/`.

**Acceptance.** Best val MAE among A–D. No parent comparison. Recommended production setting in the write-up was D; on the expanded split the winner may differ.

**Results (expanded split, recorded).** LightGBM 4.7.0; `n_jobs=8`; CPU Intel Core Ultra 7 155H (16 cores / 22 threads). First attempt failed because LightGBM 4.7 rejects string `turbine_id`; categoricals are now pandas `Categorical` in `modelling_s1.py` (copied from `_template` to every experiment). A=B and C=D on this data (stage-1 cap at 2150 kW does not change delivered MAE). Winner **C** by the recorded rule (lowest val MAE, then preset letter). `winning_preset.json` is in place for e01b.

| Preset | Cap | Ratio | Val MAE | Test MAE | Val skill | Test skill |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | off | 1.00 | 40.1583 | 37.5541 | 0.5740 | 0.6183 |
| B | on | 1.00 | 40.1583 | 37.5541 | 0.5740 | 0.6183 |
| **C** | off | 1.25 | **37.2744** | 36.7167 | 0.6046 | 0.6269 |
| D | on | 1.25 | 37.2744 | 36.7167 | 0.6046 | 0.6269 |

Winner C vs ladder reference (34.6648 / 37.5285): val **−0.2541** kW (better), test **+2.0519** kW (worse). Status **BASELINE** (no parent). files_read: 17 paths, all under `experiments/e01/`. MLflow: 10 runs in `experiments/e01/mlflow_artifacts/mlflow.db`. Logs in `experiments/e01/logs/`.

### e01b — Winning e01 preset, no monotone

| | |
| --- | --- |
| Directory | `experiments/e01b/` |
| Parent | e01 winning preset |
| Single change | Drop LightGBM monotone constraint on `ws_capped` |
| How to run | `python experiments/e01b/src/main_e01b.py` |

Same LightGBM hyperparameters as e01. Cap/ratio are **not** set by hand: `main_e01b.py` reads `experiments/e01/results/winning_preset.json` (lowest expanded-validation delivered MAE among A–D) and calls `apply_preset`. `monotone_constraints` off.

**Acceptance.** Compared with e01 and reported. Chain continues to e02 from e01b regardless.

**Results.** Inherited preset **C** (`apply_stage1_cap=false`, `ratio_max=1.25`). Monotone off.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e01 C (parent) | 37.2744 | 36.7167 | 0.6046 | 0.6269 |
| **e01b** | **37.0970** | **36.6399** | 0.6065 | 0.6276 |

Val improved **0.1774 kW** (≥ 0.15). Test **−0.0768 kW** (better). Weekly-block bootstrap val mean diff −0.1766 kW (95% CI [−0.2436, −0.1188]). Status **ACCEPTED**. Chain continues to e02 from e01b.

### e02 (old E02) — CatBoost RMSE / RMSE, no monotone

| | |
| --- | --- |
| Directory | `experiments/e02/` |
| Parent | e01b |
| Single change | LightGBM → CatBoost RMSE both stages; still **no** monotone |
| How to run | `python experiments/e02/src/main_e02.py` |

**Hyperparameters** from `experiments/E02_E03_catboost_rmse_monotone/catboost_variant_d.md` (both stages), with `thread_count=8`:

```
loss_function=RMSE, iterations=2000, learning_rate=0.03, depth=6,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100, thread_count=8
```

No `monotone_constraints`. There is **no archived no-monotone CatBoost run**; this is a new artefact on the expanded split.

**Acceptance.** Compared with e01b and reported. Chain continues to e03 from e02 regardless.

**Results.** Inherited preset **C**. CatBoost RMSE depth 6 both stages, monotone off.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e01b (parent) | 37.0970 | 36.6399 | 0.6065 | 0.6276 |
| **e02** | **36.6723** | **35.0070** | 0.6110 | 0.6442 |

Val improved **0.4247 kW**. Test **−1.6329 kW**. Weekly-block bootstrap val mean diff −0.4075 kW (95% CI [−0.7535, +0.0428], crosses zero). Status **ACCEPTED** on the 0.15 kW MAE rule. Chain continues to e03 from e02.

### e03 (old E03) — Same as e02, monotone `ws_capped`

| | |
| --- | --- |
| Directory | `experiments/e03/` |
| Parent | e02 |
| Single change | Stage 1 `monotone_constraints = {"ws_capped": 1}` |
| How to run | `python experiments/e03/src/main_e03.py` |

Same CatBoost RMSE depth-6 params as e02 plus monotone. This is the configuration that existed as CatBoost D in the original study.

**Acceptance.** Compared with e02 and reported. Chain continues to e04 from e03 regardless.

**Results.** Inherited preset **C**. Same CatBoost RMSE depth 6 as e02, plus monotone on `ws_capped`.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e02 (parent) | 36.6723 | 35.0070 | 0.6110 | 0.6442 |
| **e03** | **37.2380** | **35.2090** | 0.6050 | 0.6422 |

Val **+0.5657 kW** (worse). Test **+0.2020 kW** (worse). Weekly-block bootstrap val mean diff +0.5300 kW (95% CI [0.3479, 0.6812]). Status **REJECTED**. Chain still continues to e04 with parent **e03**.

### e04 (old E04) — Stage 1 Quantile, monotone; stage 2 CatBoost RMSE

| | |
| --- | --- |
| Directory | `experiments/e04/` |
| Parent | e03 |
| Single change | Stage 1 `loss_function=Quantile:alpha=0.5` (still monotone, still depth 6) |
| How to run | `python experiments/e04/src/main_e04.py` |

Stage 2 stays RMSE depth 6 (Q2). Collapse check: stage 1 prediction range must reach ≥ 1900 kW at the highest wind speeds, and stage 1 MAE on normal rows must be no worse than 1.5× the predecessor. Otherwise `REJECTED_COLLAPSED`. Fold abort already in production code: held-out max < 1000 kW raises.

**Acceptance.** Collapse check first; then compared with e03 and reported. Chain continues to e05 from e04 regardless.

**Results.** Inherited preset **C**. Stage 1 Quantile:alpha=0.5 depth 6 with monotone on `ws_capped`. Fold 0 held-out max **408.5 kW** (best_iteration=452). Abort threshold is 1000 kW, so OOF and stage 2 were not run. Same collapse as original-split E04 (~410 kW). Status **REJECTED_COLLAPSED**. No delivered MAE. Chain still continues to e05 with parent **e04**.

### e05 (old E05) — RMSE depth 5 monotone stage 1; Quantile depth 6 stage 2

| | |
| --- | --- |
| Directory | `experiments/e05/` |
| Parent | e04 |
| Single change | Restore stage 1 RMSE **depth 5** monotone; stage 2 **Quantile:alpha=0.5 depth 6**; OOF rebuilt |
| How to run | `python experiments/e05/src/main_e05.py` |

**Hyperparameters** from `experiments/E05_rmse_s1_quantile_s2/rmse_stage1_quantile_stage2.md`:

Stage 1:
```
loss_function=RMSE, iterations=2000, learning_rate=0.03, depth=5,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100, monotone_constraints={ws_capped: 1}
```

Stage 2:
```
loss_function=Quantile:alpha=0.5, iterations=2000, learning_rate=0.03, depth=6,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100
```

No NESO (Q1 A). Original E05 also had 18 NESO columns; that is deferred to e09.

**Acceptance.** Compared with e04 and reported. Chain continues to e06 from **e05** regardless (e06 freezes this defined config).

**Results.** Inherited preset **C**. Stage 1 RMSE depth 5 monotone; stage 2 Quantile:alpha=0.5 depth 6. Fold held-out maxima 2005.9, 2056.2, 2060.6, 2051.0, 2064.3 kW (no collapse). First attempt on 2026-12-10 died during fold 1 when Windows Update rebooted the machine; this is the from-scratch rerun.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e04 (parent) | — | — | — | — |
| **e05** | **38.1007** | **35.0242** | 0.5958 | 0.6441 |

e04 has no delivered MAE (`REJECTED_COLLAPSED`), so there is no MAE comparison. Status **REPORTED**. Chain continues to e06, which freezes this config.

### e06 (old E06) — Freeze the current parent

| | |
| --- | --- |
| Directory | `experiments/e06/` |
| Parent | e05 |
| Single change | none — documented baseline for e07–e13 |
| How to run | `python experiments/e06/src/main_e06.py` |

One from-scratch rerun of the **e05** config. It must reproduce e05 val/test delivered MAE within 0.01 kW; a larger gap is a reproducibility failure, not a modelling decision.

**Feature set.** No NESO, 42 stage-2 features, no classifier (Q1 A). Parent switching starts here: e07’s parent is e06.

**Acceptance.** N/A (baseline). Decision recorded as `BASELINE`. From this step on, ACCEPTED experiments become the parent.

**Results.** From-scratch rerun of e05. `APPLY_STAGE1_CAP` was corrected to false before the run so the freeze matches preset C (the generated config still had the template cap on). Val and test delivered MAE match e05 exactly.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e05 | 38.1007 | 35.0242 | 0.5958 | 0.6441 |
| **e06** | **38.1007** | **35.0242** | 0.5958 | 0.6441 |

Delta **0.0000 kW** on both splits (tolerance 0.01 kW). Status **BASELINE**. Parent for e07 is e06.

### e07 (old E07) — Binary stop/derate classifier

| | |
| --- | --- |
| Directory | `experiments/e07/` |
| Parent | e06 |
| Single change | Origin-time binary CatBoost Logloss; `p_stopped_or_derated_next` added to stage 2 |
| How to run | `python experiments/e07/src/main_e07.py` |

**Hyperparameters** from `pre-cleanup:src/config.py` `CATBOOST_PARAMS_OUTAGE_CLF` and `src/outage_classifier.py`:

```
loss_function=Logloss, iterations=2000, learning_rate=0.03, depth=5,
l2_leaf_reg=3.0, random_seed=42, auto_class_weights=Balanced,
grow_policy=SymmetricTree, od_type=Iter, od_wait=100
```

- Features: `BASE_OUTAGE_FEATURES` (25 origin-time columns including `power_available`). Label: target-time event state ∈ {stopped, derated}. Power-based labels are compared, not merged.
- Threshold: re-select F1 on expanded validation from `{0.1, 0.2, …, 0.8}` and log it (Q3).
- Train-set probabilities: **5 chronological OOF folds** (Q4 B). Val/test use the full-training classifier.

**Acceptance.** Rule 2 vs e06 (≥ 0.15 kW val MAE).

**Results.** Classifier threshold re-selected on expanded validation: **0.80** (val PR-AUC 0.9003, F1 0.7722). `APPLY_STAGE1_CAP=false` so the only change from e06 is the classifier.

| | Val MAE | Test MAE | Val skill | Test skill |
| --- | ---: | ---: | ---: | ---: |
| e06 (parent) | 38.1007 | 35.0242 | 0.5958 | 0.6441 |
| **e07** | **37.5285** | **34.6648** | 0.6019 | 0.6477 |

Val improved **0.5722 kW**. Test **−0.3594 kW** (better). Status **ACCEPTED**. These delivered numbers match the ladder reference. Parent for e08 is e07.

### e08 (old E08) — Stage 1 residual calibration

| | |
| --- | --- |
| Directory | `experiments/e08/` |
| Parent | current parent after e07 |
| Single change | Depth-4 RMSE CatBoost on OOF residuals, added back to stage 1; stage 2 rebuilt |
| How to run | `python experiments/e08/src/main_e08.py` |

**Hyperparameters** from `pre-cleanup:src/config.py` `CATBOOST_PARAMS_RESIDUAL` and `experiments/E08_stage1_residual_calibration/calibrate_stage1.py`:

```
loss_function=RMSE, iterations=500, learning_rate=0.03, depth=4,
l2_leaf_reg=5.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=50
```

Features: `ws_bin`, `wind_speed`, `air_density`, `season`, `turbine_id` (`RESIDUAL_FEATURES`). Target: `power_actual − power_available` on unconstrained training OOF rows. Apply: `clip(power_available + residual, 0, TECH_MAX_KW)`. No monotone constraint.

**Extra check.** 6–8 and 8–10 m/s **stage 1 bias** must move toward zero. If they do not, reject even if delivered MAE improves.

**Acceptance.** Extra bias check + rule 2 vs parent.

### e09 (old E09) — NESO none / small / full

| | |
| --- | --- |
| Directory | `experiments/e09/` |
| Parent | current parent after e08 |
| Single change | NESO demand features at forecast origin |
| How to run | `python experiments/e09/src/main_e09.py --preset none` (then `small`, `full`) |

**Join** from `experiments/E09_neso_demand_features/add_neso_demand.py` and `neso_demand_merge_report.md`:

- Origin = `timestamp − 10min`
- `merge_asof(..., direction="backward", tolerance=2h)` on `forecast_origin_utc` vs `available_at_utc`
- Percentiles fit on 2018-01-01 … 2021-12-31 only
- Leakage check (must pass before training): 0 rows with demand published after the origin; 0 duplicate `(timestamp, turbine_id)`; report forward-filled cell count (original report: 0)
- **Before training:** verify NESO CSVs cover 2016–2017 and report missing rows (design change 5)

**Presets** from `pre-cleanup:src/config.py`:

- `none`: `[]`
- `small` (3): `residual_demand_mw`, `embedded_wind_penetration`, `demand_percentile`
- `full` (18): `system_demand_mw`, `transmission_system_demand_mw`, `england_wales_demand_mw`, `embedded_wind_generation_mw`, `embedded_wind_capacity_mw`, `embedded_solar_generation_mw`, `embedded_solar_capacity_mw`, `residual_demand_mw`, `embedded_wind_penetration`, `embedded_wind_capacity_factor`, `embedded_solar_capacity_factor`, `non_bm_storage_mw`, `pump_storage_pumping_mw`, `net_interconnector_flow_mw`, `demand_ramp_30m_mw`, `demand_ramp_1h_mw`, `demand_percentile`, `residual_demand_percentile`

**NESO rule.** Richer must beat simpler by > 0.15 kW val MAE (full vs small, small vs none). Then the winning preset is compared with the parent via rule 2. Results under `experiments/e09/results/<preset>/`.

### e10 (old E10) — Gated stop/derate correction

| | |
| --- | --- |
| Directory | `experiments/e10/` |
| Parent | current parent after e09 |
| Single change | Normal Quantile stage 2 + abnormal RMSE stage 2, blended with `p_stopped_or_derated_next` |
| How to run | `python experiments/e10/src/main_e10.py` |

Requires the e07 classifier to be in the parent. If the parent has no classifier, this run is blocked and reported.

**Hyperparameters** from `experiments/E10_gated_stop_derate_correction/gated_stop_derate_correction.md` and `CATBOOST_PARAMS_ABNORMAL_STAGE2`:

- Normal: same as production stage 2 Quantile depth 6, trained on rows that are **not** stopped/derated at the target time
- Abnormal: `RMSE, iterations=1000, learning_rate=0.03, depth=5, l2_leaf_reg=5.0, od_wait=50`, trained only on stopped/derated target-time rows
- Blend grid on expanded validation only: modes `{soft, hard, gated_soft}` × thresholds `{0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8}`. Re-select; log mode and threshold (Q5). Original selected `gated_soft` @ 0.8.

**Acceptance.** Rule 2 only: val MAE must improve by ≥ 0.15 kW (Q7). Requires the classifier in the parent.

### e11 (old E11) — Stage 1 sample weighting

| | |
| --- | --- |
| Directory | `experiments/e11/` |
| Parent | current parent after e10 |
| Single change | Train-only weight 2.0 when origin `wind_speed` ∈ [6, 10) m/s, else 1.0; OOF + stage 2 rebuilt |
| How to run | `python experiments/e11/src/main_e11.py` |

From `pre-cleanup:src/config.py`: `STAGE1_WEIGHT_COL=wind_speed`, `LOW=6`, `HIGH=10`, `IN_BAND=2.0`, `OUT_BAND=1.0`.

**Acceptance.** Rule 2 vs parent.

### e12 (old E12) — Derate-specific classifier

| | |
| --- | --- |
| Directory | `experiments/e12/` |
| Parent | current parent after e11 |
| Single change | Extra binary `p_derated_next` beside `p_stopped_or_derated_next` |
| How to run | `python experiments/e12/src/main_e12.py` |

Same `CATBOOST_PARAMS_OUTAGE_CLF`. Label: `is_derated_next = 1` iff target-time state is `derated`. Threshold from the same val F1 grid. Requires the e07 classifier in the parent.

**Acceptance.** Rule 2 vs parent.

### e13 (old E13) — Multiclass outage classifier

| | |
| --- | --- |
| Directory | `experiments/e13/` |
| Parent | current parent after e12 |
| Single change | Replace `p_stopped_or_derated_next` with `p_normal_next`, `p_stopped_next`, `p_derated_next` |
| How to run | `python experiments/e13/src/main_e13.py` |

**Hyperparameters** from `pre-cleanup:src/config.py` `CATBOOST_PARAMS_MULTICLASS_CLF`:

```
loss_function=MultiClass, iterations=2000, learning_rate=0.03, depth=5,
l2_leaf_reg=3.0, random_seed=42, auto_class_weights=Balanced,
classes_count=3, grow_policy=SymmetricTree, od_type=Iter, od_wait=100
```

Classes: `normal=0` (including curtailed), `stopped=1`, `derated=2`. Null target-time states dropped from training.

**Acceptance.** Rule 2 vs parent. Old E15 (multiclass on expanded split) is **not** a separate new id; e13 is that experiment on the expanded ladder.

### a1, a2, a3 — split ablations vs the final parent

Each is trained from scratch with the **final parent’s model config** (whatever is accepted after e13), changing only the training window. Scored on **expanded validation** (all turbines, 2023) and the usual test (T2 2024). Parent for comparison is the final ladder parent on the same rows.

Original-split excludes (from the E02 write-up; current `DEFAULT_EXCLUDE_*` are already expanded):

| Id | Directory | Train window | `exclude_years` | `exclude_train` |
| --- | --- | --- | --- | --- |
| a1 | `experiments/a1/` | original | `(2016, 2017)` | `(4,)` |
| a2 | `experiments/a2/` | original + turbine 4 | `(2016, 2017)` | `()` |
| a3 | `experiments/a3/` | original + 2016–2017 | `()` | `(4,)` |

a1 also reports the old-split val slice (2023, turbines 1, 2, 3, 5, 6) and turbine 4 separately, next to the parent on those same rows.

Status **ANALYSIS**. They never become parent (Q12).

---

## 2. Template design

### 2.1 Source

`experiments/_template/` is copied from the **current cleaned production** tree (`src/` on `cleanup/final-solution`): expanded split, e07-style binary classifier, no NESO, RMSE depth-5 monotone stage 1, Quantile depth-6 stage 2. That is the configuration that recorded test MAE 34.6821 / val 37.6413.

The template is **not** e01. Experiments are generated from it by `tools/new_experiment.py` plus a declared patch (almost always `config_<id>.py` switches).

### 2.2 Scripts and responsibilities

Paths inside the template (and every experiment) are `Path(__file__).resolve().parents[1]` except `data/raw/`, which is `KELMARSH_RAW_DIR` or `<repo>/data/raw`. Writes stay inside the experiment directory, under `results/prepared/`, `models/`, `results/`, `logs/`, `mlflow_artifacts/`.

| Script | Responsibility |
| --- | --- |
| `src/main_<id>.py` | CLI: `--seed` (default 42), optional `--preset`. Archive previous `models/` + `results/` to `results/_previous/<timestamp>/`. Empty those dirs. Run the chain. |
| `src/config_<id>.py` | Every switch and hyperparameter. `EXPERIMENT_ID`, `PARENT`, `SEED`, split excludes, model params, feature flags. |
| `src/utils.py` | Logging to `logs/run_<timestamp>.log`; MLflow file store `mlflow_artifacts/`; seed; path helpers; **read guard** (fail if training reads `.joblib`/`.cbm`/OOF parquet that existed before the run, or any path outside `data/raw/` and this experiment’s `results/prepared/`); write `results/files_read.txt`. |
| `src/data_preprocessing.py` | SCADA merge → `results/prepared/scada_merged.parquet` |
| `src/features_engineering_s1.py` | Stage 1 features → `results/prepared/features.parquet` |
| `src/data_splitting_s1.py` | Stage 1 splits (expanded defaults) |
| `src/modelling_s1.py` | Stage 1 train + 5-fold OOF `power_available`; optional residual calibrator hook (off by default) |
| `src/outage_classifier.py` | Binary (and, via config, derate / multiclass) origin-time classifier; skipped when `USE_OUTAGE_CLF=False` |
| `src/features_engineering_s2.py` | Correction target + stage 2 features; optional NESO join |
| `src/data_splitting_s2.py` | Stage 2 splits |
| `src/modelling_s2.py` | Stage 2 (single quantile/RMSE, or gated pair) |
| `src/prediction.py` | Val/test forecasts |
| `src/evaluation.py` | Protocol metrics → `results/metrics.json` + plots |
| `src/neso_demand.py` | NESO load + `merge_asof` + leakage report (no-op unless preset ≠ none) |
| `src/residual_calibrator.py` | e08 residual model (no-op unless flag on) |
| `src/gated_stage2.py` | e10 blend (no-op unless flag on) |

Optional modules stay in every experiment folder so the `src/` file set is identical (Q8). `main_<id>.py` does not call unused modules.

`data_splitting_s1.py` / `data_splitting_s2.py` are extra relative to the user bullet list; they already exist in production and must stay, or splitting would be inlined.

### 2.3 Config switches (`config_<id>.py`)

```
EXPERIMENT_ID, PARENT, SEED=42
SMOKE_TEST=False, SMOKE_MAX_TIMESTAMPS=2016   # ~2 weeks; off by default
EXCLUDE_YEARS=(), EXCLUDE_TRAIN=(), EXCLUDE_TEST=(1,3,4,5,6)
APPLY_STAGE1_CAP=True, RATIO_MAX=1.25
STAGE1_BACKEND = "catboost" | "lightgbm"
STAGE1_PARAMS = {...}, STAGE1_MONOTONE = {"ws_capped": 1} | None
STAGE1_SAMPLE_WEIGHT = False
USE_STAGE1_CALIBRATOR = False
STAGE2_BACKEND = "catboost" | "lightgbm"
STAGE2_PARAMS = {...}, STAGE2_EXTRA_FEATURES = []
USE_OUTAGE_CLF = False, OUTAGE_MODE = "binary" | "derate_extra" | "multiclass"
CLASSIFIER_OOF = True          # False = legacy in-sample (template check a)
PIN_THREADS = True             # False = unset thread_count / n_jobs (template check a)
THREAD_COUNT = 8
N_JOBS = 8
OUTAGE_THRESHOLD_GRID = [0.1, …, 0.8]
NESO_PRESET = "none" | "small" | "full"
GATED_CORRECTION = False
```

LightGBM vs CatBoost live behind `STAGE1_BACKEND` / stage-2 backend in **one** `modelling_s1.py` / `modelling_s2.py`, so e01 does not restyle those files.

### 2.4 Template validation (Phase 1, not part of the ladder)

1. Smoke: `SMOKE_TEST=True`. Window ≈ 2 weeks of timestamps **and** must contain stopped and derated rows. Confirm writes stay inside the experiment folder and the read guard passes.
2. **Legacy full run** (`CLASSIFIER_OOF=False`, `PIN_THREADS=False`, classifier on, NESO off, expanded split, from scratch). Must match:

| Metric | Recorded | Tolerance |
| --- | ---: | --- |
| Test delivered MAE | 34.6821 | 0.01 kW |
| Val delivered MAE | 37.6413 | 0.01 kW |

Also report skill, stage 1 MAE/bias, stopped-only, derated-only. Stop if delivered MAE Δ > 0.01 kW cannot be explained.

3. **Ladder-reference full run** (`CLASSIFIER_OOF=True`, `PIN_THREADS=True`, `thread_count=8`). Recorded 2026-12-09 (`results/template_ladder_reference/`, `results/ladder_reference.json`):

| Metric | Ladder reference | Legacy (a) |
| --- | ---: | ---: |
| Test delivered MAE | 34.6648 | 34.6821 |
| Val delivered MAE | 37.5285 | 37.6413 |
| Test skill vs persistence | 0.6477 | 0.6475 |
| Val skill vs persistence | 0.6019 | 0.6007 |
| Test stage 1 MAE / bias | 42.321 / +5.56 | 42.321 / +5.56 |
| Val stage 1 MAE / bias | 43.177 / −13.16 | 43.177 / −13.16 |
| Test stopped-only MAE | 62.45 | 50.91 |
| Test derated-only MAE | 597.91 | 585.42 |
| Classifier val F1 threshold | 0.80 | (in-sample) |

OOF + pinned threads improved delivered MAE slightly vs legacy (val −0.113 kW, test −0.017 kW). Stage 1 numbers match because OOF/threads only change the classifier path into stage 2.

### 2.5 Tools

| Tool | Behaviour |
| --- | --- |
| `tools/new_experiment.py` | Copy `_template` → `experiments/<id>/`, rename `config_template.py` / `main_template.py`, apply a declared patch (config values; rarely a file from `experiments/_patches/<id>/`). |
| `tools/check_experiment_consistency.py` | Diff every script against `_template`. Print changed lines and changed functions. Fail if a file differs outside that experiment README’s **Allowed differences** list. `config_<id>.py` is always allowed to differ. |
| `tools/compare_to_parent.py` | Reads parent + child `results/` only. Paired **weekly-block** bootstrap, 1000 resamples, seed 42, of delivered-MAE difference on val and test. Writes `bootstrap.json` and `decision.json`. Never trains. |

Bootstrap block: ISO year-week of `timestamp` (UTC). Pair weeks present in both parent and child. Metric = mean(MAE_child − MAE_parent); 95% interval = 2.5th and 97.5th percentiles of the 1000 block replicates.

### 2.6 Allowed differences (consistency checker)

`config_<id>.py` is allowed for every experiment. Additional allowed diffs:

| Id | Allowed extra diffs |
| --- | --- |
| e01 | `config_e01.py` only (LightGBM, presets A–D, monotone on). |
| e01b | `config_e01b.py`: winning e01 preset, monotone off |
| e02 | `config_e02.py`: CatBoost RMSE depth 6, `STAGE1_MONOTONE=None`, no classifier |
| e03 | `config_e03.py`: `STAGE1_MONOTONE={"ws_capped": 1}` |
| e04 | `config_e04.py`: stage 1 Quantile |
| e05 | `config_e05.py`: stage 1 RMSE depth 5, stage 2 Quantile depth 6 |
| e06 | `config_e06.py`: copy of parent; `PARENT=e05` |
| e07 | `config_e07.py`: `USE_OUTAGE_CLF=True`, extra feature `p_stopped_or_derated_next` |
| e08 | `config_e08.py`: `USE_STAGE1_CALIBRATOR=True` |
| e09 | `config_e09.py`: NESO preset CLI |
| e10 | `config_e10.py`: `GATED_CORRECTION=True` |
| e11 | `config_e11.py`: `STAGE1_SAMPLE_WEIGHT=True` |
| e12 | `config_e12.py`: `OUTAGE_MODE=derate_extra` |
| e13 | `config_e13.py`: `OUTAGE_MODE=multiclass` |
| a1–a3 | `config_a*.py`: split excludes only; model flags copy the final parent |

If a patch has to touch a `.py` file, that file and function are added to the README **before** the consistency check is shown.

### 2.7 Train-from-scratch guards

- Start: move existing `models/` and `results/` (except `_previous/`) to `results/_previous/<timestamp>/`.
- Fail if training reads a `.joblib`, `.cbm`, or OOF/prediction parquet whose mtime predates process start, or any path outside `data/raw/` + this experiment’s `results/prepared/`.
- `results/train_config.json`: params, `random_seed=42`, `thread_count` / `n_jobs`, CPU model and core count, library versions, git commit, training row counts.
- MLflow: local file store, params, metrics, `train_config.json`, result files, library versions, git hash.
- `compare_to_parent.py` is the only reader of another experiment’s `results/`.

### 2.8 `.gitignore`

Track: experiment `src/`, READMEs, `metrics.json`, `decision.json`, `bootstrap.json`, `train_config.json`, `files_read.txt`, small plots, `run_summary.md`.

Ignore: `models/`, `mlflow_artifacts/`, `logs/`, `*.parquet`, `results/prepared/`, `results/_previous/`, prediction parquet files.

---

## 3. Open questions — answered

See the Decisions table at the top. No remaining blockers.

---

## 4. Proposed `README_EXPERIMENTS.md` shape

Replace the current summary table with the **expanded-split ladder**. Keep E01–E15 original-split numbers in an appendix titled **Appendix A — original split (turbine 4 and 2016–2017 excluded)**. Never mix the two.

New summary columns:

| Id | Experiment | Status | Parent | Split | Val MAE (kW) | Test MAE (kW) |
| --- | --- | --- | --- | --- | ---: | ---: |

Status values: `ACCEPTED`, `REJECTED`, `REJECTED_COLLAPSED`, `INCONSISTENT`, `NO_MEANINGFUL_DIFFERENCE`, `BASELINE`, `ANALYSIS`. Cells that do not yet have a saved `metrics.json` stay empty or `not recorded` — never invented.

Each experiment section (order, description, acceptance, results, bootstrap, pros/cons, files) is filled **after that run** in Phase 2. Appendix A is the current E01–E15 text, labelled as original-split reference only.

`README_EXPERIMENTS.md` limitations must include: validation is used for early stopping, threshold selection and the gated blend grid, so validation MAE is slightly optimistic.

`eda_results.md` tracking table (filled per run): Experiment, Solution architecture, Metrics, Pros, Cons, Status.

`EXPERIMENT_LOG.md`: one dated line per run (command, seed, parent, decision, one-sentence takeaway).

Repo-level `results/experiments_expanded.csv`: one row per run with every protocol metric, commit hash, library versions, timestamp.

---

## 5. Phase 2 deletion list and `production/`

Nothing in this list is deleted in Phase 0 or Phase 1. Deletion happens in Phase 3 after `production/` matches the final parent within 0.01 kW **and** you approve removing top-level `src/`.

### 5.1 Proposed `production/`

Copy of the final parent experiment directory. Rename `config_<id>.py` → `config_production.py`, `main_<id>.py` → `main_production.py`. Same structure, from-scratch rerun. If that config differs from today’s top-level `src/` (expanded + binary classifier, no NESO), list the diffs and wait before deleting `src/`.

### 5.2 Old trained models (top-level `models/`, 16.0 MB)

| Path | Size | Reason |
| --- | ---: | --- |
| `models/stage1_model.joblib` | 2.9 MB | superseded by `production/models/` |
| `models/stage1_model.cbm` | ~0.9 MB | same |
| `models/stage2_model.joblib` | 5.0 MB | same |
| `models/stage2_model.cbm` | 2.2 MB | same |
| `models/outage_clf.joblib` | 3.9 MB | same |
| `models/outage_clf.cbm` | 1.1 MB | same |
| `models/inference_config.json` | small | replaced by production config |

Keep on disk until Phase 3 approval. Already gitignored except `inference_config.json`.

### 5.3 Old OOF / prepared tables (`data/prep/`, 2.14 GB)

| Path | Size | Reason |
| --- | ---: | --- |
| `data/prep/features_stage2.parquet` | 849 MB | OOF/features live under each experiment `results/prepared/` |
| `data/prep/features.parquet` | 427 MB | same |
| `data/prep/stage2_train.parquet` | 337 MB | same |
| `data/prep/stage1_train.parquet` | 217 MB | same |
| `data/prep/scada_merged.parquet` | 128 MB | regenerated per experiment from `data/raw/` |
| `data/prep/stage2_val.parquet` | 53 MB | same |
| `data/prep/stage1_val.parquet` | 32 MB | same |
| `data/prep/power_available.parquet` | 30 MB | old OOF |
| `data/prep/power_available_raw.parquet` | 30 MB | old OOF |
| `data/prep/flag_table.parquet` | 19 MB | regenerated |
| `data/prep/stage2_test.parquet` | 9 MB | same |
| `data/prep/stage1_test.parquet` | 5 MB | same |
| remaining `data/prep/*.json` | small | reports |

`data/raw/` (Zenodo + NESO) is **not** deleted.

### 5.4 Old top-level results / tracking

| Path | Size | Reason |
| --- | ---: | --- |
| `results/forecast_val.parquet` | 12.5 MB | experiment-local |
| `results/stage1_val_predictions.parquet` | 4.4 MB | same |
| `results/forecast_test.parquet` | 2.3 MB | same |
| `results/evaluation.json` | small | superseded by ladder `metrics.json`; archive first |
| `mlflow.db` | 3.9 MB | per-experiment stores |
| `mlflow_artifacts/` | 2.2 MB | same |
| `logs/` | small | per-experiment logs |

Keep `results/evaluation.json` in `results/_archive_pre_rerun/` until you confirm.

### 5.5 Top-level `src/` after `production/` exists (~0.5 MB source)

**Keep until Phase 3 approval**, then delete in favour of `production/src/`:

`main.py`, `config.py`, `inference_config.py`, `logging_setup.py`, `mlflow_tracking.py`, `data_preprocessing.py`, `features_engineering_stage1.py`, `features_engineering_stage2.py`, `data_splitting_stage1.py`, `data_splitting_stage2.py`, `modelling_stage1.py`, `modelling_stage2.py`, `outage_classifier.py`, `prediction.py`, `evaluating.py`, `wind_bins.py`, `__init__.py`

**Leftover experiment runners still under `src/`** (present on disk; already copied into `experiments/E0*`): `add_neso_demand.py`, `calibrate_stage1.py`, `derate_classifier.py`, `gated_stage2.py`, `multiclass_outage_classifier.py`, `run_cap_ratio_experiments.py`, `run_derate_classifier.py`, `run_expanded_split_multiclass.py`, `run_four_step_improvements.py`, `run_gated_correction.py`, `run_multiclass_outage_classifier.py`, `run_stage1_sample_weighting.py`. Proposed: delete in Phase 3 with the rest of `src/`, after confirming `experiments/_archive/` holds the originals.

Current `experiments/E01_two_stage_lightgbm/` … `E15_*` are copied to `experiments/_archive/<old_id>/original/` in Phase 1 **before** any archive file is edited. After the new `e01/`…`e13/` exist and you approve, the old `E0*` folders can be removed (they will be duplicates of `_archive`).

Every Phase 3 deletion is appended to `CLEANUP_LOG.md` (path, size, reason).

---

## Phase 1–3 sequence

1. Branch `rerun/expanded-ladder`. Copy `experiments/E0*` into `experiments/_archive/<old_id>/original/`. Build `_template`, tools, gitignore. Smoke (stopped+derated window) → legacy full match 34.6821 / 37.6413 → new-defaults full run as ladder reference. Generate e01, e01b, e02–e13, a1–a3. Show consistency diffs before the first ladder run.
2. Run loop e01 → e01b → e02 … e13 → a1–a3, one at a time, from scratch. e02–e05 always continue. From e06, parent switching applies. Stop on `NO_MEANINGFUL_DIFFERENCE` (e06+) or any guard failure.
3. Final ladder table, `production/` from-scratch copy, wait for approval, then delete the §5 list.
