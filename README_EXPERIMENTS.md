# Experiment log — Kelmarsh two-stage forecast

The original-split E01–E15 results and the v1 expanded ladder (`e01`…`e13`, `a1`–`a3`) are in `archive/`. That tree is read-only. The v2 ladder is `experiments/exp_01` … `experiments/exp_06`. Its cells below stay “not recorded” until those runs finish. Production code is still in top-level `src/` until Phase 3.

## v2 ladder (not recorded)

| Id | Change | Status | Val MAE (kW) | Test MAE (kW) |
| --- | --- | --- | ---: | ---: |
| exp_01 | LightGBM baseline, monotone, ratio 1.00 | not recorded | not recorded | not recorded |
| exp_02 | Ratio ceiling 1.25 | not recorded | not recorded | not recorded |
| exp_03 | Remove monotone | not recorded | not recorded | not recorded |
| exp_04 | CatBoost RMSE / RMSE | not recorded | not recorded | not recorded |
| exp_05 | Stage 1 monotone | not recorded | not recorded | not recorded |
| exp_06 | Stage 1 Quantile loss | not recorded | not recorded | not recorded |

**Expanded-split references (template production config, 2026-12-09).**

| | Test MAE | Val MAE | Skill (test / val) | Stage 1 MAE / bias (test) | Classifier |
| --- | ---: | ---: | --- | --- | --- |
| **Legacy in-sample** (check a) | **34.6821** | **37.6413** | 0.6475 / 0.6007 | 42.321 / +5.5634 | in-sample |
| **Ladder reference** (check b) | **34.6648** | **37.5285** | 0.6477 / 0.6019 | 42.321 / +5.5634 | OOF, 5 folds |

Files: `results/legacy_reference.json`, `results/ladder_reference.json`. The **final pipeline uses OOF classifier probabilities**. 34.6821 / 37.6413 are the legacy in-sample match to cleaned production, not the ladder target.

Original-split E01–E15 numbers below are appendix material. Do not mix them with the expanded ladder.

**Acceptance criteria (expanded ladder).** Select on validation delivered MAE. The reported status is an improvement of at least **0.15 kW**. NESO presets: the richer set must beat the simpler one by more than 0.15 kW. Gated correction: same 0.15 kW rule (no 0.3 kW clause). Test (turbine 2, 2024) is for reporting only. If validation improves but test worsens materially, the status is `INCONSISTENT`. Validation MAE is **not comparable** between the original split (turbine 4 and 2016–2017 excluded) and the expanded split (all turbines, 2016–2022 / 2023).

**Parent decision (from 2026-12-13).** After every finished experiment, compute `RULE_STATUS` with that 0.15 kW rule (`ACCEPTED`, `NO_MEANINGFUL_DIFFERENCE`, `REJECTED`, `INCONSISTENT`, or a collapse flag) and stop. The parent of the next step changes only when the user says so. The 0.15 kW rule is the reported status. It is not an automatic gate, and the agent does not promote a parent or continue the ladder on its own.

## Appendix: original-split E01–E15

These numbers are historical. The files are in `archive/original_split_E01_E15/`. Do not use them as the parent of exp_01–exp_06.

| Id | Experiment | Status | Split | Val MAE (kW) | Test MAE (kW) |
| --- | --- | --- | --- | ---: | ---: |
| E01 | Two-stage LightGBM / LightGBM (variant D) | superseded | original | 35.35 | 36.64 |
| E02/E03 | Two-stage CatBoost RMSE, monotone `ws_capped` | superseded | original | 35.25 | 35.80 |
| E04 | Stage 1 CatBoost quantile, monotone; stage 2 CatBoost | rejected | original | stage 1 MAE 465.25 (collapsed) | stage 1 MAE 529.02; delivered 35.30 in the same JSON (likely mixed with E06) |
| E05 | Stage 1 RMSE monotone; stage 2 quantile | superseded | original | 34.47 | 35.30 |
| E06 | Two-stage basic (baseline, original split) | baseline, superseded | original | 34.47 | 35.30 |
| E07 | Combined stop/derate classifier | accepted | original | 34.47 → 34.21 | 35.30 → 34.85 |
| E08 | Stage 1 residual calibration | rejected | original | 34.47 → 34.77 | 35.30 → 35.48 |
| E09 | NESO none / small / full | rejected | original | 34.21 / 34.39 / 34.35 | 34.85 / 35.08 / 35.03 |
| E10 | Gated stop/derate correction | rejected | original | 34.21 → 34.74 | 34.85 → 35.22 |
| E11 | Stage 1 sample weighting 6–10 m/s ×2 | rejected | original | 34.21 → 34.30 | 34.85 → 34.82 |
| E12 | Derate-specific classifier | rejected | original | 34.21 → 34.17 | 34.85 → 34.82 |
| E13 | Multiclass outage classifier | rejected | original | 34.21 → 34.29 | 34.85 → 35.02 |
| E14 | Expanded training window | accepted (final) | expanded | 37.64 | 34.85 → 34.68 |
| E15 | Multiclass on expanded split | rejected | expanded | 37.64 → 37.03 | 34.68 → 34.84 |

## Final production configuration

E14 expanded split plus the E07 binary stop/derate classifier. No separate E16 folder.

- Train: all turbines, 2016–2022. Validate: all turbines, 2023. Test: turbine 2, 2024. Seed 42.
- Stage 1: CatBoost RMSE, depth 5, monotone increasing on `ws_capped`, unweighted, no residual calibrator. OOF stage 1 predictions are regenerated before stage 2 targets are built.
- Stage 1 target: available power. Stage 2 target: correction ratio clipped to [0, 1.25].
- Origin-time binary CatBoost classifier producing `p_stopped_or_derated_next`.
- Stage 2: CatBoost Quantile α=0.5, depth 6, with `p_stopped_or_derated_next`.
- No NESO features, no gated correction, no `p_derated_next`, no multiclass probabilities.
- Final delivered power clipped to [0, 2150] kW.

Those 34.6821 / 37.6413 figures are the **legacy in-sample** production match (classifier probabilities trained on the full train set, threads unset). The expanded ladder and the intended final pipeline use **OOF** classifier probabilities: test **34.6648**, val **37.5285** (`results/ladder_reference.json`).

Verified 2026-12-09 on `cleanup/final-solution` after dropping the NESO join and wiring the classifier into `src.main` (stage 1 reused; stage 2 rebuilt). Same in-sample numbers; delivered MAE Δ = 0.0021 kW. Template check (a) reproduced 34.6821 / 37.6413 exactly.

## Known limitations

- Results are from one test turbine and one year (turbine 2, 2024).
- The derated tail remains about **585 kW** MAE on test.
- Validation MAE is not comparable across the original and expanded splits (expanded validation includes turbine 4 and is a different year-mix of rows).

---

## E01 — Two-stage LightGBM / LightGBM

**Description.** First working two-stage stack: LightGBM stage 1 on normal rows (available power) and LightGBM stage 2 on the availability correction. The rated-power / ratio grid A–D chose variant D (`RATED_KW=2050`, `TECH_MAX_KW=2150`, `RATIO_MAX=1.25`, `ws_capped` with monotone +1). Compared with A/B (ratio cap 1.00). Original split.

**Acceptance criteria.** Validation delivered MAE; ratio 1.25 vs 1.00.

**Results (original split).** Val D 35.35 kW, test D 36.64 kW, skill 0.628. A/B test 37.29 kW. Source: `output/rated_power_and_ratio_fix.md` (now under `experiments/E01_two_stage_lightgbm/`).

**Pros.** Simple, fast, high-wind stage 1 bias near zero (−1.93 kW above 11 m/s). **Cons.** Test MAE 36.64 kW; superseded by CatBoost.

**Status.** superseded — replaced by CatBoost (E02/E03).

**Files.** `experiments/E01_two_stage_lightgbm/run_cap_ratio_experiments.py` ← `src/run_cap_ratio_experiments.py`; `rated_power_and_ratio_fix.md` ← `output/rated_power_and_ratio_fix.md`; `cap_ratio_comparison.json`; `availability_correction_before_after.png`; `A/`–`D/` evaluation JSON and plots ← `output/{A,B,C,D}/`. LightGBM modelling source is **not** on `pre-cleanup`; last LightGBM commit is `c89ee3d`.

## E02 / E03 — Two-stage CatBoost RMSE, monotone `ws_capped`

**Description.** LightGBM replaced by CatBoost RMSE on both stages, depth 6. Stage 1 already had monotone `{ws_capped: 1}` in this first CatBoost run, so E02 and E03 are the same artefact. Compared with E01 LightGBM D.

**Acceptance criteria.** Validation delivered MAE vs LightGBM D.

**Results (original split).** Val 35.25 kW, test 35.80 kW, skill 0.636, stage 1 MAE 42.64, stage 1 bias +6.10. Source: `output/catboost_variant_d.md`.

**Pros.** Better overall MAE than LightGBM. **Cons.** High-wind stage 1 bias −29.4 kW; both stages still RMSE.

**Status.** superseded — RMSE stage 2 replaced by quantile (E05/E06). E02 and E03 share this folder because no separate no-monotone CatBoost run exists.

**Files.** `experiments/E02_E03_catboost_rmse_monotone/catboost_variant_d.md` ← `output/catboost_variant_d.md`; `catboost_D/` ← `output/catboost_D/`. No leftover CatBoost training script; production `src/modelling_*.py` is the descendant.

## E04 — Stage 1 CatBoost quantile, monotone; stage 2 CatBoost

**Description.** Stage 1 switched to Quantile:α=0.5 (still monotone on `ws_capped`). Compared with RMSE stage 1. The power curve collapsed (held-out max abort is < 1000 kW; write-up cites ~410 kW).

**Acceptance criteria.** Stage 1 must remain a power curve (not collapsed).

**Results (original split).** `output/pipeline/evaluation.json`: val stage 1 MAE 465.25 kW, test stage 1 MAE 529.02 kW. Delivered MAE in that JSON is 35.30 kW (same as E06) — treat delivered figures as mixed/stale. Collapse is recorded in `output/rmse_stage1_quantile_stage2.md`.

**Pros.** None. **Cons.** Stage 1 is not a power curve.

**Status.** rejected — stage 1 collapsed.

**Files.** `experiments/E04_catboost_quantile_stage1/pipeline/` ← `output/pipeline/`. No dedicated write-up.

## E05 — Stage 1 CatBoost RMSE monotone; stage 2 CatBoost quantile

**Description.** After the collapse, stage 1 was restored to RMSE depth 5 with monotone `ws_capped`, OOF rebuilt, then stage 2 trained with Quantile:α=0.5 depth 6. Compared with the previous RMSE–RMSE stack (test MAE 36.10 kW, with 18 NESO columns). Original split.

**Acceptance criteria.** Validation delivered MAE.

**Results (original split).** Val 34.47 kW, test 35.30 kW, skill 0.641, bias +2.87 kW, stopped/derated 154.86 kW. Source: `output/rmse_stage1_quantile_stage2.md`.

**Pros.** Quantile stage 2 improved delivered MAE vs RMSE stage 2. **Cons.** Still used 18 NESO columns; original split.

**Status.** superseded — frozen as E06 baseline, then improved by E07.

**Files.** `experiments/E05_rmse_s1_quantile_s2/rmse_stage1_quantile_stage2.md` ← `output/rmse_stage1_quantile_stage2.md`; `rmse_s1_quantile_s2/` ← `output/rmse_s1_quantile_s2/`.

## E06 — Two-stage basic (baseline, original split)

**Description.** Frozen snapshot of the E05 configuration used as the comparison baseline for E07–E13. Stage 1 CatBoost RMSE depth 5, monotone `ws_capped`; stage 2 CatBoost quantile depth 6. Original split.

**Acceptance criteria.** N/A (baseline).

**Results (original split).** Test MAE 35.30 kW, skill 0.641, bias +2.87 kW, stopped/derated MAE 154.86 kW, validation MAE 34.47 kW. Source: `output/four_step_improvement.md` and `output/baseline_rmse_s1_quantile_s2/`.

**Pros.** Reproducible baseline for later parts. **Cons.** No outage probability; NESO full still on in this snapshot.

**Status.** baseline, superseded — production moved to E07 then E14.

**Files.** `experiments/E06_two_stage_basic_original_split/baseline_rmse_s1_quantile_s2/` ← `output/baseline_rmse_s1_quantile_s2/` (JSON/PNG; model binaries deleted).

## E07 — Combined stop/derate classifier

**Description.** Origin-time CatBoost Logloss classifier on `is_stopped_or_derated_next`; probability `p_stopped_or_derated_next` added to stage 2. Compared with E06. **Code stays in `src/outage_classifier.py`.**

**Acceptance criteria.** Validation delivered MAE must improve by ≥ 0.15 kW.

**Results (original split).** Test MAE 35.30 → 34.85 kW, skill 0.641 → 0.646, stopped/derated MAE 154.86 → 120.42 kW, validation MAE 34.47 → 34.21 kW. Classifier: PR-AUC 0.899, Brier 0.025, threshold 0.80, F1 0.744, precision 0.646, recall 0.877, stopped recall 0.891, derated recall 0.474. Source: `output/four_step_improvement.md` Part 2. (Part 2 table with NESO full: test 35.03, stopped 109.26; production NESO none is 34.85 / 120.42.)

**Pros.** Cheap, origin-time feature; cuts combined stopped/derated MAE. **Cons.** Derated recall 0.474; derated-only MAE stays huge.

**Status.** accepted — kept in the final solution.

**Files (write-ups only).** `experiments/E07_stop_derate_classifier/four_step_improvement.md` ← `output/four_step_improvement.md`; `four_step_state.json`; `part2_outage_prob/` ← `output/part2_outage_prob/`; `production_none/` ← `output/production_none/`. Live code: `src/outage_classifier.py`.

## E08 — Stage 1 residual calibration

**Description.** Depth-4 RMSE CatBoost on OOF residuals (`power_actual − power_available`), added back to stage 1. Compared with uncalibrated E06/E07 stage 1.

**Acceptance criteria.** 6–8 and 8–10 m/s bias must move toward 0; delivered MAE must not worsen.

**Results (original split).** Test MAE 35.30 → 35.48 kW; stage 1 bias 6–8 m/s +27.85 → +38.59, 8–10 m/s +32.34 → +47.69, above 11 m/s −17.73 → −0.53 (four-step table; residual JSON bias sign may differ). Source: `output/four_step_improvement.md` Part 1.

**Pros.** Zeroed training OOF bias. **Cons.** Over-corrected later years; moderate-wind bias got worse.

**Status.** rejected — bias transfer failed.

**Files.** `experiments/E08_stage1_residual_calibration/calibrate_stage1.py` ← `src/calibrate_stage1.py`; `run_four_step_improvements.py` ← `src/run_four_step_improvements.py`; `part1_s1_residual/`; `part1_rejected_restored_baseline/`. Rerun at `pre-cleanup`.

## E09 — NESO system-demand features

**Description.** Three presets (none / small / full) joined at forecast origin via `merge_asof` backward, 2 h tolerance. Compared with each other after E07. Richer must beat simpler by > 0.15 kW.

**Acceptance criteria.** Validation MAE; richer set must beat simpler by > 0.15 kW.

**Results (original split).** Validation MAE 34.21 / 34.39 / 34.35 kW; test MAE 34.85 / 35.08 / 35.03 kW. Source: `output/four_step_improvement.md` Part 4.

**Pros.** Domain-plausible system context. **Cons.** None and small both beat full on validation; none is best.

**Status.** rejected — none won; NESO join removed from production features.

**Files.** `experiments/E09_neso_demand_features/add_neso_demand.py` ← `src/add_neso_demand.py`; `neso_demand_merge_report.md` ← `output/neso_demand_merge_report.md`; `part4_neso_{none,small,full}/`. Raw NESO CSVs stay in `data/raw/`. Rerun at `pre-cleanup`.

## E10 — Gated stop/derate correction

**Description.** Blend a normal Quantile stage 2 with an abnormal RMSE stage 2 using `p_stopped_or_derated_next`. Compared with single quantile stage 2 (E07, NESO none).

**Acceptance criteria.** Validation delivered MAE; must not worsen by more than 0.3 kW.

**Results (original split).** Validation MAE 34.21 → 34.74 kW, test MAE 34.85 → 35.22 kW, stopped-only 65.14 → 21.51 kW, derated-only 596.64 → 560.47 kW, normal-production 34.15 → 34.87 kW. Source: `output/gated_stop_derate_correction.md`.

**Pros.** Stopped-row MAE improved. **Cons.** Delivered MAE worsened; derated rows stayed ~560 kW.

**Status.** rejected — overall MAE worse.

**Files.** `experiments/E10_gated_stop_derate_correction/gated_stage2.py` ← `src/gated_stage2.py`; `run_gated_correction.py` ← `src/run_gated_correction.py`; `gated_stop_derate_correction.md`; `gated_correction/`. Rerun at `pre-cleanup`.

## E11 — Stage 1 sample weighting (2.0 for 6–10 m/s)

**Description.** Train-only sample weight 2.0 when origin `wind_speed` is in [6, 10). Compared with unweighted E07 production (NESO none).

**Acceptance criteria.** Validation delivered MAE ≥ 0.15 kW better; 6–10 m/s bias toward 0.

**Results (original split).** Validation MAE 34.21 → 34.30 kW, test MAE 34.85 → 34.82 kW, stage 1 bias 6–8 m/s +27.85 → +28.11, 8–10 m/s +32.34 → +32.50. Source: `output/stage1_sample_weighting.md`.

**Pros.** None material. **Cons.** Bias did not improve; validation slightly worse.

**Status.** rejected — no validation gain.

**Files.** `experiments/E11_stage1_sample_weighting/run_stage1_sample_weighting.py` ← `src/run_stage1_sample_weighting.py`; `stage1_sample_weighting.md`; `stage1_sample_weighting/`. Rerun at `pre-cleanup`.

## E12 — Derate-specific classifier

**Description.** Extra binary classifier for `p_derated_next` beside `p_stopped_or_derated_next`. Compared with E07.

**Acceptance criteria.** Validation delivered MAE ≥ 0.15 kW better.

**Results (original split).** 717 positives in 1,297,713 training rows; validation PR-AUC 0.064; validation MAE 34.21 → 34.17 kW (needed 0.15); test MAE 34.85 → 34.82 kW; derated-only test 596.64 → 573.57 kW, validation 458.34 → 461.77 kW; stopped-only test 65.14 → 68.03 kW. Source: `output/derate_classifier.md`.

**Pros.** Slight derated-test MAE drop. **Cons.** Too rare; PR-AUC 0.064; validation gain 0.04 kW.

**Status.** rejected — below the 0.15 kW bar.

**Files.** `experiments/E12_derate_classifier/derate_classifier.py` ← `src/derate_classifier.py`; `run_derate_classifier.py`; `derate_classifier.md`; `output_derate_classifier.md`; `derate_classifier/`. Rerun at `pre-cleanup`.

## E13 — Multiclass outage classifier (original split)

**Description.** Replaced `p_stopped_or_derated_next` with `p_normal_next`, `p_stopped_next`, `p_derated_next` from one MultiClass CatBoost. Compared with E07.

**Acceptance criteria.** Validation delivered MAE ≥ 0.15 kW better; test must not worsen materially.

**Results (original split).** Validation MAE 34.21 → 34.29 kW, test MAE 34.85 → 35.02 kW, stopped-only 65.14 → 90.77 kW, derated-only 596.64 → 631.03 kW. Source: `output/multiclass_outage_classifier.md`.

**Pros.** Higher derated recall. **Cons.** Low derated precision; delivered MAE worse on val and test.

**Status.** rejected — both splits worse.

**Files.** `experiments/E13_multiclass_original_split/multiclass_outage_classifier.py` ← `src/multiclass_outage_classifier.py`; `run_multiclass_outage_classifier.py`; `multiclass_outage_classifier.md`; `multiclass_outage_classifier/`. Rerun at `pre-cleanup`.

## E14 — Expanded training window

**Description.** Train all turbines 2016–2022, validate all turbines 2023, test turbine 2 2024. Compared with restricted-split E07 production (test 34.85 kW). Classifier remains the E07 binary model, retrained on the new split.

**Acceptance criteria.** Test is reporting; validation MAE is a new baseline (not comparable to 34.21).

**Results.** Test MAE 34.85 → 34.68 kW, skill 0.646 → 0.647, stage 1 MAE 44.07 → 42.32 kW, stage 1 bias +16.86 → +5.56 kW, stopped-only 65.14 → 50.91 kW, derated-only 596.64 → 585.42 kW, validation MAE 37.64 kW. Source: `output/expanded_split_multiclass.md` and `results/evaluation.json`.

**Pros.** More training data; lower test MAE and stage 1 bias. **Cons.** Validation set changed; derated tail still ~585 kW.

**Status.** accepted — final production solution.

**Files.** `experiments/E14_expanded_training_window/expanded_split_multiclass.md` ← `output/expanded_split_multiclass.md`; `output_multiclass_outage_classifier.md`; `expanded_binary_baseline/` ← `output/expanded_binary_baseline/`; `expanded_split_multiclass/` JSON snapshots. Split defaults live in `src/data_preprocessing.py`.

## E15 — Multiclass outage classifier on the expanded split

**Description.** E13 rerun on the E14 split. Compared with expanded binary (E14).

**Acceptance criteria.** Validation ≥ 0.15 kW better **and** test must not worsen.

**Results (expanded split).** Validation MAE 37.64 → 37.03 kW, test MAE 34.68 → 34.84 kW, stopped-only 50.91 → 80.92 kW, derated-only 585.42 → 634.09 kW. Source: `output/expanded_split_multiclass.md`.

**Pros.** Validation improved 0.61 kW. **Cons.** Test worsened; stopped/derated MAE worse.

**Status.** rejected — validation and test disagree.

**Files.** `experiments/E15_multiclass_expanded_split/run_expanded_split_multiclass.py` ← `src/run_expanded_split_multiclass.py`; `expanded_multiclass/`; `multiclass/` reports. Classifier module archived with E13. Rerun at `pre-cleanup`.
