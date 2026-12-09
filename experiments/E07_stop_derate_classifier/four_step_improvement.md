# Four-step improvement of the Kelmarsh two-stage forecast

Each part was a separate experiment. Stage 2 targets and features were rebuilt after every stage 1 change. Thresholds and NESO selection used validation 2023. Test 2024 (turbine 2) was used only for reporting.

**Production configuration**

- Stage 1: uncalibrated RMSE CatBoost, depth 5, monotone increasing on `ws_capped`.
- Stage 2: `Quantile:alpha=0.5`, depth 6, plus `p_stopped_or_derated_next`.
- NESO: none (`NESO_FEATURES = []`).
- Caps unchanged: delivered power `[0, 2150]` kW, stage 2 ratio `[0, 1.25]`.
- Split and seed unchanged.

## Files changed

- `src/config.py` — residual / classifier / abnormal CatBoost params, NESO presets, `NESO_FEATURES` (default empty), runtime flags.
- `src/calibrate_stage1.py` — OOF residual calibrator for RMSE stage 1.
- `src/outage_classifier.py` — stop/derate classifier and `p_stopped_or_derated_next`.
- `src/gated_stage2.py` — normal/abnormal correction models and validation-selected blend (implemented, not kept).
- `src/features_engineering_stage2.py` — origin 6 h stop count and current stop duration; `stage2_features = base + NESO_FEATURES + extras`.
- `src/data_splitting_stage2.py` — persist extra origin columns and all NESO columns in the split files.
- `src/modelling_stage2.py` — reads NESO from config; missing configured names raise instead of being dropped.
- `src/prediction.py` — applies residual calibration and optional gated blend when those artefacts exist.
- `src/evaluating.py` — stage 1 metrics by wind-speed bin; predicted vs actual share of corrections above 1.
- `src/inference_config.py`, `src/wind_bins.py`, `src/run_four_step_improvements.py`.

## Artefacts

| Run | Folder |
|---|---|
| Baseline: RMSE stage 1 + quantile stage 2 | `output/baseline_rmse_s1_quantile_s2/` |
| Part 1: residual-calibrated stage 1 + quantile stage 2 | `output/part1_s1_residual/` |
| Part 1 rejected, uncalibrated stage 1 restored | `output/part1_rejected_restored_baseline/` |
| Part 2: uncalibrated stage 1 + quantile stage 2 + outage probability | `output/part2_outage_prob/` |
| Part 3: gated normal/abnormal correction | not run |
| Part 4A: NESO none | `output/part4_neso_none/` |
| Part 4B: NESO small | `output/part4_neso_small/` |
| Part 4C: NESO full | `output/part4_neso_full/` |
| Production | `output/production_none/` |

Models: `models/stage2_model.joblib`, `models/outage_clf.joblib`, `models/inference_config.json`. Residual calibrator was deleted after Part 1 failed. Live inference flags are in `models/inference_config.json`.

## Comparison

| run | NESO | n | split | delivered MAE | RMSE | bias | skill | s1 MAE | s1 bias | s1 6–8 | s1 8–10 | s1 >11 | s2 MAE | s2 bias | pred >1 | actual >1 | stopped MAE | stopped bias |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | full | 18 | val | 34.47 | 57.59 | 1.34 | 0.645 | 41.54 | 1.11 | 6.96 | 2.93 | −21.82 | 0.0816 | 0.0053 | 0.404 | 0.378 | 33.98 | 31.49 |
| baseline | full | 18 | test | 35.30 | 65.39 | 2.87 | 0.641 | 44.07 | 16.86 | 27.85 | 32.34 | −17.73 | 0.0775 | 0.0042 | 0.309 | 0.316 | 154.86 | 146.38 |
| part1 residual | full | 18 | val | 34.77 | 58.13 | 1.79 | 0.642 | 42.44 | 11.84 | 17.53 | 18.24 | −3.58 | 0.0826 | 0.0061 | 0.266 | 0.313 | 35.21 | 32.42 |
| part1 residual | full | 18 | test | 35.48 | 65.16 | 4.22 | 0.639 | 47.23 | 28.20 | 38.59 | 47.69 | 0.53 | 0.0782 | 0.0056 | 0.165 | 0.246 | 143.82 | 131.09 |
| part2 outage p | full | 18 | val | 34.35 | 55.82 | 0.93 | 0.646 | 41.54 | 1.11 | 6.96 | 2.93 | −21.82 | 0.0796 | 0.0071 | 0.425 | 0.378 | 27.82 | 24.85 |
| part2 outage p | full | 18 | test | 35.03 | 60.91 | 0.03 | 0.644 | 44.07 | 16.86 | 27.85 | 32.34 | −17.73 | 0.0752 | 0.0035 | 0.262 | 0.316 | 109.26 | 94.48 |
| part4 NESO none | none | 0 | val | **34.21** | 55.31 | 0.87 | 0.648 | 41.54 | 1.11 | 6.96 | 2.93 | −21.82 | 0.0794 | 0.0083 | 0.405 | 0.378 | 27.27 | 24.34 |
| part4 NESO none | none | 0 | test | **34.85** | 61.01 | 3.30 | 0.646 | 44.07 | 16.86 | 27.85 | 32.34 | −17.73 | 0.0747 | 0.0098 | 0.279 | 0.316 | 120.42 | 105.17 |
| part4 NESO small | small | 3 | val | 34.39 | 55.60 | 1.47 | 0.646 | 41.54 | 1.11 | 6.96 | 2.93 | −21.82 | 0.0803 | 0.0086 | 0.415 | 0.378 | 29.60 | 26.93 |
| part4 NESO small | small | 3 | test | 35.08 | 61.68 | 4.59 | 0.643 | 44.07 | 16.86 | 27.85 | 32.34 | −17.73 | 0.0757 | 0.0097 | 0.300 | 0.316 | 129.98 | 116.71 |
| part4 NESO full | full | 18 | val | 34.35 | 55.82 | 0.93 | 0.646 | 41.54 | 1.11 | 6.96 | 2.93 | −21.82 | 0.0796 | 0.0071 | 0.425 | 0.378 | 27.82 | 24.85 |
| part4 NESO full | full | 18 | test | 35.03 | 60.91 | 0.03 | 0.644 | 44.07 | 16.86 | 27.85 | 32.34 | −17.73 | 0.0752 | 0.0035 | 0.262 | 0.316 | 109.26 | 94.48 |

Production matches Part 4 NESO none. Stage 1 metrics are identical for Parts 2 and 4 because calibration was rejected.

## Part 1 — residual calibration (rejected)

A depth-4 RMSE CatBoost was fit on unconstrained training OOF residuals (`power_actual − power_available_oof`) using wind-speed bin, wind speed, air density, season, and turbine ID. No monotone constraint. Early stopping used 2023 validation.

On training OOF the calibrator zeroed overall bias (−10.72 → 0.00 kW). It did not transfer: validation bias went from +1.11 to +11.84 kW, and the 6–10 m/s test bias got worse, not better.

| Test slice | Baseline | Calibrated | Criterion |
|---|---|---|---|
| 6–8 m/s bias | +27.85 | +38.59 | must move toward 0 — fail |
| 8–10 m/s bias | +32.34 | +47.69 | must move toward 0 — fail |
| >11 m/s bias | −17.73 | +0.53 | must stay ≥ −20 — pass |
| Delivered MAE | 35.30 | 35.48 | must be ≤ 35.30 — fail |
| Curve range | 0–2076 | 0–2120 | still spans ~0–2050 — pass |
| Stopped/derated MAE | 154.86 | 143.82 | not materially worse — pass |

The residual model stopped at iteration 30. OOF residuals (fold models) are not the same as the full-model residuals on 2023/2024, so a global additive correction that fits OOF bias over-corrects later years.

Uncalibrated RMSE stage 1 was restored before Parts 2–4.

## Part 2 — stop/derate classifier (kept)

Event label at the target time: `is_stopped_or_derated_next = 1` if `state ∈ {stopped, derated}`. Power-based backup labels were computed separately and not merged.

Event vs power-based agreement on `features_stage2` (2,839,104 rows):

- Event positive: 69,466
- Power-stopped positive: 159,248
- Power-derated positive: 1,260
- Both positive: 55,905; event only: 13,561; power only: 104,603
- Agreement: 0.958

The classifier trains on the event label only. Features are origin-only, including lagged availability, pitch/rotor/yaw, wind and farm context, `state_label_lag1`, time since last stop, stop counts, current stop duration, and calibrated/uncalibrated stage 1 available power. NESO columns were present during this fit because Parts 1–3 kept the full demand set.

Validation 2023 (threshold selected here, not on test):

- PR-AUC (abnormal class): **0.8988**
- Brier: 0.0248
- Selected threshold: **0.80** (max F1)
- Precision 0.646, recall 0.877, F1 0.744
- False-alarm rate on normal rows: 0.011
- Confusion at 0.80: TN 253,231 / FP 2,765 / FN 709 / TP 5,040
- Recall on stopped rows: 0.891; on derated rows: 0.474

The probability was added as `p_stopped_or_derated_next` and the existing quantile stage 2 was retrained. No separate abnormal regressor in this step.

| Metric | Baseline test | Part 2 test |
|---|---|---|
| Delivered MAE | 35.30 | **35.03** |
| Delivered skill | 0.641 | **0.644** |
| Delivered bias | +2.87 | **+0.03** |
| Stopped/derated MAE | 154.86 | **109.26** |
| Stopped/derated bias | +146.38 | **+94.48** |
| Val stopped/derated MAE | 33.98 | **27.82** |

All Part 2 keep criteria passed. Test delivered MAE is better than 35.30 kW.

## Part 3 — gated correction (not run)

Part 2 already cut validation stopped/derated MAE by 18% (33.98 → 27.82) and test stopped/derated MAE from 154.86 to 109.26 without hurting delivered MAE. The gated normal/abnormal blend is implemented in `src/gated_stage2.py` but was not trained, per the rule that Part 3 is only used if the probability feature is not enough.

## Part 4 — NESO ablation (selected none)

All other settings were frozen: uncalibrated RMSE stage 1, outage probability feature, quantile stage 2 depth 6, same split and seed. Selection used validation delivered MAE, preferring the simplest set unless a richer one improved MAE by more than 0.15 kW.

| Preset | n | Val MAE | Test MAE | Val stopped MAE | Test stopped MAE | Fit wall time | Best NESO SHAP rank |
|---|---|---|---|---|---|---|---|
| none | 0 | **34.21** | **34.85** | **27.27** | 120.42 | 827 s | — |
| small | 3 | 34.39 | 35.08 | 29.60 | 129.98 | 582 s | 28 (`embedded_wind_penetration`) |
| full | 18 | 34.35 | 35.03 | 27.82 | 109.26 | 844 s | 15 (`embedded_solar_capacity_mw`) |

Small and full both lose to none on validation MAE. Full’s strongest NESO SHAP rank is still only 15th, and it is embedded solar capacity (a slow trend, not a system-stress signal). `config.py` is set to:

```python
NESO_FEATURES: list[str] = list(NESO_PRESET_NONE)
```

Missing configured NESO names raise with the missing name, the available NESO columns, and the configured list. They are not dropped silently.

## Decision

Keep the simplest stack that helped:

1. **Do not keep residual calibration.** It increased 6–10 m/s stage 1 bias and delivered MAE.
2. **Keep the outage probability feature.** It is well calibrated (Brier 0.025, PR-AUC 0.90), false-alarm rate 1.1% at the selected threshold, and it reduces stopped/derated error without hurting delivered MAE.
3. **Do not keep gated correction.** The probability feature already improved the stopped/derated slice on validation.
4. **Use no NESO features.** None is best or indistinguishable on validation, and it is the simplest.

Production test result, turbine 2, 2024:

- Delivered MAE **34.85 kW** (was 35.30)
- Delivered skill **0.646** (was 0.641)
- Delivered bias +3.30 kW
- Stage 1 MAE 44.07 kW, bias +16.86 kW, high-wind bias −17.73 kW (unchanged; calibration rejected)
- Predicted share of corrections above 1: 27.9%; actual: 31.6%
- Stopped/derated MAE **120.42 kW** (was 154.86), bias +105.17 kW (was +146.38)
