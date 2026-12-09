# Gated stop/derate correction

The hypothesis was that a separate abnormal-operation correction model, blended with the existing outage probability, would reduce stopped/derated error without damaging normal-production accuracy.

**Decision: REJECTED.** Keep the current production stack: RMSE stage 1 + quantile stage 2 with the outage-probability feature and no NESO.

## Files changed

1. `src/gated_stage2.py` — three blend rules (`soft`, `hard`, `gated_soft`); validation-only selection; does not overwrite `models/stage2_model.joblib`.
2. `src/outage_classifier.py` — `predict_proba` restores the original row order after sorting.
3. `src/evaluating.py` — stopped-only, derated-only, normal-production, and actual-power-band slices; test correction-distribution plot.
4. `src/run_gated_correction.py` — snapshot, train, evaluate, accept/reject, and this report.

## Model configurations

Stage 1 was not changed: CatBoost RMSE, depth 5, monotone increasing on `ws_capped`, seed 42.

### Normal correction model

Trained on rows that are **not** stopped or derated at the target time.

```python
CatBoostRegressor(
    loss_function="Quantile:alpha=0.5",
    iterations=2000,
    learning_rate=0.03,
    depth=6,
    l2_leaf_reg=3.0,
    random_seed=42,
    cat_features=["turbine_id", "state_label_lag1"],
    grow_policy="SymmetricTree",
    od_type="Iter",
    od_wait=100,
    verbose=100,
)
```

- Rows: 1268273
- Best iteration: 1999
- Target: `availability_correction` clipped to [0, 1.25]
- Features (43): `['turbine_id', 'month', 'week', 'hour', 'day_of_week', 'is_weekend', 'is_holiday', 'is_daytime', 'wind_speed', 'wind_direction_sin', 'wind_direction_cos', 'air_temperature', 'air_density', 'wind_gust', 'wind_speed_std_30m', 'rotor_speed', 'pitch_angle', 'yaw_error', 'availability_lag1', 'availability_lag6', 'availability_lag144', 'availability_roll_6h_mean', 'availability_roll_6h_std', 'availability_roll_24h_mean', 'availability_roll_24h_std', 'state_label_lag1', 'farm_availability_others', 'farm_power_others_total', 'turbine_availability_rank_lag1', 'farm_wind_speed_mean', 'farm_wind_direction_sin', 'farm_wind_direction_cos', 'wind_speed_forecast_t1', 'wind_speed_ramp_1h', 'temperature_min_6h', 'icing_risk_flag', 'high_wind_flag', 'maintenance_flag', 'constraint_flag', 'days_since_last_stop', 'recent_stop_count_24h', 'time_since_last_curtailment', 'p_stopped_or_derated_next']`
- Actual params: `{'loss_function': 'Quantile:alpha=0.5', 'iterations': 2000, 'learning_rate': 0.03, 'depth': 6, 'l2_leaf_reg': 3.0, 'random_seed': 42, 'grow_policy': 'SymmetricTree', 'od_type': 'Iter', 'od_wait': 100, 'allow_writing_files': False}`

### Abnormal correction model

Trained only on rows that are stopped or derated at the target time, using all five training turbines (1, 2, 3, 5, 6). No monotone constraint.

```python
CatBoostRegressor(
    loss_function="RMSE",
    iterations=1000,
    learning_rate=0.03,
    depth=5,
    l2_leaf_reg=5.0,
    random_seed=42,
    cat_features=["turbine_id", "state_label_lag1"],
    grow_policy="SymmetricTree",
    od_type="Iter",
    od_wait=50,
    verbose=100,
)
```

- Rows: 29844
- Turbines: ['1', '2', '3', '5', '6']
- Best iteration: 173
- Target: `availability_correction` clipped to [0, 1.25]
- Actual params: `{'loss_function': 'RMSE', 'iterations': 1000, 'learning_rate': 0.03, 'depth': 5, 'l2_leaf_reg': 5.0, 'random_seed': 42, 'grow_policy': 'SymmetricTree', 'od_type': 'Iter', 'od_wait': 50, 'allow_writing_files': False}`

The label `is_stopped_or_derated_next = 1` if `target_state ∈ {stopped, derated}` else `0` is used only for training and evaluation. It is not a feature. Event-based and power-based labels remain separate.

## Selected blending rule

Rule **gated_soft**, threshold **0.8**, chosen on validation 2023.

```python
p_abnormal = outage_clf.predict_proba(X)[:, 1]
correction_normal = normal_stage2.predict(X)
correction_abnormal = abnormal_stage2.predict(X)
# soft: (1 - p) * normal + p * abnormal
# hard: abnormal if p >= threshold else normal
# gated_soft: soft if p >= threshold else normal
correction = np.clip(correction, 0, 1.25)
power_pred = np.clip(power_available * correction, 0, 2150)
```

No candidate preserved both validation delivered MAE and stopped/derated MAE.

Eligible on validation: **False**.

### Validation blend grid

| Rule | Threshold | Val delivered MAE | Val stopped/derated MAE | Val normal MAE |
|---|---:|---:|---:|---:|
| soft | 0.0 | 37.50 kW | 21.25 kW | 37.87 kW |
| hard | 0.2 | 36.69 kW | 20.63 kW | 37.05 kW |
| gated_soft | 0.2 | 35.14 kW | 21.87 kW | 35.44 kW |
| hard | 0.3 | 35.67 kW | 20.92 kW | 36.01 kW |
| gated_soft | 0.3 | 34.99 kW | 21.94 kW | 35.28 kW |
| hard | 0.4 | 35.26 kW | 21.11 kW | 35.58 kW |
| gated_soft | 0.4 | 34.90 kW | 22.01 kW | 35.19 kW |
| hard | 0.5 | 35.02 kW | 21.34 kW | 35.32 kW |
| gated_soft | 0.5 | 34.82 kW | 22.12 kW | 35.11 kW |
| hard | 0.6 | 34.91 kW | 21.61 kW | 35.21 kW |
| gated_soft | 0.6 | 34.78 kW | 22.26 kW | 35.06 kW |
| hard | 0.7 | 34.84 kW | 21.85 kW | 35.13 kW |
| gated_soft | 0.7 | 34.75 kW | 22.43 kW | 35.02 kW |
| hard | 0.8 | 34.81 kW | 22.57 kW | 35.08 kW |
| gated_soft ← selected | 0.8 | 34.74 kW | 23.01 kW | 35.00 kW |

## Comparison versus current production

Current production: RMSE stage 1 + quantile stage 2 with `p_stopped_or_derated_next`, no NESO.

| Metric | Current production | Gated correction |
|---|---:|---:|
| Delivered validation MAE | 34.21 kW | 34.74 kW |
| Delivered validation skill | 0.647 | 0.642 |
| Delivered test MAE | 34.85 kW | 35.22 kW |
| Delivered test skill | 0.646 | 0.642 |
| Delivered test bias | +3.30 kW | +1.63 kW |
| Stopped/derated validation MAE | 27.27 kW | 23.01 kW |
| Stopped/derated test MAE | 120.42 kW | 77.57 kW |
| Stopped/derated test bias | +105.17 kW | +59.29 kW |
| Normal-production test MAE | 34.15 kW | 34.87 kW |
| Stage 2 correction MAE | 0.0747 | 0.0774 |
| Predicted share of corrections above 1 | 27.9% | 28.4% |
| Actual share of corrections above 1 | 31.6% | 31.6% |

## Interpretation

The gated blender **does** reduce outage error on test 2024, turbine 2: stopped/derated MAE fell from 120.42 kW to 77.57 kW and bias from +105.17 kW to +59.29 kW. Almost all of that gain is on **stopped** rows (65.14 → 21.51 kW). **Derated** rows remain essentially unsolved (596.64 → 560.47 kW on 44 rows).

That gain does not survive the promotion rules:

- Every blend rule made **validation delivered MAE worse** than 34.21 kW. The selected rule, `gated_soft` at 0.8, was the least damaging on validation (34.74 kW) because it barely uses the abnormal model.
- Test delivered MAE rose from 34.85 kW to 35.22 kW (+0.37 kW), which exceeds the 0.3 kW trade-off limit.
- Normal-production test MAE rose from 34.15 kW to 34.87 kW.
- Threshold 0.8 sits at the edge of the grid; moving toward more aggressive blending (soft or low hard thresholds) hurts delivered MAE further.

The abnormal RMSE model, trained on 29,844 stopped/derated rows, over-corrects toward zero. That helps true stops and damages derated and high-power normal rows when the classifier probability is non-zero. The single production quantile stage 2 with `p_stopped_or_derated_next` remains the better overall stack.

## Stage 1 (unchanged)

Test, turbine 2, 2024.

- Overall MAE: 44.07 kW
- Overall bias: +16.86 kW
- Bias above 11 m/s: -17.73 kW
- MAE above 11 m/s: 28.26 kW

| Wind-speed bin | Stage 1 MAE | Stage 1 bias |
|---|---:|---:|
| 0-4 m/s | 14.09 kW | +4.94 kW |
| 4-6 m/s | 28.42 kW | +11.72 kW |
| 6-8 m/s | 53.60 kW | +27.85 kW |
| 8-10 m/s | 74.38 kW | +32.34 kW |
| 10-11 m/s | 50.27 kW | -7.65 kW |
| 11-12.5 m/s | 29.58 kW | -16.90 kW |
| 12.5-15 m/s | 23.39 kW | -21.01 kW |
| 15-25 m/s | 34.67 kW | -13.18 kW |

## Classifier (unchanged)

The existing outage classifier was not retrained.

- PR-AUC (validation): 0.8988
- Selected threshold: 0.8
- Precision: 0.6457
- Recall: 0.8767
- F1: 0.7437
- False-alarm rate: 0.0108
- Stopped recall (validation): 0.8907
- Derated recall (validation): 0.4742

The classifier threshold is used as a reporting reference. Blend selection above is independent and uses validation delivered MAE.

## Stopped/derated error by event type

Test, turbine 2, 2024. Labels are the event/state labels; they are not merged with the power-based backup labels.

| Slice | Production MAE | Gated MAE | Production bias | Gated bias | Rows |
|---|---:|---:|---:|---:|---:|
| Stopped | 65.14 kW | 21.51 kW | +65.14 kW | +21.51 kW | 379 |
| Derated | 596.64 kW | 560.47 kW | +449.95 kW | +384.77 kW | 44 |
| Stopped or derated | 120.42 kW | 77.57 kW | +105.17 kW | +59.29 kW | 423 |
| Normal production | 34.15 kW | 34.87 kW | +2.47 kW | +1.16 kW | 52181 |

![Error by operating state](gated_correction/stopped_derated_mae_by_event.png)

## Delivered MAE by actual power band

Test, turbine 2, 2024.

| Actual power band | Production MAE | Gated MAE | Production bias | Gated bias |
|---|---:|---:|---:|---:|
| <=50 kW | 10.58 kW | 8.53 kW | +8.60 kW | +5.82 kW |
| 50-205 kW | 17.76 kW | 17.68 kW | +3.61 kW | +2.53 kW |
| 205-500 kW | 28.87 kW | 29.21 kW | +4.68 kW | +3.34 kW |
| 500-1000 kW | 47.19 kW | 47.78 kW | +6.80 kW | +5.42 kW |
| 1000-1500 kW | 65.88 kW | 67.05 kW | +4.05 kW | +2.36 kW |
| >1500 kW | 43.87 kW | 46.25 kW | -9.68 kW | -11.67 kW |

## Validation results by turbine

2023, turbines 1, 2, 3, 5, 6.

| Turbine | Delivered MAE | Bias | Rows |
|---|---:|---:|---:|
| 1 | 32.90 kW | +1.44 kW | 52477 |
| 2 | 35.83 kW | -0.42 kW | 52479 |
| 3 | 35.50 kW | -3.20 kW | 52306 |
| 5 | 36.45 kW | +0.47 kW | 52454 |
| 6 | 33.01 kW | +2.47 kW | 52261 |

## Stage 2 correction distribution (test)

![Predicted vs actual correction](gated_correction/stage2_correction_distribution_test.png)

| Correction bin | Actual share | Predicted share |
|---|---:|---:|
| 0–0.25 | 9.4% | 9.2% |
| 0.25–0.50 | 0.1% | 0.3% |
| 0.50–0.75 | 1.3% | 0.4% |
| 0.75–1.00 | 46.5% | 61.7% |
| 1.00–1.25 | 42.6% | 28.4% |
| share > 1 | 31.6% | 28.4% |
| mean | 0.8820 | 0.8851 |
| min / max | 0.000 / 1.250 | 0.000 / 1.250 |

## Decision notes

- Stopped/derated test MAE improved from 120.42 to 77.5677 kW.
- Stopped/derated test bias moved from +105.17 toward +59.29 kW.
- Normal-production test MAE 34.8719 materially worsened from 34.1515 kW.
- Delivered test MAE 35.2152 is worse than 34.85 kW.
- Delivered validation MAE 34.7385 is worse than 34.21 kW.
- Trade-off: stopped/derated MAE improved but delivered MAE worsened by 0.37 kW (> 0.3 kW). Not promoted.
- Selected threshold 0.8 is extreme; not treated as stable.
- No blend rule preserved both validation delivered MAE and stopped/derated MAE.

Caps, split, and seed were held fixed: stage 2 ratio cap 1.25, delivered-power cap 2,150 kW, train through 2022, validation 2023, test turbine 2 in 2024, seed 42. Target-time state, availability, and actual power were not used as features.

## Saved artefacts

- `models/stage2_normal_gated.joblib`
- `models/stage2_abnormal_gated.joblib`
- `models/outage_clf_gated.joblib`
- `models/gated_blend.json`
- `output/gated_correction/`
- `output/gated_stop_derate_correction.md`
