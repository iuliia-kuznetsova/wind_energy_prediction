# Stage 1 sample weighting (6–10 m/s ×2)

The hypothesis was that up-weighting the 6–10 m/s band during RMSE training would reduce stage 1 over-prediction there without damaging the rest of the power curve.

**Decision: REJECTED.** Revert to unweighted RMSE stage 1. Keep the current production stack.

## Files changed

1. `src/config.py` — `SETTINGS.stage1_sample_weight` and 6–10 m/s weight constants.
2. `src/modelling_stage1.py` — sample weights on the training Pool only; validation/test unweighted.
3. `src/inference_config.py` — persist `stage1_sample_weight`.
4. `src/evaluating.py` — predicted/actual correction histograms on each split.
5. `src/run_stage1_sample_weighting.py` — snapshot, OOF rebuild, evaluate, accept/reject.

## Sample-weight formula

Wind-speed column: **`wind_speed`** (origin-time `ws` from SCADA, the same column used for stage 1 wind-speed bins).

```python
sample_weight = 2.0 if (wind_speed >= 6.0) & (wind_speed < 10.0) else 1.0
```

Weights are aligned to labelled training rows after dropping null `power_actual`. Null `wind_speed` keeps weight 1.0 and is not dropped. Validation and test Pools are unweighted. Stage 2 is unweighted.

## OOF regeneration

Out-of-fold stage 1 predictions were regenerated after the weighted fit (raw mtime 1796730322.5977569 > previous 1796648417.1293137). Stage 2 targets and any available-power-dependent features were rebuilt from the new OOF series, then clipped to [0, 2150] kW.

- Stage 1 OOF source: `data/prep/power_available_raw.parquet`
- Stage 1 clipped available power: `data/prep/power_available.parquet`
- Stage 1 best iteration: 1976
- Stage 1 sample-weight block: `{'column': 'wind_speed', 'formula': '2.0 if 6.0 <= wind_speed < 10.0 else 1.0', 'applied_to': 'training rows only, including OOF fold fits', 'validation_weighted': False}`
- Stage 2 labelled rows: 1298117
- Stage 2 features: 43 (`p_stopped_or_derated_next` kept, NESO none)

The stage 2 target was rebuilt as `clip(power_actual / power_available_oof, 0, 1.25)` with the existing low-denominator rule (`power_available_oof < 0.05 * 2050`).

## Comparison versus current production

| Metric | Current baseline | Weighted stage 1 |
|---|---:|---:|
| Delivered validation MAE | 34.21 kW | 34.30 kW |
| Delivered validation skill | 0.648 | 0.647 |
| Delivered test MAE | 34.85 kW | 34.82 kW |
| Delivered test skill | 0.646 | 0.646 |
| Delivered test bias | +3.30 kW | +3.28 kW |
| Stage 1 test MAE | 44.07 kW | 44.21 kW |
| Stage 1 test bias | +16.86 kW | +17.12 kW |
| Stage 1 bias at 6–8 m/s | +27.85 kW | +28.11 kW |
| Stage 1 bias at 8–10 m/s | +32.34 kW | +32.50 kW |
| Stage 1 bias above 11 m/s | −17.73 kW | -17.52 kW |
| Predicted share of corrections above 1 | 27.9% | 29.0% |
| Actual share of corrections above 1 | 31.6% | 31.5% |
| Stopped/derated MAE | 120.42 kW | 105.81 kW |
| Stopped/derated bias | +105.17 kW | +89.62 kW |
| Normal-production MAE | 32.04 kW | 34.24 kW |

On the saved production forecast, state=`normal` MAE is 34.15 kW; the weighted run is 34.24 kW on the same definition. The 32.04 kW figure is the previously quoted baseline.

## Interpretation

Doubling the 6–10 m/s training weight did **not** pull stage 1 bias toward zero. Test bias at 6–8 m/s went +27.85 → **+28.11 kW**; at 8–10 m/s +32.34 → **+32.50 kW**. RMSE already penalises the large residuals in that cubic region, so extra weight barely moved the fit. High-wind bias was unchanged (−17.73 → −17.52 kW). The curve still spans 0–2,070 kW.

Delivered test MAE ticked down 34.85 → 34.82 kW, but validation MAE rose 34.21 → 34.30 kW, so the run fails the promotion rules. The 1.25 cap is not a constraint (0.0% of predictions sit on it). Production stays unweighted RMSE stage 1.

## Stage 1 bias by wind-speed bin (test, turbine 2, 2024)

Stage 1 range: 0.0–2069.6 kW (mean 785.6 kW).

| Wind-speed bin | Stage 1 MAE | Stage 1 bias | Rows |
|---|---:|---:|---:|
| 0-4 m/s | 14.46 kW | +5.37 kW | 3645 |
| 4-6 m/s | 28.63 kW | +12.05 kW | 8708 |
| 6-8 m/s | 53.74 kW | +28.11 kW | 9766 |
| 8-10 m/s | 74.37 kW | +32.50 kW | 5800 |
| 10-11 m/s | 50.30 kW | -7.89 kW | 1533 |
| 11-12.5 m/s | 29.20 kW | -16.52 kW | 1128 |
| 12.5-15 m/s | 23.49 kW | -21.10 kW | 663 |
| 15-25 m/s | 34.68 kW | -12.95 kW | 271 |

## Stage 2 correction (test)

- Correction MAE: 0.0757
- Correction bias: +0.0074
- Predicted range: 0.0–1.25
- Share at 1.25 ceiling: 0.0%

| | Actual | Predicted |
|---|---:|---:|
| rows | 52604 | 52704 |
| mean | 0.8815 | 0.8876 |
| share > 1 | 31.5% | 29.0% |
| share at 1.25 cap | 0.8% | 0.0% |

## Delivered MAE by actual power band (test)

| Actual power band | Delivered MAE | Bias | Rows |
|---|---:|---:|---:|
| <=50 kW | 10.03 kW | +7.88 kW | 8090 |
| 50-205 kW | 17.78 kW | +3.36 kW | 8193 |
| 205-500 kW | 28.84 kW | +4.29 kW | 11012 |
| 500-1000 kW | 47.22 kW | +6.88 kW | 11067 |
| 1000-1500 kW | 66.11 kW | +4.83 kW | 6225 |
| >1500 kW | 44.04 kW | -8.99 kW | 8017 |

## Validation results by turbine (2023)

| Turbine | Delivered MAE | Bias | Rows |
|---|---:|---:|---:|
| 1 | 32.69 kW | +1.12 kW | 52477 |
| 2 | 35.32 kW | +0.63 kW | 52479 |
| 3 | 35.36 kW | -3.47 kW | 52306 |
| 5 | 35.41 kW | +1.10 kW | 52454 |
| 6 | 32.73 kW | +2.11 kW | 52261 |

## Decision notes

- Stage 1 bias at 6–8 m/s 28.1128 did not improve from +27.85 kW toward zero.
- Stage 1 bias at 8–10 m/s 32.5017 did not improve from +32.34 kW toward zero.
- Stage 1 bias above 11 m/s -17.52 kW stays within about −20 kW.
- Delivered test MAE improved from 34.85 to 34.816 kW.
- Delivered validation MAE 34.3027 is worse than 34.21 kW.
- Stage 1 still spans 0.0–2069.6 kW.
- Stopped/derated MAE 105.807 vs production 120.42 kW.
- Share of stage 2 predictions at 1.25 is 0.0%.

Caps, split, and seed were held fixed: RMSE stage 1 depth 5, monotone `ws_capped`, quantile stage 2 depth 6 with `p_stopped_or_derated_next`, no NESO, ratio cap 1.25, delivered cap 2,150 kW, seed 42. Sample weights were not applied to validation or test.

## Saved artefacts

- `models/stage1_model_weighted.joblib`
- `models/stage2_model_weighted.joblib`
- `output/stage1_sample_weighting/`
- `output/stage1_sample_weighting.md`
