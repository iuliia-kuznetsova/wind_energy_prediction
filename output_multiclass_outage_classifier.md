# Expanded split + multiclass outage classifier

**What changed.** Train and validation now use **all six turbines** and **2016–2022 / 2023**. Test is still turbine 2, 2024. Stage 1 was retrained with OOF available power on the expanded training window. The latest experiment — replacing `p_stopped_or_derated_next` with `p_normal_next`, `p_stopped_next`, and `p_derated_next` — was rerun on that data.

**Split.**
- Train: turbines 1–6, 2016–2022.
- Validation: turbines 1–6, 2023.
- Test: turbine 2, 2024.
- Stage 1 train {'rows': 1671694, 'turbines': ['1', '2', '3', '4', '5', '6'], 'years': [2016, 2017, 2018, 2019, 2020, 2021, 2022]}
- Stage 2 train {'rows': 2207520, 'turbines': ['1', '2', '3', '4', '5', '6'], 'years': [2016, 2017, 2018, 2019, 2020, 2021, 2022]}

**Classifier target.** `class_next`: stopped / derated / normal from the target-time event state. Origin-time features only.

**Decision: REJECTED.** Keep the expanded split. Restore quantile stage 2 with `p_stopped_or_derated_next` only. Selection used validation 2023 delivered MAE on the **expanded** binary baseline, not the old restricted-split production numbers. Threshold 0.15 kW.

## Restricted vs expanded binary vs multiclass

| Metric | Restricted production | Expanded binary baseline | Expanded + multiclass |
|---|---:|---:|---:|
| Delivered validation MAE | 34.21 kW | 37.64 kW | 37.03 kW |
| Delivered test MAE | 34.85 kW | 34.68 kW | 34.84 kW |
| Delivered test skill | 0.646 | 0.647 | 0.646 |
| Delivered test bias | — | +3.06 kW | +3.31 kW |
| Stopped/derated test MAE | 120.42 kW | 106.51 kW | 138.46 kW |
| Stopped-only test MAE | 65.14 kW | 50.91 kW | 80.92 kW |
| Derated-only test MAE | 596.64 kW | 585.42 kW | 634.09 kW |
| Normal-production test MAE | 34.15 kW | 34.10 kW | 34.00 kW |
| Stage 1 test MAE | 44.07 kW | 42.32 kW | 42.32 kW |
| Stage 1 test bias | +16.86 kW | +5.56 kW | +5.56 kW |
| Stage 2 features | 43 | 43 | 45 |

## Expanded binary outage classifier

- Validation PR-AUC: 0.8973
- Validation Brier: 0.022
- Threshold: 0.8
- Validation F1 / precision / recall: 0.7714 / 0.6931 / 0.8696
- Stopped recall: 0.8837
- Derated recall: 0.447

## Multiclass classifier

- Best iteration: 684
- Class counts: {'train': {'normal': 2101450, 'stopped': 51146, 'derated': 1969, 'null': 52955, 'rows': 2207520}, 'val': {'normal': 305481, 'stopped': 6476, 'derated': 217, 'null': 3186, 'rows': 315360}, 'test': {'normal': 52181, 'stopped': 379, 'derated': 44, 'null': 100, 'rows': 52704}}

### Validation 2023

- Stopped PR-AUC: 0.798
- Stopped precision: 0.3576
- Stopped recall: 0.925
- Stopped F1: 0.5158
- Stopped support: 6476

- Derated PR-AUC: 0.0631
- Derated precision: 0.0072
- Derated recall: 0.5576
- Derated F1: 0.0143
- Derated support: 217

- Multiclass log loss: 0.3188
- Multiclass Brier: 0.181
- Max |sum(p) − 1|: 0.0

Confusion matrix (rows = true, columns = predicted):

| true \ pred | normal | stopped | derated |
|---|---|---|---|
| normal | 278288 | 10745 | 16448 |
| stopped | 316 | 5990 | 170 |
| derated | 81 | 15 | 121 |

Probability means by true class:

| True class | n | mean p_normal | mean p_stopped | mean p_derated |
|---|---:|---:|---:|---:|
| normal | 305481 | 0.768 | 0.062 | 0.170 |
| stopped | 6476 | 0.070 | 0.871 | 0.058 |
| derated | 217 | 0.311 | 0.099 | 0.590 |


### Test 2024, turbine 2

- Stopped PR-AUC: 0.3071
- Stopped precision: 0.1287
- Stopped recall: 0.752
- Stopped F1: 0.2198
- Stopped support: 379

- Derated PR-AUC: 0.0477
- Derated precision: 0.0107
- Derated recall: 0.5909
- Derated F1: 0.021
- Derated support: 44

- Multiclass log loss: 0.3178
- Multiclass Brier: 0.1809
- Max |sum(p) − 1|: 0.0

Confusion matrix (rows = true, columns = predicted):

| true \ pred | normal | stopped | derated |
|---|---|---|---|
| normal | 47906 | 1925 | 2350 |
| stopped | 32 | 285 | 62 |
| derated | 14 | 4 | 26 |

Probability means by true class:

| True class | n | mean p_normal | mean p_stopped | mean p_derated |
|---|---:|---:|---:|---:|
| normal | 52181 | 0.760 | 0.062 | 0.177 |
| stopped | 379 | 0.152 | 0.654 | 0.194 |
| derated | 44 | 0.277 | 0.120 | 0.603 |


## Expanded two-stage pipeline (multiclass vs expanded binary)

### Validation 2023

| Metric | Expanded binary | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | 37.64 kW | 37.03 kW |
| Delivered RMSE | 70.84 kW | 67.77 kW |
| Delivered bias | +2.31 kW | +1.64 kW |
| Skill vs persistence | 0.601 | 0.607 |
| Stopped/derated MAE | 24.14 kW | 31.56 kW |
| Stopped-only MAE | 9.58 kW | 13.57 kW |
| Derated-only MAE | 458.68 kW | 568.43 kW |
| Normal-production MAE | 38.20 kW | 37.40 kW |

Predicted delivered range (validation): —.

### Test 2024, turbine 2

| Metric | Expanded binary | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | 34.68 kW | 34.84 kW |
| Delivered RMSE | 61.00 kW | 63.83 kW |
| Delivered bias | +3.06 kW | +3.31 kW |
| Skill vs persistence | 0.647 | 0.646 |
| Stopped/derated MAE | 106.51 kW | 138.46 kW |
| Stopped-only MAE | 50.91 kW | 80.92 kW |
| Derated-only MAE | 585.42 kW | 634.09 kW |
| Normal-production MAE | 34.10 kW | 34.00 kW |

Predicted delivered range (test): —.
Predicted correction (test): mean 0.9031, share > 1 0.4361, share at 1.25 0.0002.

Validation delivered MAE improved vs expanded binary: **yes**.
Test delivered MAE improved vs expanded binary: **no**.
Derated-only test MAE improved: **no**.
Stopped-only test MAE improved: **no**.
Derated recall vs expanded binary 0.447: **yes**.
Stopped recall vs expanded binary 0.8837: **yes**.

## Stage 1 (retrained on expanded data)

Test, turbine 2, 2024:

| Wind-speed bin | Stage 1 MAE | Stage 1 bias |
|---|---:|---:|
| 0-4 m/s | 13.54 kW | -5.43 kW |
| 4-6 m/s | 26.56 kW | +2.08 kW |
| 6-8 m/s | 49.76 kW | +15.57 kW |
| 8-10 m/s | 71.37 kW | +18.01 kW |
| 10-11 m/s | 53.57 kW | -16.99 kW |
| 11-12.5 m/s | 34.46 kW | -24.62 kW |
| 12.5-15 m/s | 31.04 kW | -29.79 kW |
| 15-25 m/s | 42.55 kW | -21.97 kW |

## Decision notes

- Validation delivered MAE improved from 37.6413 to 37.0264 kW (0.61 kW).
- Test delivered MAE 34.8397 is worse than 34.6821 kW.
- Test worsened while validation improved; not promoted without further investigation.
- Derated recall 0.5576 vs combined-classifier 0.447.
- Stopped recall 0.925 vs combined-classifier 0.8837.
- Derated-only test MAE 634.0903 vs production 585.4181 kW.
- Stopped-only test MAE 80.9242 vs production 50.9121 kW.

## Final production configuration

RMSE stage 1 depth 5, unweighted, monotone `ws_capped`, trained on turbines 1–6 and 2016–2022. Quantile stage 2 depth 6 with `p_stopped_or_derated_next` only. Validation on all turbines 2023. Test turbine 2, 2024. No NESO. No gated blender. Caps 1.25 / 2150 kW. Seed 42.

## Saved artefacts

- `output/expanded_split_multiclass/`
- `output/expanded_split_multiclass.md`
- `output_multiclass_outage_classifier.md`
