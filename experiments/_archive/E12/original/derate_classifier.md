# Derate-specific classifier

**What changed.** A second origin-time classifier predicts whether the turbine will be **derated** at the target timestamp. Its probability `p_derated_next` is added to stage 2 next to the existing combined probability `p_stopped_or_derated_next`. Stage 1, NESO, caps, split, and seed were not changed. The combined stop/derate classifier was not retrained or replaced.

**Why.** The combined classifier recalls derated rows poorly (0.474). The gated blender helped stops but left derated-row MAE around 560 kW. A derate-specific probability may give stage 2 a clearer signal on that rare slice.

**Classifier target.** `is_derated_next = 1` if the target-time event state is `derated`, else `0`. Event and power-based labels stay separate.

**Selected threshold.** 0.8 (validation 2023 F1). Test was not used.

**Decision: REJECTED.** Restore the previous production configuration: quantile stage 2 with `p_stopped_or_derated_next` only, no NESO, unweighted RMSE stage 1.

## Files changed

1. `src/derate_classifier.py` — derate CatBoost classifier, `p_derated_next` attachment.
2. `src/run_derate_classifier.py` — snapshot, rebuild stage 2 from current OOF, evaluate, accept/reject.
3. `src/inference_config.py` — `derate_prob_feature` flag.

Stage 1 was not retrained. Stage 2 targets were rebuilt from the existing OOF available-power series (`data/prep/power_available.parquet`), then both probabilities were attached and quantile stage 2 was retrained.

## Derate classifier

- Features: 25, origin-time only, same family as the combined outage classifier, **no NESO**.
- Loss: Logloss, balanced class weights, depth 5, seed 42.
- Best iteration: 121
- Train positives: 717 / 1,297,713 (rate 0.055%). The class is too rare for a useful precision-recall curve: PR-AUC 0.064 vs a positive rate of 0.0007.

### Validation 2023

- PR-AUC: 0.0644
- Brier: 0.127
- Threshold: 0.8
- Precision: 0.0365
- Recall: 0.4897
- F1: 0.068
- False-alarm rate: 0.0096
- Confusion matrix: TN 259046, FP 2505, FN 99, TP 95
- Recall on derated rows: 0.4897
- Predicted-positive rate on stopped rows: 0.3325

| Turbine | Precision | Recall | F1 | Positives |
|---|---:|---:|---:|---:|
| 1 | 0.059 | 0.467 | 0.104 | 30 |
| 2 | 0.036 | 0.452 | 0.066 | 42 |
| 3 | 0.046 | 0.379 | 0.082 | 29 |
| 5 | 0.024 | 0.508 | 0.045 | 63 |
| 6 | 0.084 | 0.633 | 0.148 | 30 |


### Test 2024, turbine 2

- PR-AUC: 0.0578
- Brier: 0.141
- Threshold: 0.8
- Precision: 0.0685
- Recall: 0.5
- F1: 0.1205
- False-alarm rate: 0.0057
- Confusion matrix: TN 52261, FP 299, FN 22, TP 22
- Recall on derated rows: 0.5
- Predicted-positive rate on stopped rows: 0.4406

| Turbine | Precision | Recall | F1 | Positives |
|---|---:|---:|---:|---:|
| 2 | 0.069 | 0.500 | 0.120 | 44 |


## Two-stage pipeline

Stage 2 features: **44** (`p_stopped_or_derated_next` and `p_derated_next` both present: True). Stage 1 was not changed.

### Validation 2023

| Metric | Production | Production + `p_derated_next` |
|---|---:|---:|
| Delivered MAE | 34.21 kW | 34.17 kW |
| Delivered RMSE | 55.31 kW | 55.22 kW |
| Delivered bias | +0.87 kW | +0.87 kW |
| Skill vs persistence | 0.647 | 0.648 |
| Stopped/derated MAE | 27.27 kW | 29.23 kW |
| Stopped-only MAE | 12.21 kW | 14.13 kW |
| Derated-only MAE | 458.34 kW | 461.77 kW |
| Normal-production MAE | 34.40 kW | 34.31 kW |
| Stage 1 MAE | 41.54 kW | 41.54 kW |
| Stage 1 bias | +1.11 kW | +1.11 kW |
| Stage 2 feature count | 43 | 44 |

Predicted delivered range (validation): 0.0–2132.3 kW (mean 604.6 kW).

### Test 2024, turbine 2

| Metric | Production | Production + `p_derated_next` |
|---|---:|---:|
| Delivered MAE | 34.85 kW | 34.82 kW |
| Delivered RMSE | 61.01 kW | 60.25 kW |
| Delivered bias | +3.30 kW | +3.00 kW |
| Skill vs persistence | 0.646 | 0.646 |
| Stopped/derated MAE | 120.42 kW | 120.62 kW |
| Stopped-only MAE | 65.14 kW | 68.03 kW |
| Derated-only MAE | 596.64 kW | 573.57 kW |
| Normal-production MAE | 34.15 kW | 34.12 kW |
| Stage 1 MAE | 44.07 kW | 44.07 kW |
| Stage 1 bias | +16.86 kW | +16.86 kW |
| Stage 2 feature count | 43 | 44 |

Predicted delivered range (test): 0.0–2103.2 kW (mean 676.1 kW).
Predicted correction (test): mean 0.8893, share > 1 0.2807, share at 1.25 0.0000.

Validation delivered MAE improved: **yes** (34.21 → 34.17 kW, a 0.04 kW gain, below the 0.15 kW bar).
Test delivered MAE improved: **yes** (34.85 → 34.82 kW).
Derated-only MAE: validation worsened 458.34 → 461.77 kW; test improved **yes** (596.64 → 573.57 kW).
Stopped-only MAE: validation 12.21 → 14.13 kW; test 65.14 → 68.03 kW.
Normal-production MAE: validation 34.40 → 34.31 kW; test 34.15 → 34.12 kW.
Derate recall vs combined 0.474: **yes** (0.490), but precision is 0.037.

## Stage 1 (unchanged)

Test, turbine 2, 2024:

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

## Decision notes

- Validation delivered MAE 34.1714 improved by only 0.04 kW (< 0.15 kW).
- Test delivered MAE 34.8183 vs production 34.85 kW.
- Derate-classifier recall on derated rows 0.4897 vs combined-classifier 0.474.
- Derated-only test MAE 573.5727 vs production 596.64 kW.

## Final production configuration

Unchanged: RMSE stage 1 depth 5, unweighted, monotone `ws_capped`. Quantile stage 2 depth 6 with `p_stopped_or_derated_next` only. No NESO. No gated blender. Caps 1.25 / 2150 kW. Seed 42.

## Saved artefacts

- `models/derate_clf.joblib`
- `data/prep/p_derated_next.parquet`
- `output/derate_classifier/`
- `output/derate_classifier.md`
- `output_derate_classifier.md`
