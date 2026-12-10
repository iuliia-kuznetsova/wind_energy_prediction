# Multiclass outage classifier

**What changed.** The binary stop/derate classifier probability `p_stopped_or_derated_next` is **replaced** by a single three-class CatBoost model. Stage 2 sees `p_normal_next`, `p_stopped_next`, and `p_derated_next` instead of the combined probability. Stage 1, NESO, caps, split, and seed were not changed. A separate derate-only classifier was not added.

**Why.** The combined classifier recalls derated rows poorly (0.474). A standalone derate classifier was too rare (717 positives, PR-AUC 0.064) and was rejected. One multiclass model can share features across stopped and derated while still giving stage 2 a distinct derate score, without stacking two binary probabilities.

**Classifier target.** `class_next` from the target-time event state: `stopped` if `state == "stopped"`, `derated` if `state == "derated"`, else `normal` (including curtailed). Null states are dropped. Features are origin-time only.

**OOF probability columns.** `p_normal_next`, `p_stopped_next`, `p_derated_next`. They are constrained to sum to 1 on every row.

**Decision: REJECTED.** Restore the previous production configuration: quantile stage 2 with `p_stopped_or_derated_next` only, no NESO, unweighted RMSE stage 1.

## Files changed

1. `src/multiclass_outage_classifier.py` — three-class CatBoost, probability attachment.
2. `src/run_multiclass_outage_classifier.py` — snapshot, rebuild stage 2 from current OOF, evaluate, accept/reject.
3. `src/config.py` — `CATBOOST_PARAMS_MULTICLASS_CLF`.
4. `src/inference_config.py` — `multiclass_outage_feature` flag.

Stage 1 was not retrained. Stage 2 targets were rebuilt from the existing OOF available-power series (`data/prep/power_available.parquet`), then the three probabilities were attached and quantile stage 2 was retrained. The binary outage classifier was not used as a stage 2 feature in this run.

## Multiclass classifier

- Features: 25, origin-time only, same family as the combined outage classifier, **no NESO**.
- Loss: MultiClass, balanced class weights, depth 5, seed 42.
- Best iteration: 550
- Class counts train: normal 1267869, stopped 29127, derated 717, null 17007
- Class counts validation: normal 255996, stopped 5555, derated 194, null 1055
- Class counts test: normal 52181, stopped 379, derated 44, null 100

### Validation 2023

- Stopped PR-AUC: 0.7487
- Stopped precision: 0.3183
- Stopped recall: 0.9168
- Stopped F1: 0.4725
- Stopped support: 5555

- Derated PR-AUC: 0.0905
- Derated precision: 0.0032
- Derated recall: 0.7423
- Derated F1: 0.0064
- Derated support: 194

- Multiclass log loss: 0.4297
- Multiclass Brier: 0.276
- Max |sum(p) − 1|: 0.0

Confusion matrix (rows = true, columns = predicted):

| true \ pred | normal | stopped | derated |
|---|---|---|---|
| normal | 200618 | 10899 | 44479 |
| stopped | 293 | 5093 | 169 |
| derated | 40 | 10 | 144 |

Probability means by true class:

| True class | n | mean p_normal | mean p_stopped | mean p_derated |
|---|---:|---:|---:|---:|
| normal | 255996 | 0.693 | 0.074 | 0.233 |
| stopped | 5555 | 0.078 | 0.837 | 0.084 |
| derated | 194 | 0.256 | 0.085 | 0.660 |


### Test 2024, turbine 2

- Stopped PR-AUC: 0.264
- Stopped precision: 0.112
- Stopped recall: 0.7573
- Stopped F1: 0.1952
- Stopped support: 379

- Derated PR-AUC: 0.0885
- Derated precision: 0.0028
- Derated recall: 0.7273
- Derated F1: 0.0057
- Derated support: 44

- Multiclass log loss: 0.4699
- Multiclass Brier: 0.3105
- Max |sum(p) − 1|: 0.0

Confusion matrix (rows = true, columns = predicted):

| true \ pred | normal | stopped | derated |
|---|---|---|---|
| normal | 38742 | 2271 | 11168 |
| stopped | 28 | 287 | 64 |
| derated | 8 | 4 | 32 |

Probability means by true class:

| True class | n | mean p_normal | mean p_stopped | mean p_derated |
|---|---:|---:|---:|---:|
| normal | 52181 | 0.668 | 0.072 | 0.260 |
| stopped | 379 | 0.157 | 0.624 | 0.220 |
| derated | 44 | 0.229 | 0.108 | 0.663 |


## Two-stage pipeline

Stage 2 features: **45** (multiclass probabilities present: True; binary `p_stopped_or_derated_next` present: False). Stage 1 was not changed.

### Validation 2023

| Metric | Production (`p_stopped_or_derated_next`) | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | 34.21 kW | 34.29 kW |
| Delivered RMSE | 55.31 kW | 56.69 kW |
| Delivered bias | +0.87 kW | +0.98 kW |
| Skill vs persistence | 0.647 | 0.647 |
| Stopped/derated MAE | 27.27 kW | 35.92 kW |
| Stopped-only MAE | 12.21 kW | 17.78 kW |
| Derated-only MAE | 458.34 kW | 555.21 kW |
| Normal-production MAE | 34.40 kW | 34.29 kW |
| Stage 1 MAE | 41.54 kW | 41.54 kW |
| Stage 1 bias | +1.11 kW | +1.11 kW |
| Stage 2 feature count | 43 | 45 |

Predicted delivered range (validation): 0.0–2122.9 kW (mean 604.7 kW).

### Test 2024, turbine 2

| Metric | Production (`p_stopped_or_derated_next`) | Multiclass replacement |
|---|---:|---:|
| Delivered MAE | 34.85 kW | 35.02 kW |
| Delivered RMSE | 61.01 kW | 63.56 kW |
| Delivered bias | +3.30 kW | +2.48 kW |
| Skill vs persistence | 0.646 | 0.644 |
| Stopped/derated MAE | 120.42 kW | 146.97 kW |
| Stopped-only MAE | 65.14 kW | 90.77 kW |
| Derated-only MAE | 596.64 kW | 631.03 kW |
| Normal-production MAE | 34.15 kW | 34.11 kW |
| Stage 1 MAE | 44.07 kW | 44.07 kW |
| Stage 1 bias | +16.86 kW | +16.86 kW |
| Stage 2 feature count | 43 | 45 |

Predicted delivered range (test): 0.0–2103.8 kW (mean 675.6 kW).
Predicted correction (test): mean 0.8886, share > 1 0.2734, share at 1.25 0.0000.

Validation delivered MAE improved: **no**.
Test delivered MAE improved: **no**.
Derated-only MAE improved (test): **no**.
Stopped-only MAE improved (test): **no**.
Normal-production test MAE: production 34.15 kW → 34.11 kW.
Derated recall vs combined 0.474: **yes**.
Stopped recall vs combined 0.891: **yes**.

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

- Validation delivered MAE 34.2946 did not improve from 34.21 kW.
- Test delivered MAE 35.0195 is worse than 34.85 kW.
- Derated recall 0.7423 vs combined-classifier 0.474.
- Stopped recall 0.9168 vs combined-classifier 0.891.
- Derated-only test MAE 631.0346 vs production 596.64 kW.
- Stopped-only test MAE 90.7683 vs production 65.14 kW.

## Final production configuration

Unchanged: RMSE stage 1 depth 5, unweighted, monotone `ws_capped`. Quantile stage 2 depth 6 with `p_stopped_or_derated_next` only. No NESO. No gated blender. No derate-only probability. Caps 1.25 / 2150 kW. Seed 42.

## Saved artefacts

- `models/multiclass_outage_clf.joblib`
- `data/prep/p_multiclass_outage_next.parquet`
- `output/multiclass_outage_classifier/`
- `output/multiclass_outage_classifier.md`
- `output_multiclass_outage_classifier.md`
