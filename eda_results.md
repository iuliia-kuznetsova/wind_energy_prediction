# Results notebook notes

Presentation notebook: `eda_results.ipynb`. Experiment log: `README_EXPERIMENTS.md`.

This table matches `README_EXPERIMENTS.md`. Numbers are from existing write-ups and `results/evaluation.json`, not invented.

| Id | Experiment | Status | Split | Val MAE (kW) | Test MAE (kW) |
| --- | --- | --- | --- | ---: | ---: |
| E01 | Two-stage LightGBM / LightGBM (variant D) | superseded | original | 35.35 | 36.64 |
| E02/E03 | Two-stage CatBoost RMSE, monotone `ws_capped` | superseded | original | 35.25 | 35.80 |
| E04 | Stage 1 CatBoost quantile | rejected | original | stage 1 MAE 465.25 (collapsed) | stage 1 MAE 529.02 |
| E05 | RMSE stage 1 + quantile stage 2 | superseded | original | 34.47 | 35.30 |
| E06 | Two-stage basic (original-split baseline) | baseline, superseded | original | 34.47 | 35.30 |
| E07 | Combined stop/derate classifier | accepted | original | 34.47 → 34.21 | 35.30 → 34.85 |
| E08 | Stage 1 residual calibration | rejected | original | 34.47 → 34.77 | 35.30 → 35.48 |
| E09 | NESO none / small / full | rejected | original | 34.21 / 34.39 / 34.35 | 34.85 / 35.08 / 35.03 |
| E10 | Gated stop/derate correction | rejected | original | 34.21 → 34.74 | 34.85 → 35.22 |
| E11 | Stage 1 sample weighting 6–10 m/s ×2 | rejected | original | 34.21 → 34.30 | 34.85 → 34.82 |
| E12 | Derate-specific classifier | rejected | original | 34.21 → 34.17 | 34.85 → 34.82 |
| E13 | Multiclass outage classifier | rejected | original | 34.21 → 34.29 | 34.85 → 35.02 |
| E14 | Expanded training window | accepted (final) | expanded | 37.64 | 34.68 |
| E15 | Multiclass on expanded split | rejected | expanded | 37.64 → 37.03 | 34.68 → 34.84 |

## Current production metrics (`results/evaluation.json`, run `expanded_binary_baseline`)

Verified 2026-12-09 after the cleanup rerun (stage 1 reused; stage 2 features/splits, classifier, stage 2 model, predict, and eval rebuilt). Delivered MAE Δ vs expected 34.68 kW is **0.0021 kW** (threshold was 0.1 kW).

| Split | Delivered MAE | Skill | Stage 1 MAE | Stage 1 bias | Stopped-only | Derated-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Test T2 2024 | 34.6821 | 0.6475 | 42.321 | +5.5634 | 50.9121 | 585.4181 |
| Val 2023 all turbines | 37.6413 | 0.6007 | 43.1767 | −13.1604 | 9.5779 | 458.6819 |

`eda_results.ipynb` intro and split description match this run. Stored cell outputs still show the previous `production_none` tables until the notebook is re-executed; live numbers are in `results/evaluation.json`. Full stage-1 OOF + SHAP was not re-run.
