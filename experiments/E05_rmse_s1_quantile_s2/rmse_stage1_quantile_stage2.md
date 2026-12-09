# RMSE stage 1 + quantile stage 2

Controlled experiment: CatBoost **RMSE** on stage 1, CatBoost **Quantile:alpha=0.5** on stage 2 only. OOF available-power was regenerated before stage 2 targets were built. Run name `rmse_s1_quantile_s2`, seed 42.

## Configurations

Stage 1 (`CATBOOST_PARAMS_STAGE1`):

```
loss_function=RMSE, iterations=2000, learning_rate=0.03, depth=5,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100
monotone_constraints={ws_capped: 1}
```

Final fit: best_iteration=1972, tree_count=1973. Training rows 961,200.

Stage 2 (`CATBOOST_PARAMS_STAGE2`):

```
loss_function=Quantile:alpha=0.5, iterations=2000, learning_rate=0.03, depth=6,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100
```

No monotone constraint. `cat_features=['turbine_id', 'state_label_lag1']`. 60 features including 18 NESO columns. Final fit: best_iteration=1999, tree_count=2000. Labelled rows 1,298,117.

Variant D unchanged: `RATED_KW=2050`, `TECH_MAX_KW=2150`, `RATED_WS=12.5`, `RATIO_MAX=1.25`, `MIN_DENOM_FRAC=0.05`. Split unchanged (train through 2022; val 2023 turbines 1,2,3,5,6; test 2024 turbine 2).

## OOF regeneration

Confirmed in the training log:

- Stage 1 loss logged as `RMSE` on every fold and the full fit.
- Fold 0 held-out max = **2061.4 kW** (collapse abort is max < 1000 kW).
- After OOF + full-model write: `power_available` min=0.0, max=**2075.9**, mean=591.1, std=604.1.
- STEP 5 (stage 1) completed before STEP 6 (stage 2 features) and STEP 7 (stage 2 split).
- On test, `stage1 power_pred` equals `forecast power_available` (correlation 1.0, mean absolute difference 0).

Stale quantile-stage-1 predictions were not reused as the stage 2 denominator.

## Comparison vs previous RMSE–RMSE run

Previous column is the RMSE stage 1 + RMSE stage 2 run with NESO (test MAE 36.10 kW). New column is this clean RMSE stage 1 + quantile stage 2 stack.

| Metric | Previous RMSE stage 2 | New quantile stage 2 |
| --- | ---: | ---: |
| Delivered test MAE | 36.10 kW | **35.30 kW** |
| Delivered test skill | 0.633 | **0.641** |
| Delivered test bias | −3.16 kW | +2.87 kW |
| Stage 1 test MAE | 44.07 kW | 44.07 kW |
| Stage 1 test bias | +16.86 kW | +16.86 kW |
| Stage 1 bias above 11 m/s | −17.73 kW | −17.73 kW |
| Predicted share of corrections > 1 | 20.9% | **31.0%** |
| Actual share of corrections > 1 | 31.6% | 31.6% |
| Stopped/derated MAE | 139.99 kW | 154.86 kW |
| Stopped/derated bias | +133.83 kW | +146.38 kW |

Validation 2023 delivered: MAE 34.47 kW, RMSE 57.59 kW, bias +1.34 kW, skill 0.645.

Stage 2 test correction: MAE 0.0775, RMSE 0.1639, bias +0.0042.

## Stage 1 bias by wind-speed band (test 2024)

| Wind speed (m/s) | Rows | MAE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: |
| 0–4 | 3645 | 14.09 | +4.94 |
| 4–6 | 8708 | 28.42 | +11.72 |
| 6–8 | 9766 | 53.60 | +27.85 |
| 8–10 | 5800 | 74.38 | +32.34 |
| 10–11 | 1533 | 50.27 | −7.65 |
| 11–12.5 | 1128 | 29.58 | −16.90 |
| 12.5–15 | 663 | 23.39 | −21.01 |
| >15 | 271 | 34.67 | −13.18 |

Validation high-wind bias is a little lower than test (11–12.5 m/s −19.2 kW; 12.5–15 m/s −25.1 kW). Test above 11 m/s overall is −17.73 kW.

Stage 1 predictions span 0.0–2066 kW on test. This is a power curve, not the collapsed ~410 kW quantile-stage-1 model.

## Stage 2 correction distribution (test 2024)

| Quantity | Value |
| --- | ---: |
| Correction MAE | 0.0775 |
| Correction bias | +0.0042 |
| Actual share > 1 | 31.6% |
| Predicted share > 1 | 31.0% |
| Predicted min | 0.000 |
| Predicted max | 1.235 |
| Share at 1.25 ceiling | **0%** |
| Share outside [0, 1.25] | 0% |

Validation: 57 of 261,977 labelled rows (0.022%) have predicted correction above 1.25, max 1.295. Clipping those rows to 1.25 changes validation delivered MAE by 0.0003 kW (34.4696 → 34.4699). Test never exceeds 1.25. The cap is not a major constraint.

## Delivered MAE by actual power band (test 2024)

| Actual power (kW) | Rows | MAE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: |
| ≤50 | 4739 | 9.49 | +4.80 |
| 50–205 | 8193 | 18.15 | +3.48 |
| 205–500 | 11012 | 29.10 | +3.89 |
| 500–1,000 | 11067 | 47.50 | +6.24 |
| 1,000–1,500 | 6225 | 66.24 | +3.34 |
| >1,500 | 8017 | 43.96 | −10.60 |

## Validation by turbine (delivered 2023)

| Turbine | Rows | MAE (kW) | RMSE (kW) | Bias (kW) |
| --- | ---: | ---: | ---: | ---: |
| 1 | 52477 | 32.76 | 53.74 | +2.42 |
| 2 | 52479 | 35.74 | 60.01 | −0.10 |
| 3 | 52306 | 35.35 | 56.68 | −2.10 |
| 5 | 52454 | 35.71 | 63.69 | +3.45 |
| 6 | 52261 | 32.79 | 53.15 | +3.01 |

## Success criteria

| Criterion | Result |
| --- | --- |
| Stage 1 test MAE returns to ~44 kW, not 529 kW | **Pass** (44.07 kW) |
| Stage 1 6–10 m/s bias not materially worse | **Pass** (+27.9 / +32.3 kW, same as RMSE–RMSE) |
| Stage 1 bias above 11 m/s not worse than about −20 kW | **Pass** (−17.73 kW) |
| Predicted share of corrections > 1 moves from 20.9% toward 31.6% | **Pass** (31.0%) |
| Delivered test MAE no worse than 36.10 kW | **Pass** (35.30 kW) |
| 1.25 cap not a major constraint | **Pass** (0% of test at ceiling) |
| Stopped/derated MAE not materially worse | **Borderline** (139.99 → 154.86 kW, +15 kW / +11%) |

## Conclusion

Quantile loss on stage 2, with a valid RMSE stage 1, **does** improve the test product: delivered MAE 36.10 → **35.30 kW**, skill 0.633 → **0.641**, and predicted corrections above 1 match the actual share (31.0% vs 31.6%). Stage 1 is the same power curve as the RMSE–RMSE run. The 1.25 cap does not bind on test. The cost is a modest rise in stopped/derated tail error (140 → 155 kW) and a sign flip in overall bias (−3.2 → +2.9 kW). This is the configuration to keep if the goal is better upward correction; it is not a stage 1 change.
