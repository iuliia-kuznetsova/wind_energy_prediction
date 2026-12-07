# CatBoost variant D versus LightGBM variant D

## Split used (unchanged)

The prompt mentioned validation 2022 and test 2023–2024. **That is not this repository’s split.** Guardrail: do not change it.

| Split | Timestamps | Turbines |
| --- | --- | --- |
| Train | through 2022-12-31 | 1, 2, 3, 5, 6 (turbine 4 excluded) |
| Validation | 2023 | 1, 2, 3, 5, 6 |
| Test | 2024 | turbine 2 only |

Years 2016–2017 are excluded from the written splits. Seed **42**.

## What was already in place (variant D)

Inspected before editing:

- Stage 1 features (29): `turbine_id`, calendar, **`wind_speed`**, **`ws_capped`** (index 7, `ws.clip(upper=12.5)` from contemporaneous `ws`), direction, thermodynamics, lags and rolling wind stats. No rotor/pitch/nacelle/yaw in the model.
- Stage 1 target: `power_actual` on normal unconstrained rows. **Not clipped.**
- Stage 2 target: `availability_correction` clipped to `[0, 1.25]`. `availability_factor` is `[0, 1]` for reporting. Values above 1 correct stage 1 under-prediction, not physical availability above 100%.
- Low-denominator guard: if `power_available < 0.05 × 2050`, ratio is 0 when `power_actual <= 0` else 1.
- Five chronological OOF folds for training-period `power_available`. Val/test use the full-training stage 1 model.
- Predictions clipped to `[0, 2150]` kW. Final delivered power clipped to `[0, 2150]`. Correction is **not** clipped at 1 before the multiply.

## What changed in this iteration

LightGBM was replaced with `CatBoostRegressor` for both stages:

```
loss_function=RMSE, iterations=2000, learning_rate=0.03, depth=6,
l2_leaf_reg=3.0, random_seed=42, grow_policy=SymmetricTree,
od_type=Iter, od_wait=100
```

- Stage 1: `monotone_constraints={"ws_capped": 1}`, `cat_features=["turbine_id"]`.
- Stage 2: no monotone constraint; `cat_features=["turbine_id", "state_label_lag1"]` (`state_label_lag1` is already a string label; CatBoost requires it to be declared categorical).
- Early stopping uses the **2023 validation split** (`use_best_model=True`).
- `turbine_id` is converted to `str`; missing values abort.
- Numerical NaNs are not imputed.
- Models saved as `models/stage1_model.joblib` + `.cbm` and `models/stage2_model.joblib` + `.cbm`, with the feature list in the joblib payload.

## Comparison table (test 2024, turbine 2)

| Metric | LightGBM D | CatBoost D |
| --- | ---: | ---: |
| Test MAE (kW) | 36.64 | **35.80** |
| Test RMSE (kW) | 63.64 | **62.01** |
| Skill vs persistence | 0.628 | **0.636** |
| Stage 1 MAE (kW) | 47.06 | **42.64** |
| Stage 1 bias (kW) | +26.78 | **+6.10** |
| Bias ws > 11 m/s (kW) | **−1.93** | −29.38 |
| Stage 1 MAE ws > 11 | **20.21** | 37.14 |
| actual > available | 28.6% | 45.9% |
| Train ratios > 1 | 36.5% | 44.7% |
| Train ratios at 1.25 | 2.3% | 3.8% |
| MAE P < 10% rated | 15.51 | **14.74** |
| MAE stopped/derated | 160.55 | **138.44** |

Validation 2023 delivered MAE: LightGBM **35.35** vs CatBoost **35.25**. Persistence MAE is 98.40 kW on test.

**CatBoost matches and slightly beats LightGBM D end-to-end.** Test MAE improved by 0.84 kW (~2.3%). That is not a material loss, so no depth/od_wait rerun was done.

## High-wind bias

It does **not** stay near zero.

CatBoost stage 1 under-predicts when wind speed > 11 m/s: test bias **−29.4 kW** (val **−32.4 kW**) versus LightGBM **−1.9 kW**. High-wind MAE also got worse (37.1 vs 20.2 kW). The overall stage 1 bias looks better (+6.1 vs +26.8) because moderate-wind over-prediction shrank, but the power curve is now too low above rated wind. Stage 2 then sees more ratios above 1 (test actual > available 45.9% vs 28.6%).

So the MAE win is real; the physical high-wind calibration is worse.

## Ratio distribution

Not unchanged. CatBoost’s lower available-power predictions inflate the correction target:

- Train `availability_correction` > 1: 36.5% → **44.7%**
- Train pinned at 1.25: 2.3% → **3.8%**
- Mean correction: 0.87 → 0.89

The construction formula is the same (`RATIO_MAX=1.25`, same low-wind guard). The shift is from the stage 1 denominator, not from a target-code change.

Plots: `output/catboost_D/stage1_calibration_test.png`, `stage1_residual_by_ws_test.png`, `availability_correction_hist.png`, `availability_correction_before_after.png`.

## Training time and iteration count

| Fit | Rows | Best iteration / 2000 | Wall time |
| --- | ---: | ---: | ---: |
| Stage 1 OOF fold 0 | 765,375 | 1063 | 283 s |
| Stage 1 OOF fold 1 | ~745k | 1996 | ~7 min (hit nearly max) |
| Stage 1 OOF fold 2 | ~764k | 1661 | 430 s |
| Stage 1 OOF fold 3 | ~799k | 1538 | ~6 min |
| Stage 1 OOF fold 4 | 771,552 | 1987 | 471 s |
| Stage 1 full train | 961,200 | **1237** | **385 s** |
| Stage 2 | 1,298,117 labelled | **1578** | **737 s** |

OOF stage 1 total **2,215 s** (~37 min). All model fits together **~56 min**. LightGBM D was a few minutes. Early stopping (`od_wait=100`) did fire on the final stage 1 model; two OOF folds almost used the full 2000 trees.

## Degradation and recommended next step

Do not hide the gap: **high-wind stage 1 is the degradation.** End-to-end CatBoost is slightly better, so this iteration stops here.

If high-wind calibration matters more than the 0.8 kW MAE gain, the single allowed follow-up is **reduce depth from 6 to 5** (less aggressive flattening under the monotone constraint) or **increase `od_wait`** (two OOF folds barely stopped). Do not run a broad search. A later look at whether CatBoost’s `{ws_capped: 1}` constraint is harsher than LightGBM’s list encoding would also be reasonable, but that is outside this iteration.

Production default remains variant D constants. The saved CatBoost models are the current `models/stage*_model.joblib` artifacts. LightGBM D metrics are archived under `output/D/`.
