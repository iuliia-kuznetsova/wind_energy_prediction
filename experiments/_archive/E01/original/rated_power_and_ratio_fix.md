# Rated-power ceiling and ratio-clipping fix

## What changed

Inspected before editing:

- Stage 1 target: `power_actual` on normal unconstrained rows. 28 weather/calendar features, then `ws_capped` added (29 total).
- Stage 2 target was `availability_factor = clip(power_actual / power_available, 0, 1)` with a state-based low-wind guard. Feature names were kept; the training target is now `availability_correction`.
- `power_available` on the training period was already out-of-fold by calendar year. That is now **five chronological timestamp folds**. Validation and test still use the full-training stage 1 model.
- No per-turbine capacity lookup exists. All six MM92 turbines use `RATED_KW = 2050`.
- Stage 1 `wind_speed` is contemporaneous `ws` (same timestamp as the power target), not a lag. `ws_capped` is built from that same `ws`, so it has the same information horizon as the existing stage 1 features. No future values.

Code changes:

- `ws_capped = wind_speed.clip(upper=12.5)` is a stage 1 feature. Raw `wind_speed` remains.
- LightGBM stage 1 has `monotone_constraints` of `+1` at `ws_capped` (index 7 of 29) and `0` elsewhere, including raw `wind_speed`.
- Stage 1 predictions are clipped to `[0, 2150]` when the cap is on. `power_actual` is never clipped.
- `availability_factor` is still `[0, 1]` for reporting. `availability_correction` is `[0, ratio_max]` and is the stage 2 target. Values above 1 correct stage 1 under-prediction; they are not physical availability above 100%.
- Low denominator (`power_available < 0.05 × 2050 kW`): ratio = 0 if `power_actual <= 0`, else 1.
- Inference: `power_pred = clip(power_available × availability_correction_pred, 0, 2150)`. The correction is not clipped at 1 before the multiply.
- Random seed remains **42**. Chronological split is unchanged (train through 2022, val 2023, test 2024).

## Evaluation table

Runs A=B and C=D on every metric. Raw stage 1 `power_available` never exceeded 2120 kW (2,460 rows above nameplate 2,050; **zero** above 2,150), so the technical-max cap did not bind.

### Validation 2023 (turbines 1, 2, 3, 5, 6)

| Run | Stage 1 cap | Ratio cap | MAE | RMSE | Skill vs persist | Stage 1 MAE | Stage 1 bias | Stage 1 MAE ws&gt;11 | Stage 1 bias ws&gt;11 | actual&gt;avail | MAE P&lt;10% rated | MAE stopped/derated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | no | 1.00 | 37.80 | 59.83 | 0.611 | 42.41 | +10.71 | 21.48 | −2.50 | 0.357 | 14.38 | 34.23 |
| B | yes | 1.00 | 37.80 | 59.83 | 0.611 | 42.41 | +10.71 | 21.48 | −2.50 | 0.357 | 14.38 | 34.23 |
| C | no | 1.25 | 35.35 | 56.95 | 0.636 | 42.41 | +10.71 | 21.48 | −2.50 | 0.357 | 14.52 | 35.86 |
| D | yes | 1.25 | 35.35 | 56.95 | 0.636 | 42.41 | +10.71 | 21.48 | −2.50 | 0.357 | 14.52 | 35.86 |

Validation delivered MAE by turbine, run C/D: T1 33.84, T2 36.65, T3 36.07, T5 36.64, T6 33.57 kW.

### Test 2024 (turbine 2 only)

| Run | Stage 1 cap | Ratio cap | MAE | RMSE | Skill vs persist | Stage 1 MAE | Stage 1 bias | Stage 1 MAE ws&gt;11 | Stage 1 bias ws&gt;11 | actual&gt;avail | MAE P&lt;10% rated | MAE stopped/derated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | no | 1.00 | 37.29 | 63.44 | 0.621 | 47.06 | +26.78 | 20.21 | −1.93 | 0.286 | 15.18 | 154.60 |
| B | yes | 1.00 | 37.29 | 63.44 | 0.621 | 47.06 | +26.78 | 20.21 | −1.93 | 0.286 | 15.18 | 154.60 |
| C | no | 1.25 | 36.64 | 63.64 | 0.628 | 47.06 | +26.78 | 20.21 | −1.93 | 0.286 | 15.51 | 160.55 |
| D | yes | 1.25 | 36.64 | 63.64 | 0.628 | 47.06 | +26.78 | 20.21 | −1.93 | 0.286 | 15.51 | 160.55 |

Persistence MAE on test is 98.40 kW. Test is a single turbine and a single year, so by-turbine / by-year tables are that one cell.

Plots: `output/{A,B,C,D}/stage1_calibration_test.png`, `stage1_residual_by_ws_test.png`, `availability_correction_hist.png`, and `output/availability_correction_before_after.png`.

## Did high-wind bias fall?

Yes, relative to the previous pipeline (+27 kW overall stage 1 bias, concentrated at high output).

After `ws_capped` + the monotone constraint (all four runs):

- Test stage 1 bias for **wind speed &gt; 11 m/s**: **−1.93 kW** (slight under-prediction, 2,062 rows).
- Test stage 1 MAE in that band: **20.2 kW**, better than overall stage 1 MAE **47.1 kW**.
- Overall test stage 1 bias is still **+26.8 kW**. That leftover bias is **not** a rated-power overshoot. Raw available-power predictions max out at 2,120 kW, and high-wind residuals are slightly negative. The +27 kW overall bias is coming from **below rated wind**.

The 2,150 kW clip never fired, so A=B and C=D. Keep the clip in production as a physical guard.

## Did the fraction of ratios above 1 change?

Yes.

| | Clip at 1.00 (A/B) | Clip at 1.25 (C/D) |
| --- | --- | --- |
| Train `availability_correction` &gt; 1 | 0% | **36.5%** |
| Train clipped exactly to `ratio_max` | 49.1% (stuck at 1.0) | 2.3% (stuck at 1.25) |
| Test rows with `power_actual > power_available` | 28.6% | 28.6% |

Raising the ratio cap does not change the denominator, so the 28.6% “actual above available” share is unchanged. What changes is that stage 2 can now **use** those rows instead of clipping them to 1. Almost half of training ratios were previously pinned at 1.0; with `RATIO_MAX = 1.25` only 2.3% hit the new ceiling.

## Which run performed best end-to-end?

**C and D are tied and best.** Raising the ratio cap from 1.00 to 1.25 is the change that moved the needle.

- Validation MAE: 37.80 → **35.35 kW** (−6.5%).
- Test MAE: 37.29 → **36.64 kW** (−1.7%).
- Test skill vs persistence: 0.621 → **0.628**.
- Test delivered bias flips from −4.9 kW (cannot correct upward) to **+8.2 kW**.

**Recommended production setting: D** (`stage1_cap=yes`, `ratio_max=1.25`). Same accuracy as C, with the 2,150 kW guard on both available and delivered power. That is now the default in `src/config.py`.

Previous pipeline test delivered MAE was ~38.7 kW. Run D is 36.64 kW.

## Remaining error

The leftover error is **operational, not a rated-power ceiling**.

- Test stopped/derated MAE is **155–161 kW** on only 423 rows, with bias about +154 kW: the models still over-predict through outages.
- Low-power rows (&lt;10% of rated, 16,283 rows) have MAE ~15 kW.
- High-wind stage 1 is already well calibrated (bias −1.9 kW).
- Overall stage 1 still over-predicts on the full normal-row test set (+26.8 kW). That is miscalibration at moderate wind, not unbounded predictions above nameplate.

A later iteration could add an outage/stop classifier; that was explicitly out of scope here.

MLflow experiment: `kelmarsh_wind`, run names `A`, `B`, `C`, `D`.
