# E10 Gated stop/derate correction

**Tried.** Blend normal Quantile and abnormal RMSE stage 2 using the outage probability.

**Why it failed.** Val MAE 34.21 to 34.74 kW; test 34.85 to 35.22 kW (above the 0.3 kW allowance).

**Rerun.** Tag pre-cleanup. Do not import gated_stage2.py into cleaned src/.
