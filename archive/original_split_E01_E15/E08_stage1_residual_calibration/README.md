# E08 Stage 1 residual calibration

**Tried.** Depth-4 residual CatBoost on OOF residuals, added to stage 1.

**Why it failed.** Test MAE 35.30 to 35.48 kW; 6-10 m/s bias got worse.

**Rerun.** Tag pre-cleanup: python experiments/E08_stage1_residual_calibration/run_four_step_improvements.py will not import from cleaned src/. Check out pre-cleanup first.
