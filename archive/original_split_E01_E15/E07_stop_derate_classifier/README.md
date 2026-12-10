# E07 Combined stop/derate classifier

**Tried.** Origin-time binary CatBoost; p_stopped_or_derated_next in stage 2.

**Why it was kept.** Val MAE 34.47 to 34.21 kW; test 35.30 to 34.85 kW. Code stays in src/outage_classifier.py.

**Rerun.** Production path: python -m src.main. This folder is write-ups only. Historical runner: experiments/E08_stage1_residual_calibration/run_four_step_improvements.py at tag pre-cleanup.
