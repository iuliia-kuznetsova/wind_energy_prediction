# E04 Stage 1 CatBoost quantile

**Tried.** Quantile loss on stage 1 (monotone ws_capped).

**Why it failed.** Stage 1 collapsed (val stage 1 MAE 465 kW, test 529 kW in pipeline/evaluation.json).

**Rerun.** Not recoverable as a clean experiment; the JSON may mix delivered metrics with E06. See README_EXPERIMENTS.md. Tag pre-cleanup.
