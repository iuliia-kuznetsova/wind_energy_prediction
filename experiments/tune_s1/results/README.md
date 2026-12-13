# tune_s1 results

| Path | What it is |
| --- | --- |
| `optuna_stage1.db` | Optuna study `tune_s1`. `load_if_exists=True`. The 3-trial pilot stays in this file. |
| `trial_models/trial_NNN.joblib` | The fitted model used for that trial's validation MAE. Not a refit. |
| `trial_models/trial_NNN.json` | Trial number, requested and effective parameters, best iteration, validation MAE, features. |
| `trial_0_reproduction.json` | MAE against 41.4703 and the max absolute difference versus exp_04 validation predictions. |
| `trials.csv` | One row per completed trial. Validation only. |
| `pilot_report.json` | Seconds per trial, file sizes, and projections for 20 and 30 total trials. |
| `prepared/` | This tool's own stage-1 train and validation files. Trials do not read 2024. |

`best_params.json` is written after the 20-trial study, from validation scores only, and before any 2024 scoring. The pilot does not write it and does not score 2024. `top5_test_scores.json` is the later information-only 2024 score of the five saved models. Those scores do not change `best_params.json`.

| Path | What it is |
| --- | --- |
| `study_report.json` | Selected trial, gain versus trial 0, model storage, and the informational test scores. |
| `optimization_history.png` | Validation MAE by trial. |
| `param_importance.json` and `param_importance.png` | Parameter importance from the completed trials. |
| `sampler_rng.pkl` | Sampler state so a stopped study can resume without repeating a draw. |
| `top5_test_scores.json` | 2024 scores of the saved top 5. Not used for selection. |

No pruning. Trial 0 is exp_04's parameters. Trial 1 is those parameters with depth 5. Trial 2 is the first sampled startup trial. The continuation adds trials until 20 are complete. TPE starts once 10 trials are complete. Saved trial models are kept.
