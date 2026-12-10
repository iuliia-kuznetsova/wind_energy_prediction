# e02 — CatBoost RMSE / RMSE, no monotone

| | |
| --- | --- |
| Parent | e01b |
| How to run | `python experiments/e02/src/main_e02.py` |
| Status | ACCEPTED vs e01b (val 36.6723 vs 37.0970; test 35.0070 vs 36.6399) |

**Allowed differences** vs `experiments/_template/`: `config_e02.py`.

Cap/ratio are taken from experiments/e01/results/winning_preset.json (e01 winner C: cap off, ratio 1.25). Backend change only vs e01b.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
