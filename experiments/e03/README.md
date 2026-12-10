# e03 — CatBoost RMSE / RMSE, monotone ws_capped

| | |
| --- | --- |
| Parent | e02 |
| How to run | `python experiments/e03/src/main_e03.py` |
| Status | REJECTED vs e02 (val 37.2380 vs 36.6723; test 35.2090 vs 35.0070) |

**Allowed differences** vs `experiments/_template/`: `config_e03.py`.

Cap/ratio are taken from experiments/e01/results/winning_preset.json (e01 winner C: cap off, ratio 1.25). Single change vs e02: monotone on `ws_capped`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
