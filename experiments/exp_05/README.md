# exp_05 — CatBoost RMSE / RMSE with stage 1 monotone

| | |
| --- | --- |
| Parent | exp_04 |
| How to run | `python experiments/exp_05/src/main_exp_05.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_05.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
