# exp_04 — CatBoost RMSE / RMSE, depth 6, no monotone

| | |
| --- | --- |
| Parent | exp_03 |
| How to run | `python experiments/exp_04/src/main_exp_04.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_04.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
