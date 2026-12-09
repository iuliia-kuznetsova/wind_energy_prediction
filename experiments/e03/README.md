# e03 — CatBoost RMSE / RMSE, monotone ws_capped

| | |
| --- | --- |
| Parent | e02 |
| How to run | `python experiments/e03/src/main_e03.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e03.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
