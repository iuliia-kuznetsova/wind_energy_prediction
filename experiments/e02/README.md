# e02 — CatBoost RMSE / RMSE, no monotone

| | |
| --- | --- |
| Parent | e01b |
| How to run | `python experiments/e02/src/main_e02.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e02.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
