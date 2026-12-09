# e05 — RMSE depth 5 monotone stage 1; Quantile depth 6 stage 2

| | |
| --- | --- |
| Parent | e04 |
| How to run | `python experiments/e05/src/main_e05.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e05.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
