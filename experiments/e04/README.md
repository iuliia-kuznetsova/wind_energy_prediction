# e04 — Stage 1 Quantile depth 6 monotone; stage 2 RMSE depth 6

| | |
| --- | --- |
| Parent | e03 |
| How to run | `python experiments/e04/src/main_e04.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_e04.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
