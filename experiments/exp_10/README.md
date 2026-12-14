# exp_10 — Frozen tune_s2 stage-2 parameters

| | |
| --- | --- |
| Parent | exp_09 |
| How to run | `python experiments/exp_10/src/main_exp_10.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_10.py`.


Parent exp_09. Stage-2 parameters are trial 2, iterations 2000, od_wait 100. The probability column is copied with the stage-2 tables. Stage 1 and the classifier are not fit.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
