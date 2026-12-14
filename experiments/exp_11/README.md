# exp_11 — Multiclass outage classifier

| | |
| --- | --- |
| Parent | exp_09 |
| How to run | `python experiments/exp_11/src/main_exp_11.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_11.py`.


Parent exp_09. Multiclass replaces the binary classifier. No extra derate classifier. Stage 2 stays the exp_09 RMSE settings. Stage 1 is reused from exp_09.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
