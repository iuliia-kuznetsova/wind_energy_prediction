# exp_03 — Remove the stage 1 monotone constraint

| | |
| --- | --- |
| Parent | exp_02 |
| How to run | `python experiments/exp_03/src/main_exp_03.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_03.py`.

Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
