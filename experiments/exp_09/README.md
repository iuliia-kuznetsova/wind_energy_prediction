# exp_09 — Binary stopped-or-derated classifier

| | |
| --- | --- |
| Parent | exp_04 |
| How to run | `python experiments/exp_09/src/main_exp_09.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_09.py`.


exp_08 was skipped below the stage-1 bar. Parent is exp_04. Cache source is exp_07, not a parent. Stage-1 parameters stay exp_04. Stage 2 stays RMSE.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
