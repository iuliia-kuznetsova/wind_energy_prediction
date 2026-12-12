# exp_07 — Stage 2 Quantile loss

| | |
| --- | --- |
| Parent | exp_04 |
| How to run | `python experiments/exp_07/src/main_exp_07.py` |
| Status | not recorded |

**Allowed differences** vs `experiments/_template/`: `config_exp_07.py`.


Stage 1 is trained. exp_04 has no stage1_cache. Val and test predictions must match exp_04 with max abs diff 0.
Val MAE is slightly optimistic: validation is used for early stopping, threshold selection and the gated blend grid.
